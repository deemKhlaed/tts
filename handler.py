"""
RunPod serverless worker for SILMA TTS.

Request:
    {"input": {
        "text": "أحسنت يا بطل! الآن اكتب كلمة شمس.",   # required
        "nfe_step": 16,        # diffusion steps (4-64), default from DEFAULT_NFE_STEP env
        "cfg_strength": 2.0,   # 0-5, default from DEFAULT_CFG env
        "speed": 1.0,          # 0.5-2.0
        "seed": 0,             # optional, random if omitted
        "split": true          # synthesize sentence by sentence (streams one result per sentence)
    }}

Each sentence yields:
    {"index", "text", "audio_base64" (16-bit WAV), "sample_rate",
     "audio_seconds", "gen_seconds", "rtf"}

/stream returns sentences as they finish (lowest time to first audio).
/run and /runsync return the full list, because return_aggregate_stream is on.
"""

import os

import runpod
import torch

from silma_worker import load_tts, resolve_reference, split_sentences, synthesize, wav_to_base64

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_NFE_STEP = int(os.environ.get("DEFAULT_NFE_STEP", "16"))
DEFAULT_CFG = float(os.environ.get("DEFAULT_CFG", "2.0"))
MAX_TEXT_CHARS = int(os.environ.get("MAX_TEXT_CHARS", "2000"))

# Loaded once per worker, outside the handler.
TTS = load_tts(DEVICE)
REF_AUDIO, REF_TEXT = resolve_reference()

# Warm-up: caches the preprocessed reference audio and initializes CUDA kernels,
# so the first real request is not slower than the rest.
synthesize(TTS, REF_AUDIO, REF_TEXT, "مرحبا.", nfe_step=DEFAULT_NFE_STEP,
           cfg_strength=DEFAULT_CFG, speed=1.0, seed=0)
print(f"[worker] ready on {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'}), "
      f"reference voice: {REF_AUDIO}", flush=True)


def _number(inp: dict, key: str, default, cast, low, high):
    value = inp.get(key, default)
    try:
        value = cast(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number")
    if not (low <= value <= high):
        raise ValueError(f"'{key}' must be between {low} and {high}, got {value}")
    return value


def _parse(inp: dict) -> dict:
    text = inp.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' is required and must be a non-empty string")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"'text' is longer than {MAX_TEXT_CHARS} characters")

    seed = inp.get("seed")
    if seed is not None:
        seed = _number(inp, "seed", None, int, 0, 4294967295)

    return {
        "text": text.strip(),
        "nfe_step": _number(inp, "nfe_step", DEFAULT_NFE_STEP, int, 4, 64),
        "cfg_strength": _number(inp, "cfg_strength", DEFAULT_CFG, float, 0.0, 5.0),
        "speed": _number(inp, "speed", 1.0, float, 0.5, 2.0),
        "seed": seed,
        "split": bool(inp.get("split", True)),
    }


def handler(job):
    try:
        params = _parse(job.get("input") or {})
    except ValueError as e:
        yield {"error": str(e)}
        return

    sentences = split_sentences(params["text"]) if params["split"] else [params["text"]]

    for index, sentence in enumerate(sentences):
        try:
            wav, sr, gen_seconds = synthesize(
                TTS, REF_AUDIO, REF_TEXT, sentence,
                nfe_step=params["nfe_step"], cfg_strength=params["cfg_strength"],
                speed=params["speed"], seed=params["seed"],
            )
        except Exception as e:  # report which sentence failed instead of crashing the worker
            yield {"index": index, "text": sentence, "error": f"{type(e).__name__}: {e}"}
            return

        audio_seconds = wav.size / sr
        yield {
            "index": index,
            "text": sentence,
            "audio_base64": wav_to_base64(wav, sr),
            "sample_rate": sr,
            "audio_seconds": round(audio_seconds, 3),
            "gen_seconds": round(gen_seconds, 3),
            "rtf": round(gen_seconds / audio_seconds, 4) if audio_seconds > 0 else None,
        }


runpod.serverless.start({"handler": handler, "return_aggregate_stream": True})
