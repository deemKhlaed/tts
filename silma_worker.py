"""
Shared SILMA TTS logic for the RunPod worker.

Used by:
    prewarm.py  - at image build time: downloads every model file and builds the
                  NeMo text-normalization grammars into /opt/cache, so a cold
                  worker starts without network downloads or grammar compilation.
    handler.py  - at run time: loads the model once and serves requests.
"""

import base64
import io
import os
import re
import time
from importlib.resources import files

import numpy as np
import soundfile as sf

HF_CACHE = os.environ.get("SILMA_HF_CACHE", "/opt/cache/hf")
NEMO_CACHE = os.environ.get("NEMO_CACHE_DIR", "/opt/cache/nemo")
VOICES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")

# Reference voice that ships inside the silma_tts package, with its exact transcript.
PACKAGE_REF_AUDIO = str(files("silma_tts").joinpath("infer/ref_audio_samples/ar.ref.24k.wav"))
PACKAGE_REF_TEXT = (
    "ويدقق النظر في القرآن الكريم وسائر الكتب السماوية "
    "ويتبع مسالك الرسل العظام عليهم الصلاة والسلام."
)

# Sentence ends: Latin and Arabic punctuation, or line breaks.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟…])\s+|\n+")


def _install_cached_normalizers() -> None:
    """silma_tts builds its NeMo normalizers without a cache directory, which
    recompiles the grammars (minutes) on every process start. Build them with a
    cache directory and hand them to silma_tts, which reuses existing ones."""
    from nemo_text_processing.text_normalization.normalize import Normalizer
    from silma_tts.infer import utils_infer

    os.makedirs(NEMO_CACHE, exist_ok=True)
    if utils_infer.nemo_ar_normalizer is None:
        utils_infer.nemo_ar_normalizer = Normalizer(input_case="cased", lang="ar", cache_dir=NEMO_CACHE)
    if utils_infer.nemo_en_normalizer is None:
        utils_infer.nemo_en_normalizer = Normalizer(input_case="cased", lang="en", cache_dir=NEMO_CACHE)


def load_tts(device: str):
    """Load SILMA TTS (model, vocoder, tashkeel, normalizers) on `device`."""
    _install_cached_normalizers()
    from silma_tts.api import SilmaTTS

    return SilmaTTS(device=device, hf_cache_dir=HF_CACHE)


def resolve_reference() -> tuple[str, str]:
    """Reference voice: REF_AUDIO/REF_TEXT env vars, else voices/ref.wav +
    voices/ref.txt, else the voice shipped with silma_tts."""
    env_audio, env_text = os.environ.get("REF_AUDIO"), os.environ.get("REF_TEXT")
    if env_audio and env_text:
        if not os.path.isabs(env_audio):
            env_audio = os.path.join(os.path.dirname(VOICES_DIR), env_audio)
        if not os.path.exists(env_audio):
            raise FileNotFoundError(f"REF_AUDIO not found: {env_audio}")
        return env_audio, env_text.strip()

    custom_audio = os.path.join(VOICES_DIR, "ref.wav")
    custom_text = os.path.join(VOICES_DIR, "ref.txt")
    if os.path.exists(custom_audio) and os.path.exists(custom_text):
        with open(custom_text, encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            raise ValueError("voices/ref.txt is empty: it must hold the exact words spoken in ref.wav")
        return custom_audio, text

    return PACKAGE_REF_AUDIO, PACKAGE_REF_TEXT


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text)]
    return [p for p in parts if p]


def _quiet(*args, **kwargs) -> None:
    pass


def synthesize(tts, ref_audio: str, ref_text: str, text: str, *, nfe_step: int,
               cfg_strength: float, speed: float, seed):
    """One synthesis call. Returns (float32 waveform, sample_rate, seconds taken)."""
    t0 = time.perf_counter()
    wav, sr, _ = tts.infer(
        ref_file=ref_audio,
        ref_text=ref_text,
        gen_text=text,
        nfe_step=nfe_step,
        cfg_strength=cfg_strength,
        speed=speed,
        seed=seed,
        show_info=_quiet,
        progress=None,
    )
    return np.asarray(wav, dtype=np.float32), int(sr), time.perf_counter() - t0


def wav_to_base64(wav: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")
