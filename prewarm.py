"""
Runs once during `docker build` (CPU only, no GPU needed).

1. Downloads the SILMA model, vocab, vocoder and the CATT tashkeel model into the image.
2. Compiles the Arabic and English NeMo normalization grammars into /opt/cache/nemo.
3. Synthesizes one short phrase to prove the whole pipeline works.
   If anything is broken, the build fails here instead of on RunPod at request time.
"""

import time

from silma_worker import load_tts, resolve_reference, split_sentences, synthesize

t0 = time.perf_counter()
tts = load_tts("cpu")
print(f"[prewarm] models and grammars ready in {time.perf_counter() - t0:.0f} s", flush=True)

ref_audio, ref_text = resolve_reference()
print(f"[prewarm] reference voice: {ref_audio}", flush=True)

assert split_sentences("أحسنت! هل أنت مستعد؟ نعم.") == ["أحسنت!", "هل أنت مستعد؟", "نعم."]

wav, sr, seconds = synthesize(tts, ref_audio, ref_text, "اختبار.", nfe_step=4,
                              cfg_strength=2.0, speed=1.0, seed=0)
assert wav.size > 0 and sr > 0, "synthesis returned no audio"
print(f"[prewarm] test synthesis OK: {wav.size / sr:.2f} s of audio in {seconds:.1f} s on CPU", flush=True)
