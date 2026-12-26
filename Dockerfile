FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/cache/hf \
    SILMA_HF_CACHE=/opt/cache/hf \
    NEMO_CACHE_DIR=/opt/cache/nemo \
    DEFAULT_NFE_STEP=16 \
    DEFAULT_CFG=2.0

# ffmpeg: pydub reads the reference audio through it. libsndfile1: soundfile.
# build-essential: cdifflib (needed by nemo_text_processing) ships only as C source.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# requirements.lock pins every package to an exact version that was resolved in advance,
# so pip installs them directly with no dependency search. (Letting pip resolve
# silma_tts's unpinned dependencies backtracks for over 30 minutes.)
# torch, torchvision, torchaudio and the CUDA libraries are left out: the base image has them.
COPY requirements.lock ./
RUN pip install --no-deps -r requirements.lock

COPY silma_worker.py prewarm.py handler.py ./
COPY voices/ ./voices/

# Download all models and compile the NeMo grammars into the image, then run one
# test synthesis. Cold starts then need no downloads and no grammar compilation.
RUN python prewarm.py

CMD ["python", "-u", "handler.py"]
