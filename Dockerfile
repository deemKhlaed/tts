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
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

COPY silma_worker.py prewarm.py handler.py ./
COPY voices/ ./voices/

# Download all models and compile the NeMo grammars into the image, then run one
# test synthesis. Cold starts then need no downloads and no grammar compilation.
RUN python prewarm.py

CMD ["python", "-u", "handler.py"]
