FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    MODEL_PATH=/home/user/models/llama-2-7b-chat.Q4_K_M.gguf \
    LLM_PROVIDER=local \
    WHISPER_MODEL=medium

WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('TheBloke/Llama-2-7B-Chat-GGUF', 'llama-2-7b-chat.Q4_K_M.gguf', local_dir='/home/user/models')"

COPY --chown=user . .

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
