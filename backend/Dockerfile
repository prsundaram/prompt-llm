FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_ID=psundara/ps-llm \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libgomp1 && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip && \
    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install fastapi==0.115.6 uvicorn[standard]==0.34.0 \
      transformers==4.46.3 safetensors==0.4.5 sentencepiece==0.2.0

RUN git clone --depth 1 https://github.com/prsundaram/prompt-llm.git /app/source

WORKDIR /app/source/backend

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
