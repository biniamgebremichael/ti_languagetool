FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf_cache \
    MODEL_ID=fgaim/tiroberta-base \
    DEVICE=cpu

WORKDIR /app

# Install CPU-only PyTorch by default; override TORCH_INDEX_URL for CUDA builds
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX_URL}

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# Optional: uncomment to bake model weights into the image for offline deployments
# RUN python -c "from transformers import AutoTokenizer, AutoModelForMaskedLM; AutoTokenizer.from_pretrained('fgaim/tiroberta-base'); AutoModelForMaskedLM.from_pretrained('fgaim/tiroberta-base')"

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
