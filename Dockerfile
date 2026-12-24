# One image, two commands (gateway / model service) — see docker-compose.yml.
# CPU-only by construction: no GPU libraries anywhere in the image.
FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.5.1" "torchaudio==2.5.1"
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
ENV AU3_SPEAKER_MODEL_DIR=/opt/speechbrain/spkrec-ecapa-voxceleb
ENV HF_HOME=/opt/speechbrain/huggingface

RUN python -c "from speechbrain.inference.speaker import EncoderClassifier; EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir='/opt/speechbrain/spkrec-ecapa-voxceleb', run_opts={'device': 'cpu'}, revision='0f99f2d0ebe89ac095bcc5903c4dd8f72b367286')"

RUN useradd --create-home appuser \
    && chown -R appuser:appuser /opt/speechbrain
ENV HF_HUB_OFFLINE=1
COPY src/ src/
COPY samples/ samples/
# VAD, overlap detector, and frozen validation-tuned speaker settings.
COPY models/vad_tcn.npz models/
COPY models/overlap_tcn.npz models/
COPY models/speaker_config.json models/
USER appuser

# Default: model service. Compose overrides this for the gateway.
CMD ["python", "-m", "au3.model_service", "--host", "0.0.0.0", "--port", "8001"]
