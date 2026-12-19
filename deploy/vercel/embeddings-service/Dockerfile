# Query-side embeddings service (Cloud Run).
# text  → sentence-transformers/all-MiniLM-L6-v2 (384d, CPU)
# audio → gemini-embedding-2 via Vertex AI (768d, billed to GCP project)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

RUN pip install --no-cache-dir \
    "sentence-transformers>=3.0" \
    "google-genai>=1.0" \
    "fastapi>=0.115" \
    "uvicorn[standard]>=0.30" \
    "numpy>=1.24"

COPY main.py /app/main.py

EXPOSE 8080
CMD ["python", "main.py"]
