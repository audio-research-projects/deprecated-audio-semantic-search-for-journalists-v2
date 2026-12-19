"""Query-side embedding service for the Vercel + Neon deployment.

Exposes ``POST /embed`` — the same contract expected by
``deploy/vercel/src/embeddings.ts`` (providers ``custom`` / ``embeddinggemma``):

    POST /embed   {"text": "...", "modality": "text" | "audio"}
    →             {"embedding": [float, ...]}   # L2-normalized

- ``modality="text"``  → sentence-transformers/all-MiniLM-L6-v2 (384d), the
  model used for ``audio_segments.text_embedding`` at ingest time. This runs
  locally on CPU (~90MB) and replaces the paid HF Inference API.
- ``modality="audio"`` → gemini-embedding-2 via Vertex AI
  (``GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY``, default 768), matching the
  multimodal ``audio_segments.audio_embedding`` vectors. Billed to the GCP
  project — no paid Gemini API key required.

Optional shared-secret auth: if ``EMBEDDING_API_KEY`` is set, requests must
send it in the ``x-api-key`` header.
"""

from __future__ import annotations

import os

import numpy as np
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

TEXT_MODEL_ID = os.getenv("TEXT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_MODEL_ID = os.getenv("AUDIO_EMBEDDING_MODEL", "gemini-embedding-2")
GEMINI_DIM = int(os.getenv("GEMINI_EMBEDDING_OUTPUT_DIMENSIONALITY", "768"))
VERTEX_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
VERTEX_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
API_KEY = os.getenv("EMBEDDING_API_KEY", "").strip()

app = FastAPI(title="query-embeddings-service")
_text_model = None
_gemini_client = None


def _load_text_model():
    global _text_model
    if _text_model is None:
        from sentence_transformers import SentenceTransformer

        _text_model = SentenceTransformer(TEXT_MODEL_ID)
    return _text_model


def _load_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        if not VERTEX_PROJECT:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT is required for the audio modality.")
        from google import genai

        _gemini_client = genai.Client(
            vertexai=True, project=VERTEX_PROJECT, location=VERTEX_LOCATION
        )
    return _gemini_client


def _l2_normalize(vector) -> list[float]:
    emb = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb.tolist()


class EmbedRequest(BaseModel):
    text: str
    modality: str = "text"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "text_model": TEXT_MODEL_ID,
        "audio_model": GEMINI_MODEL_ID,
        "audio_dim": GEMINI_DIM,
    }


@app.post("/embed")
def embed(req: EmbedRequest, x_api_key: str | None = Header(default=None)) -> dict:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid x-api-key")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    if req.modality == "audio":
        from google.genai import types

        client = _load_gemini_client()
        result = client.models.embed_content(
            model=GEMINI_MODEL_ID,
            contents=f"task: search result | query: {text}",
            config=types.EmbedContentConfig(output_dimensionality=GEMINI_DIM),
        )
        if not result.embeddings:
            raise HTTPException(status_code=502, detail="Gemini returned no embedding")
        return {"embedding": _l2_normalize(result.embeddings[0].values)}

    vector = _load_text_model().encode(text, normalize_embeddings=False)
    return {"embedding": _l2_normalize(vector)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
