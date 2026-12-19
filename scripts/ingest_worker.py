#!/usr/bin/env python3
"""Worker Python que consume la cola `ingestion_jobs` de Neon.

Pensado para acompañar el Modo Admin de la interfaz de Vercel (`POST /api/admin/ingest`):
las Vercel Functions encolan jobs en Neon y este worker ejecuta el pipeline pesado
(yt-dlp -> Whisper -> embeddings -> YAMNet -> clips Opus -> Neon + Vercel Blob).

Uso típico (en tu Mac o en un contenedor/Cloud Run):

    # Procesar todos los jobs pendientes y quedarse escuchando cada 10s
    DATABASE_URL="postgresql://..." \\
    uv run --locked --extra embeddinggemma --extra yamnet --extra neon \\
      python scripts/ingest_worker.py

    # Procesar un solo job y salir (ideal para cron o Cloud Run Job)
    uv run --locked --extra embeddinggemma --extra yamnet --extra neon \\
      python scripts/ingest_worker.py --once
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.publish_dataset_neon import publish_processed_dataset  # noqa: E402
from src.neon_exporter import (  # noqa: E402
    SCHEMA_SQL_PATH,
    get_next_segment_id_offset,
    publish_bundle_to_neon,
)
from src.simple_dataset_pipeline import run_pipeline  # noqa: E402
from src.youtube_download import download_youtube_audios  # noqa: E402

logger = logging.getLogger("ingest_worker")


def _update_job(
    database_url: str,
    job_id: int,
    *,
    status: str | None = None,
    status_message: str | None = None,
    error_message: str | None = None,
    segments_published: int | None = None,
    finished: bool = False,
) -> None:
    import psycopg

    sets: list[str] = []
    params: list[object] = []
    if status is not None:
        sets.append("status = %s")
        params.append(status)
    if status_message is not None:
        sets.append("status_message = %s")
        params.append(status_message)
    if error_message is not None:
        sets.append("error_message = %s")
        params.append(error_message)
    if segments_published is not None:
        sets.append("segments_published = %s")
        params.append(segments_published)
    if finished:
        sets.append("finished_at = NOW()")
    if not sets:
        return
    params.append(job_id)
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(f"UPDATE ingestion_jobs SET {', '.join(sets)} WHERE id = %s", params)
        conn.commit()


def claim_next_job(database_url: str) -> dict | None:
    import psycopg
    from psycopg.rows import dict_row

    schema_sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    with psycopg.connect(database_url, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
            cur.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'running',
                    started_at = NOW(),
                    status_message = 'Descargando audio de YouTube...'
                WHERE id = (
                    SELECT id FROM ingestion_jobs
                    WHERE status = 'queued'
                    ORDER BY created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                RETURNING *
                """
            )
            row = cur.fetchone()
        conn.commit()
        return dict(row) if row else None


def process_job(
    job: dict,
    *,
    database_url: str,
    work_dir: Path,
    whisper_model: str,
    mock_audio: bool,
) -> None:
    job_id = int(job["id"])
    youtube_url = str(job["youtube_url"])
    dataset_mode = str(job["dataset_mode"])
    dataset_id = str(job["dataset_id"])
    dataset_label = str(job.get("dataset_label") or dataset_id)
    language = str(job.get("language") or "es")
    audio_source = str(job.get("audio_embedding_source") or "auto")

    job_root = work_dir / f"job_{job_id}_{dataset_id}"
    audio_dir = job_root / "audio"
    dataset_dir = job_root / "dataset"

    logger.info("Procesando job #%d (%s -> dataset=%s, mode=%s)", job_id, youtube_url, dataset_id, dataset_mode)
    try:
        downloaded = download_youtube_audios([youtube_url], audio_dir)
        if not downloaded:
            raise RuntimeError("yt-dlp no descargó ningún archivo de audio.")

        _update_job(
            database_url,
            job_id,
            status_message="Ejecutando pipeline (Whisper, embeddings, YAMNet, clips Opus)...",
        )
        run_pipeline(
            input_dir=str(audio_dir),
            output_dir=str(dataset_dir),
            whisper_model=whisper_model,
            mock_audio=mock_audio,
            audio_embeddings_source=None if audio_source == "auto" else audio_source,
        )

        is_append = dataset_mode == "existing"
        offset = get_next_segment_id_offset(dataset_id, database_url) if is_append else 0
        _update_job(
            database_url,
            job_id,
            status_message=f"Publicando clips en Blob y segmentos en Neon (offset={offset})...",
        )

        bundle = publish_processed_dataset(
            dataset_dir=dataset_dir,
            dataset_id=dataset_id,
            label=dataset_label,
            language=language,
            audio_embedding_source=audio_source,
            is_default=False,
            segment_id_offset=offset,
        )
        publish_bundle_to_neon(bundle, database_url=database_url, append=is_append)

        _update_job(
            database_url,
            job_id,
            status="completed",
            status_message="Ingesta completada y disponible en la app.",
            segments_published=len(bundle.segments),
            finished=True,
        )
        logger.info("Job #%d completado: %d segmentos publicados en '%s'.", job_id, len(bundle.segments), dataset_id)
    except Exception as exc:
        logger.exception("Job #%d falló", job_id)
        _update_job(
            database_url,
            job_id,
            status="failed",
            status_message="Error durante la ingesta.",
            error_message=str(exc)[:1000],
            finished=True,
        )


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="Procesar a lo sumo 1 job en cola y salir.")
    parser.add_argument("--poll-interval", type=float, default=10.0, help="Segundos entre consultas (default: 10).")
    parser.add_argument("--work-dir", default="./data/youtube-jobs", help="Directorio de trabajo por job.")
    parser.add_argument("--whisper-model", default=os.getenv("WHISPER_MODEL", "base"), help="Modelo Whisper.")
    parser.add_argument("--mock-audio", action="store_true", help="Usar embeddings de audio simulados (tests).")
    args = parser.parse_args()

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        logger.error("DATABASE_URL es obligatorio.")
        return 1

    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Worker iniciado (work_dir=%s, poll=%.1fs, once=%s)", work_dir, args.poll_interval, args.once)

    while True:
        job = claim_next_job(database_url)
        if job is not None:
            process_job(
                job,
                database_url=database_url,
                work_dir=work_dir,
                whisper_model=args.whisper_model,
                mock_audio=args.mock_audio,
            )
            if args.once:
                return 0
            continue
        if args.once:
            logger.info("No hay jobs pendientes en ingestion_jobs.")
            return 0
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    raise SystemExit(main())
