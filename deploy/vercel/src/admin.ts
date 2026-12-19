import { timingSafeEqual } from "node:crypto";
import type { VercelRequest } from "@vercel/node";

export type DatasetMode = "existing" | "new";
export type AudioEmbeddingSource = "auto" | "embeddinggemma" | "gemini" | "clap";

export interface ParsedIngestRequest {
  youtube_url: string;
  dataset_mode: DatasetMode;
  dataset_id: string;
  dataset_label?: string;
  language: string;
  audio_embedding_source: AudioEmbeddingSource;
}

const DATASET_ID_RE = /^[a-z0-9][a-z0-9_-]{1,62}$/;
const ALLOWED_YOUTUBE_HOSTS = new Set([
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtu.be",
]);
const VALID_AUDIO_SOURCES = new Set<AudioEmbeddingSource>([
  "auto",
  "embeddinggemma",
  "gemini",
  "clap",
]);

export function verifyAdminToken(
  provided: string | undefined,
  configured: string | undefined = process.env.ADMIN_API_TOKEN,
): { ok: true } | { ok: false; status: number; detail: string } {
  const expected = configured?.trim();
  if (!expected) {
    return {
      ok: false,
      status: 503,
      detail: "ADMIN_API_TOKEN no está configurada en el servidor.",
    };
  }
  const token = provided?.trim();
  if (!token) {
    return { ok: false, status: 401, detail: "Falta el token de administrador." };
  }
  const a = Buffer.from(token);
  const b = Buffer.from(expected);
  if (a.length !== b.length || !timingSafeEqual(a, b)) {
    return { ok: false, status: 401, detail: "Token de administrador inválido." };
  }
  return { ok: true };
}

export function extractBearerToken(req: VercelRequest): string | undefined {
  const auth = req.headers.authorization;
  if (typeof auth === "string") {
    const match = auth.match(/^Bearer\s+(.+)$/i);
    if (match?.[1]) return match[1].trim();
  }
  const alt = req.headers["x-admin-token"];
  if (typeof alt === "string" && alt.trim()) return alt.trim();
  return undefined;
}

export function parseIngestRequest(raw: unknown): ParsedIngestRequest {
  const body = (raw ?? {}) as Record<string, unknown>;
  const rawUrl = typeof body.youtube_url === "string" ? body.youtube_url.trim() : "";
  if (!rawUrl) {
    throw new Error("youtube_url es obligatorio.");
  }
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(rawUrl);
  } catch {
    throw new Error("youtube_url no es una URL válida.");
  }
  if (
    (parsedUrl.protocol !== "https:" && parsedUrl.protocol !== "http:") ||
    !ALLOWED_YOUTUBE_HOSTS.has(parsedUrl.hostname.toLowerCase())
  ) {
    throw new Error("youtube_url debe ser un enlace válido de YouTube (youtube.com o youtu.be).");
  }

  const mode = body.dataset_mode === "new" ? "new" : body.dataset_mode === "existing" ? "existing" : null;
  if (!mode) {
    throw new Error("dataset_mode debe ser 'existing' o 'new'.");
  }

  const datasetId = typeof body.dataset_id === "string" ? body.dataset_id.trim().toLowerCase() : "";
  if (!DATASET_ID_RE.test(datasetId)) {
    throw new Error(
      "dataset_id debe tener entre 2 y 63 caracteres: letras minúsculas, números, '-' o '_'.",
    );
  }

  const label = typeof body.dataset_label === "string" ? body.dataset_label.trim() : "";
  if (mode === "new" && !label) {
    throw new Error("dataset_label es obligatorio al crear un dataset nuevo.");
  }

  const language =
    typeof body.language === "string" && body.language.trim()
      ? body.language.trim().toLowerCase().slice(0, 8)
      : "es";

  const rawSource =
    typeof body.audio_embedding_source === "string"
      ? (body.audio_embedding_source.trim().toLowerCase() as AudioEmbeddingSource)
      : "auto";
  if (!VALID_AUDIO_SOURCES.has(rawSource)) {
    throw new Error("audio_embedding_source debe ser auto, embeddinggemma, gemini o clap.");
  }

  return {
    youtube_url: parsedUrl.toString(),
    dataset_mode: mode,
    dataset_id: datasetId,
    dataset_label: label || undefined,
    language,
    audio_embedding_source: rawSource,
  };
}
