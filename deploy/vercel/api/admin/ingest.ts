import type { VercelRequest, VercelResponse } from "@vercel/node";
import { extractBearerToken, parseIngestRequest, verifyAdminToken } from "../../src/admin.js";
import { withCors } from "../../src/cors.js";
import { createIngestionJobNeon, listIngestionJobsNeon } from "../../src/db.js";

async function handler(req: VercelRequest, res: VercelResponse) {
  const auth = verifyAdminToken(extractBearerToken(req));
  if (!auth.ok) {
    res.status(auth.status).json({ detail: auth.detail });
    return;
  }

  if (req.method === "GET") {
    try {
      const jobs = await listIngestionJobsNeon(25);
      res.status(200).json({ jobs });
    } catch (error) {
      console.error("Failed to list ingestion jobs:", error);
      res.status(502).json({ detail: "No se pudo consultar la cola de ingesta." });
    }
    return;
  }

  if (req.method === "POST") {
    let parsed;
    try {
      parsed = parseIngestRequest(req.body);
    } catch (error) {
      res.status(400).json({ detail: error instanceof Error ? error.message : "Solicitud inválida." });
      return;
    }
    try {
      const job = await createIngestionJobNeon(parsed);
      res.status(201).json({ job });
    } catch (error) {
      const message = error instanceof Error ? error.message : "No se pudo encolar la ingesta.";
      const isConflict = /no existe|ya existe/i.test(message);
      res.status(isConflict ? 409 : 502).json({ detail: message });
    }
    return;
  }

  res.status(405).json({ detail: "Method not allowed" });
}

export default withCors(handler);
