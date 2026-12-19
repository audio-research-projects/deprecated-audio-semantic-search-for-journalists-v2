import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { sanitizeClipLinks } from "../api/agent-chat.js";
import { parseIngestRequest, verifyAdminToken } from "../src/admin.js";

describe("sanitizeClipLinks", () => {
  it("strips hallucinated origin prefixes before /api/clips/", () => {
    const raw =
      "[▶ Reproducir audio](https://example.com/api/clips/102?dataset_id=debate-massa-milei)";
    assert.equal(
      sanitizeClipLinks(raw),
      "[▶ Reproducir audio](/api/clips/102?dataset_id=debate-massa-milei)",
    );
  });

  it("preserves already-relative clip links and unrelated URLs", () => {
    const raw =
      "[▶ Reproducir audio](/api/clips/12?dataset_id=foo) y [YouTube](https://youtube.com/watch?v=abc)";
    assert.equal(sanitizeClipLinks(raw), raw);
  });
});

describe("verifyAdminToken", () => {
  it("returns 503 when ADMIN_API_TOKEN is unset", () => {
    const res = verifyAdminToken("abc", "");
    assert.equal(res.ok, false);
    if (!res.ok) assert.equal(res.status, 503);
  });

  it("returns 401 for missing or wrong token", () => {
    assert.equal(verifyAdminToken(undefined, "secret").ok, false);
    assert.equal(verifyAdminToken("wrong", "secret").ok, false);
  });

  it("accepts matching token", () => {
    assert.deepEqual(verifyAdminToken("secret", "secret"), { ok: true });
  });
});

describe("parseIngestRequest", () => {
  it("accepts valid existing-dataset YouTube request", () => {
    const parsed = parseIngestRequest({
      youtube_url: "https://www.youtube.com/watch?v=DVt_mzCOGtA",
      dataset_mode: "existing",
      dataset_id: "debate-massa-milei",
    });
    assert.equal(parsed.dataset_mode, "existing");
    assert.equal(parsed.dataset_id, "debate-massa-milei");
    assert.equal(parsed.audio_embedding_source, "auto");
  });

  it("requires dataset_label when dataset_mode is new", () => {
    assert.throws(
      () =>
        parseIngestRequest({
          youtube_url: "https://youtu.be/DVt_mzCOGtA",
          dataset_mode: "new",
          dataset_id: "nuevo-debate",
        }),
      /dataset_label/,
    );
  });

  it("rejects non-YouTube URLs", () => {
    assert.throws(
      () =>
        parseIngestRequest({
          youtube_url: "https://evil.example.com/video.mp4",
          dataset_mode: "existing",
          dataset_id: "debate-massa-milei",
        }),
      /YouTube/,
    );
  });
});
