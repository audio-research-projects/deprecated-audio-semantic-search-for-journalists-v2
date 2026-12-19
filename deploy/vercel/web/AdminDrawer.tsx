import { type FormEvent, useCallback, useEffect, useState } from "react";
import { fetchAdminJobs, submitAdminIngest } from "./api";
import type { UiCopy } from "./i18n";
import type { DatasetInfo, IngestionJob } from "./types";

const SESSION_KEY = "audio-search-admin-token";

function slugify(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
}

export function AdminDrawer({
  open,
  onClose,
  datasets,
  selectedDatasetId,
  onDatasetsChanged,
  copy,
}: {
  open: boolean;
  onClose: () => void;
  datasets: DatasetInfo[];
  selectedDatasetId?: string;
  onDatasetsChanged: () => void;
  copy: UiCopy;
}) {
  const [tokenInput, setTokenInput] = useState("");
  const [token, setToken] = useState<string | null>(() => {
    try {
      return sessionStorage.getItem(SESSION_KEY);
    } catch {
      return null;
    }
  });
  const [authError, setAuthError] = useState<string | null>(null);
  const [verifying, setVerifying] = useState(false);

  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [datasetMode, setDatasetMode] = useState<"existing" | "new">(
    datasets.length ? "existing" : "new",
  );
  const [existingId, setExistingId] = useState(selectedDatasetId || datasets[0]?.id || "");
  const [newLabel, setNewLabel] = useState("");
  const [newId, setNewId] = useState("");
  const [newIdEdited, setNewIdEdited] = useState(false);
  const [language, setLanguage] = useState("es");
  const [audioSource, setAudioSource] = useState<"auto" | "embeddinggemma" | "gemini">("auto");

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submitNotice, setSubmitNotice] = useState<string | null>(null);
  const [jobs, setJobs] = useState<IngestionJob[]>([]);
  const [loadingJobs, setLoadingJobs] = useState(false);

  useEffect(() => {
    if (!existingId && datasets.length) {
      setExistingId(selectedDatasetId || datasets[0].id);
    }
  }, [datasets, existingId, selectedDatasetId]);

  const loadJobs = useCallback(
    async (activeToken: string) => {
      setLoadingJobs(true);
      try {
        const result = await fetchAdminJobs(activeToken);
        setJobs((prev) => {
          const prevCompleted = new Set(prev.filter((j) => j.status === "completed").map((j) => j.id));
          if (result.jobs.some((j) => j.status === "completed" && !prevCompleted.has(j.id))) {
            onDatasetsChanged();
          }
          return result.jobs;
        });
        setAuthError(null);
      } catch (reason) {
        const msg = reason instanceof Error ? reason.message : String(reason);
        setAuthError(msg);
        if (/inválido|Falta|401/i.test(msg)) {
          setToken(null);
          try {
            sessionStorage.removeItem(SESSION_KEY);
          } catch {
            // ignore storage errors
          }
        }
      } finally {
        setLoadingJobs(false);
      }
    },
    [onDatasetsChanged],
  );

  useEffect(() => {
    if (!open || !token) return;
    void loadJobs(token);
  }, [open, token, loadJobs]);

  useEffect(() => {
    if (!open || !token) return;
    const hasActive = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (!hasActive) return;
    const timer = window.setInterval(() => void loadJobs(token), 8000);
    return () => window.clearInterval(timer);
  }, [open, token, jobs, loadJobs]);

  if (!open) return null;

  const onUnlock = async (event: FormEvent) => {
    event.preventDefault();
    const candidate = tokenInput.trim();
    if (!candidate) return;
    setVerifying(true);
    setAuthError(null);
    try {
      const result = await fetchAdminJobs(candidate);
      setToken(candidate);
      setJobs(result.jobs);
      setTokenInput("");
      try {
        sessionStorage.setItem(SESSION_KEY, candidate);
      } catch {
        // ignore storage errors
      }
    } catch (reason) {
      setAuthError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setVerifying(false);
    }
  };

  const onLock = () => {
    setToken(null);
    setJobs([]);
    setSubmitNotice(null);
    setSubmitError(null);
    try {
      sessionStorage.removeItem(SESSION_KEY);
    } catch {
      // ignore storage errors
    }
  };

  const onIngestSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!token) return;
    setSubmitting(true);
    setSubmitError(null);
    setSubmitNotice(null);
    try {
      const targetId = datasetMode === "existing" ? existingId : newId.trim();
      const { job } = await submitAdminIngest(token, {
        youtube_url: youtubeUrl.trim(),
        dataset_mode: datasetMode,
        dataset_id: targetId,
        dataset_label: datasetMode === "new" ? newLabel.trim() : undefined,
        language,
        audio_embedding_source: audioSource,
      });
      setJobs((current) => [job, ...current]);
      setYoutubeUrl("");
      setSubmitNotice(copy.adminJobQueued(job.id, job.dataset_id));
    } catch (reason) {
      setSubmitError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <aside className="admin-drawer" aria-label={copy.adminTitle}>
      <header>
        <strong>{copy.adminTitle}</strong>
        <div className="admin-header-actions">
          {token && (
            <button type="button" className="quiet" onClick={onLock}>
              {copy.adminLock}
            </button>
          )}
          <button type="button" onClick={onClose}>
            {copy.adminClose}
          </button>
        </div>
      </header>

      <div className="admin-body">
        {!token ? (
          <form className="admin-form" onSubmit={(e) => void onUnlock(e)}>
            <p className="admin-hint">{copy.adminTokenHint}</p>
            <label>
              {copy.adminTokenLabel}
              <input
                type="password"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="ADMIN_API_TOKEN"
                autoFocus
              />
            </label>
            {authError && <p className="notice error">{authError}</p>}
            <button className="primary" type="submit" disabled={verifying || !tokenInput.trim()}>
              {verifying ? copy.adminVerifying : copy.adminUnlock}
            </button>
          </form>
        ) : (
          <>
            <form className="admin-form" onSubmit={(e) => void onIngestSubmit(e)}>
              <label>
                {copy.adminYoutubeLabel}
                <input
                  type="url"
                  required
                  value={youtubeUrl}
                  onChange={(e) => setYoutubeUrl(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=..."
                />
              </label>

              <fieldset className="admin-mode-group">
                <legend>{copy.adminDatasetMode}</legend>
                <label className="toggle">
                  <input
                    type="radio"
                    name="dataset-mode"
                    checked={datasetMode === "existing"}
                    onChange={() => setDatasetMode("existing")}
                    disabled={!datasets.length}
                  />
                  {copy.adminModeExisting}
                </label>
                <label className="toggle">
                  <input
                    type="radio"
                    name="dataset-mode"
                    checked={datasetMode === "new"}
                    onChange={() => setDatasetMode("new")}
                  />
                  {copy.adminModeNew}
                </label>
              </fieldset>

              {datasetMode === "existing" ? (
                <label>
                  {copy.dataset}
                  <select
                    value={existingId}
                    onChange={(e) => setExistingId(e.target.value)}
                    required
                  >
                    {datasets.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.label} ({d.id})
                      </option>
                    ))}
                  </select>
                </label>
              ) : (
                <div className="admin-new-dataset">
                  <label>
                    {copy.adminNewLabel}
                    <input
                      required
                      value={newLabel}
                      onChange={(e) => {
                        setNewLabel(e.target.value);
                        if (!newIdEdited) setNewId(slugify(e.target.value));
                      }}
                      placeholder="Ej. Entrevista Economía 2026"
                    />
                  </label>
                  <label>
                    {copy.adminNewId}
                    <input
                      required
                      value={newId}
                      onChange={(e) => {
                        setNewIdEdited(true);
                        setNewId(e.target.value.toLowerCase());
                      }}
                      placeholder="entrevista-economia-2026"
                      pattern="[a-z0-9][a-z0-9_-]{1,62}"
                    />
                  </label>
                  <label>
                    {copy.language}
                    <select value={language} onChange={(e) => setLanguage(e.target.value)}>
                      <option value="es">Español (es)</option>
                      <option value="en">English (en)</option>
                    </select>
                  </label>
                </div>
              )}

              <label>
                {copy.adminAudioModel}
                <select
                  value={audioSource}
                  onChange={(e) =>
                    setAudioSource(e.target.value as "auto" | "embeddinggemma" | "gemini")
                  }
                >
                  <option value="auto">auto (worker default)</option>
                  <option value="embeddinggemma">embeddinggemma (768d)</option>
                  <option value="gemini">gemini-embedding-2 (768d)</option>
                </select>
              </label>

              {submitError && <p className="notice error">{submitError}</p>}
              {submitNotice && <p className="notice">{submitNotice}</p>}

              <button className="primary" type="submit" disabled={submitting || !youtubeUrl.trim()}>
                {submitting ? copy.adminSubmitting : copy.adminSubmit}
              </button>
              <p className="admin-hint">{copy.adminWorkerHint}</p>
            </form>

            <section className="admin-jobs">
              <div className="admin-jobs-header">
                <strong>{copy.adminJobsTitle}</strong>
                <button
                  type="button"
                  className="quiet"
                  onClick={() => void loadJobs(token)}
                  disabled={loadingJobs}
                >
                  {loadingJobs ? "…" : copy.adminRefresh}
                </button>
              </div>
              {jobs.length === 0 ? (
                <p className="admin-hint">{copy.adminNoJobs}</p>
              ) : (
                <ul className="admin-job-list">
                  {jobs.map((job) => (
                    <li key={job.id} className="admin-job-item">
                      <div className="admin-job-top">
                        <span className={`job-badge job-${job.status}`}>{job.status}</span>
                        <code>#{job.id}</code>
                        <strong>{job.dataset_id}</strong>
                        <span className="job-mode">
                          ({job.dataset_mode === "new" ? copy.adminModeNew : copy.adminModeExisting})
                        </span>
                      </div>
                      <p className="admin-job-url">{job.youtube_url}</p>
                      {job.status_message && <p className="admin-job-msg">{job.status_message}</p>}
                      {job.error_message && (
                        <p className="admin-job-err">{job.error_message}</p>
                      )}
                      {job.segments_published != null && (
                        <p className="admin-job-msg">
                          {copy.adminSegmentsPublished(job.segments_published)}
                        </p>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </>
        )}
      </div>
    </aside>
  );
}
