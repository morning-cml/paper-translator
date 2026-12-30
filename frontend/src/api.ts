import type {
  AppConfigState,
  BilingualLayout,
  BlockInspectItem,
  BlocksInspectResponse,
  DeepSeekPricingSnapshot,
  GlossaryEntry,
  JobItem,
  LanguageOption,
  PartialWritebackResult,
  ProviderPreset,
  TMMatchItem,
  TokenLedgerEntry,
  TokenUsageSummary,
  WorkbenchEventPayload,
} from "./types";

let runtimeToken = "";

export function getWorkbenchToken(): string {
  if (runtimeToken) return runtimeToken;
  const meta = document.querySelector<HTMLMetaElement>('meta[name="workbench-token"]');
  if (meta?.content) {
    runtimeToken = meta.content.trim();
    return runtimeToken;
  }
  return "";
}

export function setWorkbenchToken(token: string): void {
  runtimeToken = token.trim();
}

export function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getWorkbenchToken();
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (token) {
    headers["X-Workbench-Token"] = token;
  }
  return headers;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers ?? {});
  const token = getWorkbenchToken();
  if (token) {
    headers.set("X-Workbench-Token", token);
  }
  const resp = await fetch(url, {
    ...init,
    headers,
    credentials: "same-origin",
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errJson = (await resp.json()) as { detail?: string };
      if (errJson?.detail) detail = errJson.detail;
    } catch {
      // keep status message
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function unlockWorkbench(token: string): Promise<boolean> {
  const resp = await fetch("/auth/unlock", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "same-origin",
    body: JSON.stringify({ token }),
  });
  if (!resp.ok) return false;
  setWorkbenchToken(token);
  return true;
}

export async function checkAuthStatus(): Promise<boolean> {
  try {
    await apiFetch<{ authenticated: boolean }>("/api/auth/status");
    return true;
  } catch {
    return false;
  }
}

// ---- Jobs ----

export async function fetchJobs(): Promise<JobItem[]> {
  const res = await apiFetch<{ jobs: JobItem[] }>("/api/jobs");
  return res.jobs;
}

export async function fetchJobDetail(jobId: string): Promise<JobItem> {
  const res = await apiFetch<{ job: JobItem }>(`/api/jobs/${encodeURIComponent(jobId)}`);
  return res.job;
}

export interface SubmitOptions {
  source_lang: string;
  target_lang: string;
  domain: string;
  pause_for_glossary_review: boolean;
  enable_critic: boolean;
  enable_vlm?: boolean;
  bilingual_layout?: BilingualLayout;
}

export async function uploadDocumentJob(file: File, opts: SubmitOptions): Promise<JobItem> {
  const form = new FormData();
  form.append("file", file);
  form.append("source_lang", opts.source_lang);
  form.append("target_lang", opts.target_lang);
  form.append("domain", opts.domain);
  form.append("pause_for_glossary_review", String(opts.pause_for_glossary_review));
  form.append("enable_critic", String(opts.enable_critic));
  if (opts.enable_vlm !== undefined) {
    form.append("enable_vlm", String(opts.enable_vlm));
  }
  if (opts.bilingual_layout) {
    form.append("bilingual_layout", opts.bilingual_layout);
  }

  const res = await apiFetch<{ job: JobItem }>("/api/jobs/upload", {
    method: "POST",
    body: form,
  });
  return res.job;
}

export async function submitArxivJob(arxivRef: string, opts: SubmitOptions): Promise<JobItem> {
  const res = await apiFetch<{ job: JobItem }>("/api/jobs/arxiv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ arxiv_ref: arxivRef, ...opts }),
  });
  return res.job;
}

export async function pauseJob(jobId: string): Promise<JobItem> {
  const res = await apiFetch<{ job: JobItem }>(`/api/jobs/${encodeURIComponent(jobId)}/pause`, {
    method: "POST",
  });
  return res.job;
}

export async function resumeJob(jobId: string): Promise<JobItem> {
  const res = await apiFetch<{ job: JobItem }>(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
    method: "POST",
  });
  return res.job;
}

export async function cancelJob(jobId: string): Promise<JobItem> {
  const res = await apiFetch<{ job: JobItem }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
  return res.job;
}

export async function approveGlossary(jobId: string): Promise<JobItem> {
  const res = await apiFetch<{ job: JobItem }>(
    `/api/jobs/${encodeURIComponent(jobId)}/glossary/approve`,
    { method: "POST" }
  );
  return res.job;
}

export async function deleteJob(jobId: string): Promise<void> {
  await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
}

export async function retryFailedBlocks(
  jobId: string,
  payload?: { model?: string; instruction?: string }
): Promise<{
  retried_count: number;
  retried_block_ids: string[];
  writeback: PartialWritebackResult | null;
}> {
  return apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/retry-failed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: payload?.model || null,
      instruction: payload?.instruction || "",
      rerender: true,
    }),
  });
}

// ---- Blocks & Refinement ----

export async function fetchJobBlocks(
  jobId: string,
  params?: { page_index?: number; failed_only?: boolean; q?: string }
): Promise<BlocksInspectResponse> {
  const qs = new URLSearchParams();
  if (params?.page_index !== undefined) qs.set("page_index", String(params.page_index));
  if (params?.failed_only) qs.set("failed_only", "true");
  if (params?.q) qs.set("q", params.q);
  const query = qs.toString() ? `?${qs.toString()}` : "";
  return apiFetch<BlocksInspectResponse>(`/api/jobs/${encodeURIComponent(jobId)}/blocks${query}`);
}

export async function editJobBlock(
  jobId: string,
  blockId: string,
  body: {
    translated_text: string;
    is_tagged: boolean;
    user_locked: boolean;
    note: string;
    rerender: boolean;
  }
): Promise<{
  block: BlockInspectItem;
  warnings: string[];
  writeback: PartialWritebackResult | null;
}> {
  return apiFetch(
    `/api/jobs/${encodeURIComponent(jobId)}/blocks/${encodeURIComponent(blockId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }
  );
}

export async function retranslateJobBlock(
  jobId: string,
  blockId: string,
  body: {
    model?: string | null;
    provider?: string | null;
    instruction: string;
    lock_after: boolean;
    rerender: boolean;
  }
): Promise<{
  block: BlockInspectItem;
  model: string;
  warnings: string[];
  writeback: PartialWritebackResult | null;
}> {
  return apiFetch(
    `/api/jobs/${encodeURIComponent(jobId)}/blocks/${encodeURIComponent(blockId)}/retranslate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }
  );
}

export async function unlockJobBlock(jobId: string, blockId: string): Promise<void> {
  await apiFetch(
    `/api/jobs/${encodeURIComponent(jobId)}/blocks/${encodeURIComponent(blockId)}/override`,
    { method: "DELETE" }
  );
}

export async function exportJobArtifact(
  jobId: string,
  artifactKind: string,
  filename?: string
): Promise<{ exported: boolean; filename: string; path: string; size_bytes: number }> {
  return apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ artifact_kind: artifactKind, filename: filename || null }),
  });
}

export async function buildJobArtifact(
  jobId: string,
  body: {
    artifact_kind: "bilingual_pdf" | "bilingual_reflow_pdf" | "bilingual_html";
    bilingual_layout?: BilingualLayout;
  }
): Promise<{
  built: boolean;
  artifact_kind: string;
  filename: string;
  job: JobItem;
}> {
  return apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/artifacts/build`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function revealJobArtifact(
  jobId: string,
  target: string | { artifact_kind?: string; path?: string }
): Promise<void> {
  const payload = typeof target === "string" ? { artifact_kind: target } : target;
  await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/reveal`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

// ---- Glossary & TM ----

export async function fetchGlossary(params: {
  source_lang: string;
  target_lang: string;
  domain?: string;
  doc_id?: string;
  include_global?: boolean;
  q?: string;
}): Promise<GlossaryEntry[]> {
  const qs = new URLSearchParams();
  qs.set("source_lang", params.source_lang);
  qs.set("target_lang", params.target_lang);
  if (params.domain) qs.set("domain", params.domain);
  if (params.doc_id) qs.set("doc_id", params.doc_id);
  if (params.include_global !== undefined) qs.set("include_global", String(params.include_global));
  if (params.q) qs.set("q", params.q);
  const res = await apiFetch<{ entries: GlossaryEntry[] }>(`/api/glossary?${qs.toString()}`);
  return res.entries;
}

export async function upsertGlossaryTerm(body: {
  source_term: string;
  target_term: string;
  source_lang: string;
  target_lang: string;
  domain: string;
  scope: string;
  doc_id: string;
  note: string;
  user_locked: boolean;
}): Promise<GlossaryEntry> {
  const res = await apiFetch<{ entry: GlossaryEntry }>("/api/glossary", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.entry;
}

export async function updateGlossaryTerm(
  entryId: number,
  body: {
    source_term?: string;
    target_term?: string;
    note?: string;
    user_locked?: boolean;
  }
): Promise<GlossaryEntry> {
  const res = await apiFetch<{ entry: GlossaryEntry }>(`/api/glossary/${entryId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.entry;
}

export async function deleteGlossaryTerm(entryId: number): Promise<void> {
  await apiFetch(`/api/glossary/${entryId}`, { method: "DELETE" });
}

export async function importGlossaryCsv(
  file: File,
  params: { source_lang: string; target_lang: string; domain: string }
): Promise<{ inserted: number; updated: number; skipped_duplicates: number }> {
  const form = new FormData();
  form.append("file", file);
  form.append("source_lang", params.source_lang);
  form.append("target_lang", params.target_lang);
  form.append("domain", params.domain);
  const res = await apiFetch<{
    report: { inserted: number; updated: number; skipped_duplicates: number };
  }>("/api/glossary/import-csv", {
    method: "POST",
    body: form,
  });
  return res.report;
}

export async function importLegacyGlossary(params: {
  source_lang: string;
  target_lang: string;
  domain: string;
}): Promise<{ inserted: number; updated: number; skipped_duplicates: number }> {
  const res = await apiFetch<{
    report: { inserted: number; updated: number; skipped_duplicates: number };
  }>("/api/glossary/import-legacy", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return res.report;
}

export async function searchTM(params: {
  q: string;
  source_lang: string;
  target_lang: string;
  min_similarity?: number;
  limit?: number;
}): Promise<TMMatchItem[]> {
  const qs = new URLSearchParams();
  qs.set("q", params.q);
  qs.set("source_lang", params.source_lang);
  qs.set("target_lang", params.target_lang);
  if (params.min_similarity !== undefined) qs.set("min_similarity", String(params.min_similarity));
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  const res = await apiFetch<{ matches: TMMatchItem[] }>(`/api/tm/search?${qs.toString()}`);
  return res.matches;
}

export async function deleteTMEntry(cacheKey: string): Promise<void> {
  await apiFetch(`/api/tm/${encodeURIComponent(cacheKey)}`, { method: "DELETE" });
}

// ---- System / Config / Ledger ----

export async function fetchConfig(): Promise<{
  config: AppConfigState;
  deepseek_pricing: DeepSeekPricingSnapshot;
  providers: Record<string, ProviderPreset>;
  languages: LanguageOption[];
}> {
  return apiFetch("/api/config");
}

export async function saveConfig(
  updates: Partial<AppConfigState> & { clear_api_key?: boolean; clear_vlm_api_key?: boolean }
): Promise<AppConfigState> {
  const res = await apiFetch<{ config: AppConfigState }>("/api/config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
  return res.config;
}

export async function fetchLedgerSummary(jobId?: string): Promise<{
  summary: TokenUsageSummary;
  recent_entries: TokenLedgerEntry[];
}> {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : "";
  return apiFetch(`/api/ledger/summary${qs}`);
}

// ---- Authenticated Fetch-Based SSE Stream (zero token in URL) ----

export function subscribeEvents(
  onEvent: (ev: WorkbenchEventPayload) => void,
  onError?: (err: unknown) => void
): () => void {
  const controller = new AbortController();
  let stopped = false;

  async function pump(): Promise<void> {
    while (!stopped) {
      try {
        const resp = await fetch("/api/events", {
          headers: authHeaders({ Accept: "text/event-stream" }),
          credentials: "same-origin",
          signal: controller.signal,
        });
        if (!resp.ok || !resp.body) {
          throw new Error(`SSE HTTP ${resp.status}`);
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (!stopped) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split("\n\n");
          buffer = frames.pop() ?? "";
          for (const frame of frames) {
            const dataLines = frame
              .split("\n")
              .filter((ln) => ln.startsWith("data:"))
              .map((ln) => ln.slice(5).trim());
            if (!dataLines.length) continue;
            try {
              const parsed = JSON.parse(dataLines.join("\n")) as WorkbenchEventPayload;
              if (parsed.event !== "heartbeat") {
                onEvent(parsed);
              }
            } catch {
              // ignore malformed keep-alive chunk
            }
          }
        }
      } catch (err) {
        if (stopped || controller.signal.aborted) break;
        onError?.(err);
      }
      if (!stopped) {
        await new Promise((resolve) => setTimeout(resolve, 2500));
      }
    }
  }

  void pump();
  return () => {
    stopped = true;
    controller.abort();
  };
}
