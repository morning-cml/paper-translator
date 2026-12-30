import type { JobItem } from "../types";

const KNOWN_SUFFIXES = [
  ".tar.gz",
  ".tar.bz2",
  ".tar.xz",
  ".tex.gz",
  ".pdf",
  ".tex",
  ".tgz",
  ".gz",
  ".zip",
  ".tar",
  ".docx",
  ".pptx",
  ".epub",
  ".markdown",
  ".md",
  ".html",
  ".htm",
  ".srt",
];

function extractCanonicalArxivId(raw: string | null | undefined): string | null {
  const s = (raw || "").trim();
  if (!s) return null;
  let cand = s;
  const urlMatch = s.match(/^https?:\/\/(?:[a-z0-9-]+\.)?arxiv\.org\/(?:abs|pdf|e-print|src|format|html)\/(.+?)(?:\.pdf|\.tar\.gz|\.tgz|\.gz)?$/i);
  if (urlMatch) {
    cand = urlMatch[1].replace(/^\/+|\/+$/g, "");
  } else if (cand.toLowerCase().startsWith("arxiv:")) {
    cand = cand.slice(6).trim();
  }
  for (const suf of [".pdf", ".tar.gz", ".tgz", ".gz"]) {
    if (cand.toLowerCase().endsWith(suf)) {
      cand = cand.slice(0, -suf.length);
      break;
    }
  }
  if (/^\d{4}\.\d{4,5}(?:v\d+)?$/.test(cand) || /^[a-z-]+(?:\.[A-Z]{2})?\/\d{7}(?:v\d+)?$/.test(cand)) {
    return cand;
  }
  return null;
}

function stripKnownFileSuffix(name: string): string {
  const lower = name.toLowerCase();
  for (const suf of KNOWN_SUFFIXES) {
    if (lower.endsWith(suf) && name.length > suf.length) {
      return name.slice(0, -suf.length);
    }
  }
  return name;
}

function isTruncatedArxivTitle(title: string, arxivId: string | null): boolean {
  const cleaned = title.replace(/\s+/g, " ").trim();
  if (!cleaned) return true;
  if (!arxivId) return false;
  const bare = cleaned.toLowerCase().startsWith("arxiv:") ? cleaned.slice(6).trim() : cleaned;
  if (bare === arxivId) return false;
  if (/^\d{1,4}$/.test(bare)) return true;
  if (arxivId.startsWith(`${bare}.`) || arxivId.startsWith(`${bare}/`)) return true;
  if (arxivId.includes("/") && bare === arxivId.split("/", 2)[1]) return true;
  return false;
}

export interface JobDisplayInfo {
  /** Full canonical identifier (e.g. "arXiv:2612.47188" or "2026_ICM_Problem_D.pdf") */
  identifier: string;
  /** Extracted paper title if meaningful and distinct from identifier, else null */
  paperTitle: string | null;
  /** Main headline text for cards */
  primaryTitle: string;
  /** Secondary identifier line shown alongside title when distinct */
  secondaryIdentifier: string | null;
  /** Single-line identifier-first label for compact chips/dropdowns */
  compactLabel: string;
  /** Full hover tooltip */
  fullTooltip: string;
  /** True when the job represents an arXiv submission */
  isArxiv: boolean;
}

function hasKnownFileSuffix(name: string): boolean {
  const lower = name.trim().toLowerCase();
  return KNOWN_SUFFIXES.some((suf) => lower.endsWith(suf) && lower.length > suf.length);
}

export function getJobDisplayInfo(job: JobItem): JobDisplayInfo {
  const explicitArxivId =
    extractCanonicalArxivId(job.arxiv_id) || extractCanonicalArxivId(job.arxiv_ref);
  const inferredBareArxivId =
    !explicitArxivId && !hasKnownFileSuffix(job.source_name || "")
      ? extractCanonicalArxivId(job.source_name) || extractCanonicalArxivId(job.source_path)
      : null;
  const arxivId = explicitArxivId || inferredBareArxivId;
  const truncationRefId =
    arxivId || extractCanonicalArxivId(job.source_name) || extractCanonicalArxivId(job.source_path);

  const sourcePathLeaf = (job.source_path || "").split(/[\\/]/).filter(Boolean).pop() || "";
  const identifier =
    (job.display_identifier || "").trim() ||
    (arxivId ? `arXiv:${arxivId}` : "") ||
    (job.source_name || "").trim() ||
    sourcePathLeaf ||
    job.job_id;

  const rawTitle = (job.title || "").replace(/\s+/g, " ").trim();
  const idBare = identifier.toLowerCase().startsWith("arxiv:")
    ? identifier.slice(6).trim()
    : identifier;
  const idNoSuffix = stripKnownFileSuffix(identifier);

  const hasDistinctTitle =
    Boolean(rawTitle) &&
    !isTruncatedArxivTitle(rawTitle, truncationRefId) &&
    rawTitle.toLowerCase() !== identifier.toLowerCase() &&
    rawTitle.toLowerCase() !== idBare.toLowerCase() &&
    rawTitle.toLowerCase() !== idNoSuffix.toLowerCase();

  const paperTitle = hasDistinctTitle ? rawTitle : null;
  const primaryTitle = paperTitle || identifier;
  const secondaryIdentifier = paperTitle ? identifier : null;
  const compactLabel = paperTitle ? `${identifier} · ${paperTitle}` : identifier;
  const fullTooltip = paperTitle ? `${identifier} — ${paperTitle}` : identifier;

  return {
    identifier,
    paperTitle,
    primaryTitle,
    secondaryIdentifier,
    compactLabel,
    fullTooltip,
    isArxiv: Boolean(arxivId),
  };
}
