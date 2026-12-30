import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Download,
  Eye,
  FileCode2,
  FileText,
  FolderOpen,
  Maximize2,
  RefreshCw,
  Sparkles,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { authHeaders, buildJobArtifact, exportJobArtifact, revealJobArtifact } from "../api";
import type { BilingualLayout, BlockInspectItem, JobItem } from "../types";
import { PdfCanvasPane } from "./PdfCanvasPane";
import { getJobDisplayInfo } from "../utils/jobDisplay";

export type ExportPreviewCategory =
  | "translated"
  | "bilingual_pdf"
  | "bilingual_reflow_pdf"
  | "bilingual_html";

interface ExportPageProps {
  job: JobItem | null;
  jobs: JobItem[];
  blocks: BlockInspectItem[];
  blocksLoading?: boolean;
  onSelectJob: (jobId: string) => void;
  onBack: () => void;
  onJobUpdated: (job: JobItem) => void;
  onRefreshJobs: () => Promise<void>;
  onToast: (msg: string) => void;
}

interface ExportResultInfo {
  category: string;
  label: string;
  artifact_kind: string;
  filename: string;
  path: string;
  size_bytes: number;
}

const LAYOUT_LABELS: Record<BilingualLayout, string> = {
  side_by_side: "左右并排",
  interleaved: "前后交替页",
  top_bottom: "上下对照",
  latex_inline: "LaTeX 源码段下双语",
};

const DEFAULT_PAGES: Record<ExportPreviewCategory, number> = {
  translated: 1,
  bilingual_pdf: 1,
  bilingual_reflow_pdf: 1,
  bilingual_html: 1,
};

const DEFAULT_NUM_PAGES: Record<ExportPreviewCategory, number> = {
  translated: 0,
  bilingual_pdf: 0,
  bilingual_reflow_pdf: 0,
  bilingual_html: 0,
};

const DEFAULT_ZOOMS: Record<ExportPreviewCategory, number> = {
  translated: 1.0,
  bilingual_pdf: 0.75,
  bilingual_reflow_pdf: 1.0,
  bilingual_html: 1.0,
};

const DEFAULT_DIMS: Record<ExportPreviewCategory, { w: number; h: number }> = {
  translated: { w: 612, h: 792 },
  bilingual_pdf: { w: 1190, h: 842 },
  bilingual_reflow_pdf: { w: 595, h: 842 },
  bilingual_html: { w: 612, h: 792 },
};

function formatBytes(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(2)} MB`;
}

function clampZoom(val: number, min = 0.25, max = 2.2): number {
  return Math.max(min, Math.min(max, +val.toFixed(2)));
}

function computeAutoFitZoom(dimsW: number, containerW: number): number {
  const availW = Math.max(220, containerW - 44);
  const rawFit = availW / Math.max(1, dimsW);
  return dimsW > 850
    ? clampZoom(rawFit, 0.25, 1.15)
    : clampZoom(Math.min(1.1, rawFit), 0.3, 1.1);
}

function normalizeLayoutForTrack(
  layout: BilingualLayout | undefined,
  track: string | undefined
): BilingualLayout {
  if (!layout) return "side_by_side";
  if (track !== "latex" && layout === "latex_inline") return "side_by_side";
  return layout;
}

export const ExportPage: React.FC<ExportPageProps> = ({
  job,
  jobs,
  blocks,
  blocksLoading = false,
  onSelectJob,
  onBack,
  onJobUpdated,
  onRefreshJobs,
  onToast,
}) => {
  const [selectedCategory, setSelectedCategory] = useState<ExportPreviewCategory>("translated");
  const [selectedLayout, setSelectedLayout] = useState<BilingualLayout>(() =>
    normalizeLayoutForTrack(job?.bilingual_layout, job?.track)
  );
  const [pageByCategory, setPageByCategory] =
    useState<Record<ExportPreviewCategory, number>>(DEFAULT_PAGES);
  const [numPagesByCategory, setNumPagesByCategory] =
    useState<Record<ExportPreviewCategory, number>>(DEFAULT_NUM_PAGES);
  const [zoomByCategory, setZoomByCategory] =
    useState<Record<ExportPreviewCategory, number>>(DEFAULT_ZOOMS);
  const [baseDimsByCategory, setBaseDimsByCategory] =
    useState<Record<ExportPreviewCategory, { w: number; h: number }>>(DEFAULT_DIMS);

  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [busyMessage, setBusyMessage] = useState<string>("");
  const [errorMessage, setErrorMessage] = useState<string>("");
  const [lastResult, setLastResult] = useState<ExportResultInfo | null>(null);

  const [htmlPreview, setHtmlPreview] = useState<{
    url: string;
    nonce: number;
    content: string;
  } | null>(null);
  const [htmlLoading, setHtmlLoading] = useState(false);
  const [htmlError, setHtmlError] = useState("");
  const [htmlReloadNonce, setHtmlReloadNonce] = useState(0);

  const previewBodyRef = useRef<HTMLDivElement>(null);
  const previewScrollRef = useRef<HTMLDivElement>(null);
  const autoFittedKeysRef = useRef<Set<string>>(new Set());
  const manualZoomedCategoriesRef = useRef<Set<ExportPreviewCategory>>(new Set());
  const measuredCategoriesRef = useRef<Set<ExportPreviewCategory>>(new Set());
  const baseDimsRef = useRef<Record<ExportPreviewCategory, { w: number; h: number }>>(DEFAULT_DIMS);
  baseDimsRef.current = baseDimsByCategory;
  const lastObservedWidthRef = useRef<number>(0);
  const buildOpIdRef = useRef(0);
  const exportOpIdRef = useRef(0);
  const layoutTouchedRef = useRef(false);

  const jobId = job?.job_id ?? null;

  // Reset per-job export & preview state whenever active job switches
  useEffect(() => {
    buildOpIdRef.current += 1;
    exportOpIdRef.current += 1;
    layoutTouchedRef.current = false;
    setSelectedCategory("translated");
    setSelectedLayout(normalizeLayoutForTrack(job?.bilingual_layout, job?.track));
    setPageByCategory({ ...DEFAULT_PAGES });
    setNumPagesByCategory({ ...DEFAULT_NUM_PAGES });
    setZoomByCategory({ ...DEFAULT_ZOOMS });
    setBaseDimsByCategory({ ...DEFAULT_DIMS });
    setBusyAction(null);
    setBusyMessage("");
    setErrorMessage("");
    setLastResult(null);
    setHtmlPreview(null);
    setHtmlLoading(false);
    setHtmlError("");
    setHtmlReloadNonce(0);
    autoFittedKeysRef.current.clear();
    manualZoomedCategoriesRef.current.clear();
    measuredCategoriesRef.current.clear();
    lastObservedWidthRef.current = 0;
  }, [jobId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Invalidate any in-flight build/export callbacks on unmount
  useEffect(() => {
    return () => {
      buildOpIdRef.current += 1;
      exportOpIdRef.current += 1;
    };
  }, []);

  // Re-fit non-manually-zoomed PDF categories smoothly whenever the preview container resizes
  useEffect(() => {
    const el = previewBodyRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    let rafId = 0;
    const observer = new ResizeObserver(() => {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        const containerW =
          previewScrollRef.current?.clientWidth || previewBodyRef.current?.clientWidth || 0;
        if (containerW < 200) return;
        if (Math.abs(containerW - lastObservedWidthRef.current) < 8) return;
        lastObservedWidthRef.current = containerW;
        if (measuredCategoriesRef.current.size === 0) return;
        setZoomByCategory((prev) => {
          let changed = false;
          const next = { ...prev };
          for (const cat of measuredCategoriesRef.current) {
            if (manualZoomedCategoriesRef.current.has(cat)) continue;
            const dims = baseDimsRef.current[cat];
            if (!dims || dims.w <= 0) continue;
            const target = computeAutoFitZoom(dims.w, containerW);
            if (Math.abs(next[cat] - target) >= 0.01) {
              next[cat] = target;
              changed = true;
            }
          }
          return changed ? next : prev;
        });
      });
    });
    observer.observe(el);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      observer.disconnect();
    };
  }, [jobId]);

  // Keep selectedLayout aligned with refreshed backend manifest unless user chose a layout
  useEffect(() => {
    if (!layoutTouchedRef.current && !busyAction && job?.bilingual_layout) {
      setSelectedLayout(normalizeLayoutForTrack(job.bilingual_layout, job.track));
    }
  }, [job?.bilingual_layout, job?.track, busyAction]);

  const isCompleted = job?.status === "completed";
  const track = job?.track || "pdf";
  const isPdfTrack = track === "pdf";
  const isLatexTrack = track === "latex";
  const isTrackC = !isPdfTrack && !isLatexTrack;

  const translatedPdfArtifact = job?.artifacts?.translated_pdf;
  const translatedOutArtifact = job?.artifacts?.translated_output;
  const translatedKind = translatedPdfArtifact?.available ? "translated_pdf" : "translated_output";
  const translatedAvailable = Boolean(
    translatedPdfArtifact?.available || translatedOutArtifact?.available
  );

  const biPdfArtifact = job?.artifacts?.bilingual_pdf;
  const biPdfReady = Boolean(biPdfArtifact?.available);
  const biPdfBuildable = Boolean(biPdfArtifact?.buildable);
  const biPdfSupported = isPdfTrack || isLatexTrack;
  const savedLayout: BilingualLayout = normalizeLayoutForTrack(job?.bilingual_layout, track);
  const layoutNeedsBuild = biPdfSupported && selectedLayout !== savedLayout;

  const reflowArtifact = job?.artifacts?.bilingual_reflow_pdf;
  const reflowReady = Boolean(reflowArtifact?.available);
  const reflowBuildable = Boolean(reflowArtifact?.buildable);

  const htmlArtifact = job?.artifacts?.bilingual_html;
  const htmlReady = Boolean(htmlArtifact?.available);
  const htmlBuildable = Boolean(htmlArtifact?.buildable);
  const htmlUrl = htmlReady ? (htmlArtifact?.url ?? null) : null;

  const biNativeAvailable = Boolean(job?.artifacts?.bilingual_output?.available);

  // Fetch authenticated bilingual HTML text for sandboxed srcDoc iframe preview
  useEffect(() => {
    if (selectedCategory !== "bilingual_html" || !htmlUrl) {
      setHtmlLoading(false);
      setHtmlError("");
      return;
    }
    if (htmlPreview && htmlPreview.url === htmlUrl && htmlPreview.nonce === htmlReloadNonce) {
      return;
    }

    const controller = new AbortController();
    setHtmlLoading(true);
    setHtmlError("");

    fetch(htmlUrl, {
      headers: authHeaders(),
      credentials: "same-origin",
      signal: controller.signal,
    })
      .then(async (resp) => {
        if (!resp.ok) {
          throw new Error(`加载双语 HTML 预览失败 (HTTP ${resp.status})`);
        }
        return resp.text();
      })
      .then((text) => {
        if (controller.signal.aborted) return;
        setHtmlPreview({ url: htmlUrl, nonce: htmlReloadNonce, content: text });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setHtmlError(err instanceof Error ? err.message : "双语 HTML 预览加载失败");
      })
      .finally(() => {
        if (!controller.signal.aborted) setHtmlLoading(false);
      });

    return () => controller.abort();
  }, [selectedCategory, htmlUrl, htmlReloadNonce]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleBuildPreview = useCallback(
    async (
      category: "bilingual_pdf" | "bilingual_reflow_pdf" | "bilingual_html",
      layoutOverride?: BilingualLayout
    ): Promise<boolean> => {
      if (!job || !isCompleted) return false;
      const opId = ++buildOpIdRef.current;
      const targetLayout = layoutOverride ?? selectedLayout;
      const label =
        category === "bilingual_pdf"
          ? biPdfSupported
            ? `双语拼版 PDF（${LAYOUT_LABELS[targetLayout]}）`
            : "双语拼版 PDF"
          : category === "bilingual_reflow_pdf"
            ? "流式双语 PDF"
            : "双语阅读 HTML";

      setBusyAction(`build:${category}`);
      setBusyMessage(`正在生成${label}预览（仅用于预览，不会自动导出）...`);
      setErrorMessage("");
      try {
        const built = await buildJobArtifact(job.job_id, {
          artifact_kind: category,
          bilingual_layout:
            category === "bilingual_pdf" && biPdfSupported ? targetLayout : undefined,
        });
        if (buildOpIdRef.current !== opId) return false;
        onJobUpdated(built.job);
        if (category === "bilingual_pdf" && built.job.bilingual_layout) {
          const actualLayout = normalizeLayoutForTrack(built.job.bilingual_layout, built.job.track);
          setSelectedLayout(actualLayout);
          if (biPdfSupported && actualLayout !== targetLayout) {
            onToast(
              `原文 PDF 不可用，已自动回退为「${LAYOUT_LABELS[actualLayout]}」预览`
            );
          }
        }
        if (category === "bilingual_pdf" || category === "bilingual_reflow_pdf") {
          setPageByCategory((prev) => ({ ...prev, [category]: 1 }));
        }
        if (category === "bilingual_html") {
          setHtmlPreview(null);
          setHtmlReloadNonce((n) => n + 1);
        }
        return true;
      } catch (err) {
        if (buildOpIdRef.current !== opId) return false;
        const msg = err instanceof Error ? err.message : `生成${label}预览失败`;
        setErrorMessage(msg);
        onToast(msg);
        return false;
      } finally {
        if (buildOpIdRef.current === opId) {
          setBusyAction(null);
          setBusyMessage("");
        }
      }
    },
    [job, isCompleted, biPdfSupported, selectedLayout, onJobUpdated, onToast]
  );

  async function handleLayoutChange(nextLayout: BilingualLayout): Promise<void> {
    layoutTouchedRef.current = true;
    setSelectedLayout(nextLayout);
    setSelectedCategory("bilingual_pdf");
    if (!job || !isCompleted || !biPdfSupported) return;
    if (nextLayout !== savedLayout || !biPdfReady) {
      await handleBuildPreview("bilingual_pdf", nextLayout);
    }
  }

  async function runExport(
    category: string,
    label: string,
    artifactKind: string,
    opts?: { buildFirst?: boolean; bilingualLayout?: BilingualLayout }
  ): Promise<void> {
    if (!job || !isCompleted || busyAction) return;
    const opId = ++exportOpIdRef.current;
    setBusyAction(`export:${category}`);
    setErrorMessage("");
    try {
      if (
        opts?.buildFirst &&
        (artifactKind === "bilingual_pdf" ||
          artifactKind === "bilingual_reflow_pdf" ||
          artifactKind === "bilingual_html")
      ) {
        setBusyMessage(`正在生成${label}...`);
        const built = await buildJobArtifact(job.job_id, {
          artifact_kind: artifactKind,
          bilingual_layout: opts.bilingualLayout,
        });
        onJobUpdated(built.job);
        if (artifactKind === "bilingual_pdf" && built.job.bilingual_layout) {
          const actualLayout = normalizeLayoutForTrack(
            built.job.bilingual_layout,
            built.job.track
          );
          setSelectedLayout(actualLayout);
          if (opts.bilingualLayout && actualLayout !== opts.bilingualLayout) {
            onToast(
              `原文 PDF 不可用，已自动回退为「${LAYOUT_LABELS[actualLayout]}」并继续导出`
            );
          }
        }
        if (exportOpIdRef.current !== opId) return;
      }

      setBusyMessage(`正在导出${label}...`);
      const res = await exportJobArtifact(job.job_id, artifactKind);
      await onRefreshJobs();
      if (exportOpIdRef.current !== opId) {
        onToast(`已导出${label}：data/exports/${res.filename}`);
        return;
      }
      setLastResult({
        category,
        label,
        artifact_kind: artifactKind,
        filename: res.filename,
        path: res.path,
        size_bytes: res.size_bytes,
      });
      onToast(`已导出${label}：data/exports/${res.filename}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : `导出${label}失败`;
      if (exportOpIdRef.current === opId) {
        setErrorMessage(msg);
      }
      onToast(msg);
    } finally {
      if (exportOpIdRef.current === opId) {
        setBusyAction(null);
        setBusyMessage("");
      }
    }
  }

  async function handleReveal(
    target: string | { path?: string; artifact_kind?: string }
  ): Promise<void> {
    if (!job) return;
    try {
      await revealJobArtifact(job.job_id, target);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "打开所在目录失败");
    }
  }

  const handleNumPages = useCallback((cat: ExportPreviewCategory, n: number) => {
    setNumPagesByCategory((prev) => (prev[cat] === n ? prev : { ...prev, [cat]: n }));
    setPageByCategory((prev) => {
      const clamped = n > 0 ? Math.min(Math.max(1, prev[cat]), n) : 1;
      return prev[cat] === clamped ? prev : { ...prev, [cat]: clamped };
    });
  }, []);

  const handleBasePageDims = useCallback(
    (cat: ExportPreviewCategory, dims: { w: number; h: number }, loadedUrl: string) => {
      if (dims.w <= 0) return;
      measuredCategoriesRef.current.add(cat);
      setBaseDimsByCategory((prev) => {
        const cur = prev[cat];
        if (Math.abs(cur.w - dims.w) < 0.5 && Math.abs(cur.h - dims.h) < 0.5) return prev;
        return { ...prev, [cat]: dims };
      });
      if (!jobId || !loadedUrl) return;
      const fitKey = `${jobId}:${cat}:${loadedUrl}`;
      if (autoFittedKeysRef.current.has(fitKey)) return;
      autoFittedKeysRef.current.add(fitKey);
      manualZoomedCategoriesRef.current.delete(cat);

      const containerW =
        previewScrollRef.current?.clientWidth || previewBodyRef.current?.clientWidth || 720;
      lastObservedWidthRef.current = containerW;
      const targetZoom = computeAutoFitZoom(dims.w, containerW);
      setZoomByCategory((prev) =>
        Math.abs(prev[cat] - targetZoom) < 0.01 ? prev : { ...prev, [cat]: targetZoom }
      );
    },
    [jobId]
  );

  const updateActiveZoom = useCallback(
    (updater: number | ((prev: number) => number), opts?: { manual?: boolean }) => {
      if (opts?.manual) {
        manualZoomedCategoriesRef.current.add(selectedCategory);
      }
      setZoomByCategory((prev) => {
        const cur = prev[selectedCategory];
        const next = typeof updater === "function" ? updater(cur) : updater;
        const clamped = clampZoom(next, 0.25, 2.2);
        return cur === clamped ? prev : { ...prev, [selectedCategory]: clamped };
      });
    },
    [selectedCategory]
  );

  const handleFitWidth = useCallback(() => {
    manualZoomedCategoriesRef.current.delete(selectedCategory);
    const baseW = baseDimsByCategory[selectedCategory]?.w || 612;
    const containerW =
      previewScrollRef.current?.clientWidth || previewBodyRef.current?.clientWidth || 720;
    lastObservedWidthRef.current = containerW;
    const availW = Math.max(220, containerW - 44);
    updateActiveZoom(clampZoom(availW / baseW, 0.25, 2.2));
  }, [baseDimsByCategory, selectedCategory, updateActiveZoom]);

  const trackCPreviewBlocks = useMemo(
    () => blocks.filter((b) => b.block_type !== "header_footer"),
    [blocks]
  );

  if (!job) {
    return (
      <section className="export-page" data-page="export">
        <div className="empty-state">
          <div style={{ fontSize: 16, fontWeight: 700, color: "var(--text)" }}>
            暂无可导出的任务
          </div>
          <div>请先返回工作台导入并翻译文档。</div>
          <button
            type="button"
            className="btn btn-primary"
            data-action="back-to-proofread"
            onClick={onBack}
          >
            <ArrowLeft size={14} />
            返回校对
          </button>
        </div>
      </section>
    );
  }

  const needsBilingualRebuild = layoutNeedsBuild || (!biPdfReady && biPdfBuildable);

  // Resolve active preview PDF metadata when a PDF category is selected
  let activePdfUrl: string | null = null;
  let activePdfTitle = "";
  let activeNeedsBuild = false;
  let activeBuildKind: "bilingual_pdf" | "bilingual_reflow_pdf" | "bilingual_html" | null = null;

  if (selectedCategory === "translated") {
    if (!isTrackC) {
      activePdfUrl = translatedPdfArtifact?.available ? (translatedPdfArtifact.url ?? null) : null;
      activePdfTitle = `第一类：译文版 PDF (${job.target_lang.toUpperCase()} · v${job.artifact_version ?? 1})`;
    }
  } else if (selectedCategory === "bilingual_pdf") {
    activeBuildKind = biPdfSupported ? "bilingual_pdf" : null;
    if (biPdfSupported) {
      activeNeedsBuild = layoutNeedsBuild || (!biPdfReady && biPdfBuildable);
      activePdfUrl = !activeNeedsBuild && biPdfReady ? (biPdfArtifact?.url ?? null) : null;
      activePdfTitle = `第二类：双语拼版 PDF · ${LAYOUT_LABELS[savedLayout]} (v${job.artifact_version ?? 1})`;
    }
  } else if (selectedCategory === "bilingual_reflow_pdf") {
    activeBuildKind = "bilingual_reflow_pdf";
    activeNeedsBuild = !reflowReady && reflowBuildable;
    activePdfUrl = reflowReady ? (reflowArtifact?.url ?? null) : null;
    activePdfTitle = `第三类：流式双语 PDF (${job.target_lang.toUpperCase()} · v${job.artifact_version ?? 1})`;
  } else if (selectedCategory === "bilingual_html") {
    activeBuildKind = "bilingual_html";
    activeNeedsBuild = !htmlReady && htmlBuildable;
  }

  const isPdfPreviewCategory =
    (selectedCategory === "translated" && !isTrackC) ||
    (selectedCategory === "bilingual_pdf" && biPdfSupported) ||
    selectedCategory === "bilingual_reflow_pdf";

  const activePage = pageByCategory[selectedCategory] || 1;
  const activeNumPages = numPagesByCategory[selectedCategory] || 0;
  const activeZoom = zoomByCategory[selectedCategory] || 1.0;
  const isBuildingActive = busyAction === `build:${selectedCategory}`;
  const isBusy = Boolean(busyAction);

  const previewTitleLabel =
    selectedCategory === "translated"
      ? isTrackC
        ? `第一类：译文版 (${track.toUpperCase()})`
        : "第一类：译文版 PDF"
      : selectedCategory === "bilingual_pdf"
        ? biPdfSupported
          ? `第二类：双语拼版 PDF · ${LAYOUT_LABELS[selectedLayout]}`
          : "第二类：双语拼版 PDF"
        : selectedCategory === "bilingual_reflow_pdf"
          ? "第三类：流式双语 PDF"
          : "附加导出：双语阅读 HTML";

  const activeExportConfig = (() => {
    if (selectedCategory === "translated") {
      return {
        label: "译文版",
        btnText: "导出译文版",
        disabled: !isCompleted || !translatedAvailable || isBusy,
        run: () => void runExport("translated", "译文版", translatedKind),
      };
    }
    if (selectedCategory === "bilingual_pdf") {
      return {
        label: "双语拼版 PDF",
        btnText: "导出双语拼版 PDF",
        disabled: !isCompleted || !biPdfSupported || (!biPdfReady && !biPdfBuildable) || isBusy,
        run: () =>
          void runExport("bilingual_pdf", "双语拼版 PDF", "bilingual_pdf", {
            buildFirst: needsBilingualRebuild,
            bilingualLayout: biPdfSupported ? selectedLayout : undefined,
          }),
      };
    }
    if (selectedCategory === "bilingual_reflow_pdf") {
      return {
        label: "流式双语 PDF",
        btnText: "导出流式双语 PDF",
        disabled: !isCompleted || (!reflowReady && !reflowBuildable) || isBusy,
        run: () =>
          void runExport("bilingual_reflow_pdf", "流式双语 PDF", "bilingual_reflow_pdf", {
            buildFirst: !reflowReady && reflowBuildable,
          }),
      };
    }
    return {
      label: "双语阅读 HTML",
      btnText: "导出 HTML",
      disabled: !isCompleted || (!htmlReady && !htmlBuildable) || isBusy,
      run: () =>
        void runExport("bilingual_html", "双语阅读 HTML", "bilingual_html", {
          buildFirst: !htmlReady && htmlBuildable,
        }),
    };
  })();

  return (
    <section className="export-page" data-page="export">
      {/* Left panel: navigation, category selector & explicit export actions */}
      <aside className="export-sidebar">
        <div className="export-sidebar-header">
          <div className="export-sidebar-title-row">
            <button
              type="button"
              className="btn btn-sm"
              data-action="back-to-proofread"
              onClick={onBack}
            >
              <ArrowLeft size={14} />
              返回校对
            </button>
            <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
              <Download size={15} color="#2f54eb" />
              <strong style={{ fontSize: 14 }}>导出成品</strong>
            </div>
          </div>

          {jobs.length > 1 ? (
            <select
              className="field-select"
              data-export-job-select="true"
              style={{ fontSize: 12, padding: "5px 8px" }}
              value={job.job_id}
              disabled={isBusy}
              onChange={(e) => onSelectJob(e.target.value)}
              title="切换当前预览与导出的任务"
            >
              {jobs.map((j) => {
                const d = getJobDisplayInfo(j);
                return (
                  <option key={j.job_id} value={j.job_id}>
                    [{(j.track || "pdf").toUpperCase()}] {d.compactLabel}
                  </option>
                );
              })}
            </select>
          ) : (() => {
            const d = getJobDisplayInfo(job);
            return (
              <div
                className="export-job-meta"
                title={`${track.toUpperCase()} · ${d.fullTooltip}`}
              >
                <span className="chip">{track.toUpperCase()}</span>
                <span className="export-job-title">{d.compactLabel}</span>
              </div>
            );
          })()}
        </div>

        <div className="export-sidebar-body">
          {!isCompleted && (
            <div className="banner-review">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <AlertTriangle size={15} color="#c97a00" style={{ flexShrink: 0 }} />
                <span style={{ fontSize: 12 }}>
                  当前任务状态为 <strong>{job.status}</strong>，请待翻译完成后再预览与导出成品。
                </span>
              </div>
            </div>
          )}

          <div className="export-helper-note">
            点击左侧卡片即可在右侧实时预览；<strong>绝不会自动导出</strong>，仅点击导出按钮时原子写入本地{" "}
            <code>data/exports/</code>。
          </div>

          <div className="export-category-list">
            {/* 第一类：译文版 */}
            <div
              className={`export-category-card selectable ${
                selectedCategory === "translated" ? "selected" : ""
              }`}
              data-export-category="translated"
              data-selected={selectedCategory === "translated" ? "true" : "false"}
              onClick={() => setSelectedCategory("translated")}
            >
              <div className="export-category-head">
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span className="export-category-badge">第一类</span>
                  <FileText size={14} color="#2f54eb" />
                  <strong>译文版</strong>
                  <span className={`chip ${translatedAvailable ? "chip-completed" : ""}`}>
                    {translatedAvailable ? "已就绪" : "暂未生成"}
                  </span>
                  {selectedCategory === "translated" && (
                    <span className="chip chip-running">
                      <Eye size={10} /> 预览中
                    </span>
                  )}
                </div>
              </div>
              <div className="export-category-desc">
                {isTrackC
                  ? `纯译文原格式文档（保持 ${track.toUpperCase()} 原有结构与样式）。`
                  : "纯译文 PDF（完整保留原论文版式、数学公式、图表与跨页超链接目录）。"}
              </div>
              <div className="export-card-actions" onClick={(e) => e.stopPropagation()}>
                {translatedAvailable && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isBusy}
                    onClick={() => void handleReveal(translatedKind)}
                    title="打开产物所在目录"
                  >
                    <FolderOpen size={13} />
                    打开目录
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  data-export-action="translated"
                  disabled={!isCompleted || !translatedAvailable || isBusy}
                  onClick={() => void runExport("translated", "译文版", translatedKind)}
                >
                  <Download size={13} />
                  {busyAction === "export:translated" ? "导出中..." : "导出译文版"}
                </button>
              </div>
            </div>

            {/* 第二类：双语拼版 PDF */}
            <div
              className={`export-category-card selectable ${
                selectedCategory === "bilingual_pdf" ? "selected" : ""
              }`}
              data-export-category="bilingual_pdf"
              data-selected={selectedCategory === "bilingual_pdf" ? "true" : "false"}
              onClick={() => setSelectedCategory("bilingual_pdf")}
            >
              <div className="export-category-head">
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span className="export-category-badge">第二类</span>
                  <Columns2 size={14} color="#2f54eb" />
                  <strong>双语拼版 PDF</strong>
                  {biPdfSupported ? (
                    <span className={`chip ${biPdfReady && !layoutNeedsBuild ? "chip-completed" : ""}`}>
                      {biPdfReady && !layoutNeedsBuild
                        ? "已就绪"
                        : biPdfBuildable
                          ? "按需生成"
                          : "暂未生成"}
                    </span>
                  ) : (
                    <span className="chip">仅支持 PDF / LaTeX</span>
                  )}
                  {selectedCategory === "bilingual_pdf" && (
                    <span className="chip chip-running">
                      <Eye size={10} /> 预览中
                    </span>
                  )}
                </div>
              </div>
              <div className="export-category-desc">
                {isPdfTrack
                  ? "将原文与译文页面按所选版式拼版为同一份 PDF，切换版式即时刷新右侧预览。"
                  : isLatexTrack
                    ? "自动基于内容锚点智能配对原版与译文 PDF（消除中英篇幅差导致的跨页错位），支持左右并排 / 前后交替 / 上下对照，或切换为 LaTeX 源码段下双语。"
                    : `当前 ${track.toUpperCase()} 文档不支持 PDF 页面拼版，可预览并导出下方「第三类：流式双语 PDF」。`}
              </div>

              {biPdfSupported && (
                <div className="export-layout-row" onClick={(e) => e.stopPropagation()}>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 7, width: "100%" }}>
                    <span
                      style={{
                        fontSize: 12,
                        color: "var(--text-secondary)",
                        fontWeight: 600,
                        whiteSpace: "nowrap",
                      }}
                    >
                      拼版方式：
                    </span>
                    <select
                      className="field-select"
                      data-export-layout="bilingual_pdf"
                      style={{ flex: 1, padding: "4px 8px", fontSize: 12 }}
                      value={selectedLayout}
                      disabled={isBusy}
                      onChange={(e) => void handleLayoutChange(e.target.value as BilingualLayout)}
                    >
                      <option value="side_by_side">左右并排</option>
                      <option value="interleaved">前后交替页</option>
                      <option value="top_bottom">上下对照</option>
                      {isLatexTrack && (
                        <option value="latex_inline">LaTeX 源码段下双语</option>
                      )}
                    </select>
                  </label>
                </div>
              )}

              <div className="export-card-actions" onClick={(e) => e.stopPropagation()}>
                {biPdfSupported && biPdfReady && !layoutNeedsBuild && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isBusy}
                    onClick={() => void handleReveal("bilingual_pdf")}
                    title="打开产物所在目录"
                  >
                    <FolderOpen size={13} />
                    打开目录
                  </button>
                )}
                {isTrackC && biNativeAvailable && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!isCompleted || isBusy}
                    onClick={() =>
                      void runExport("bilingual_native", "双语原生文件", "bilingual_output")
                    }
                  >
                    <Download size={13} />
                    {busyAction === "export:bilingual_native" ? "导出中..." : "双语原生文件"}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  data-export-action="bilingual_pdf"
                  disabled={
                    !isCompleted || !biPdfSupported || (!biPdfReady && !biPdfBuildable) || isBusy
                  }
                  onClick={() =>
                    void runExport("bilingual_pdf", "双语拼版 PDF", "bilingual_pdf", {
                      buildFirst: needsBilingualRebuild,
                      bilingualLayout: biPdfSupported ? selectedLayout : undefined,
                    })
                  }
                >
                  <Download size={13} />
                  {busyAction === "export:bilingual_pdf"
                    ? "导出中..."
                    : busyAction === "build:bilingual_pdf"
                      ? "生成预览中..."
                      : "导出双语拼版 PDF"}
                </button>
              </div>
            </div>

            {/* 第三类：流式双语 PDF */}
            <div
              className={`export-category-card selectable ${
                selectedCategory === "bilingual_reflow_pdf" ? "selected" : ""
              }`}
              data-export-category="bilingual_reflow_pdf"
              data-selected={selectedCategory === "bilingual_reflow_pdf" ? "true" : "false"}
              onClick={() => setSelectedCategory("bilingual_reflow_pdf")}
            >
              <div className="export-category-head">
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span className="export-category-badge">第三类</span>
                  <BookOpen size={14} color="#2f54eb" />
                  <strong>流式双语 PDF</strong>
                  <span className={`chip ${reflowReady ? "chip-completed" : ""}`}>
                    {reflowReady ? "已就绪" : reflowBuildable ? "按需生成" : "暂未生成"}
                  </span>
                  {selectedCategory === "bilingual_reflow_pdf" && (
                    <span className="chip chip-running">
                      <Eye size={10} /> 预览中
                    </span>
                  )}
                </div>
              </div>
              <div className="export-category-desc">
                单栏自动分页、零溢出、带目录书签的流式双语精读 PDF，适用于 PDF / LaTeX / DOCX / Markdown 等全部格式。
              </div>
              <div className="export-card-actions" onClick={(e) => e.stopPropagation()}>
                {reflowReady && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isBusy}
                    onClick={() => void handleReveal("bilingual_reflow_pdf")}
                    title="打开产物所在目录"
                  >
                    <FolderOpen size={13} />
                    打开目录
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  data-export-action="bilingual_reflow_pdf"
                  disabled={!isCompleted || (!reflowReady && !reflowBuildable) || isBusy}
                  onClick={() =>
                    void runExport("bilingual_reflow_pdf", "流式双语 PDF", "bilingual_reflow_pdf", {
                      buildFirst: !reflowReady && reflowBuildable,
                    })
                  }
                >
                  <Download size={13} />
                  {busyAction === "export:bilingual_reflow_pdf"
                    ? "导出中..."
                    : busyAction === "build:bilingual_reflow_pdf"
                      ? "生成预览中..."
                      : "导出流式双语 PDF"}
                </button>
              </div>
            </div>

            {/* 附加导出：双语阅读 HTML */}
            <div
              className={`export-aux-card selectable ${
                selectedCategory === "bilingual_html" ? "selected" : ""
              }`}
              data-export-category="bilingual_html"
              data-selected={selectedCategory === "bilingual_html" ? "true" : "false"}
              onClick={() => setSelectedCategory("bilingual_html")}
            >
              <div className="export-category-head">
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span className="export-aux-badge">附加导出</span>
                  <FileCode2 size={14} color="#526075" />
                  <strong style={{ fontSize: 12.5 }}>双语阅读 HTML</strong>
                  <span className={`chip ${htmlReady ? "chip-completed" : ""}`}>
                    {htmlReady ? "已就绪" : htmlBuildable ? "按需生成" : "暂未生成"}
                  </span>
                  {selectedCategory === "bilingual_html" && (
                    <span className="chip chip-running">
                      <Eye size={10} /> 预览中
                    </span>
                  )}
                </div>
              </div>
              <div className="export-category-desc">
                独立 HTML5 离线阅读版，支持一键切换双语 / 堆叠 / 纯译文 / 纯原文视图。
              </div>
              <div className="export-card-actions" onClick={(e) => e.stopPropagation()}>
                {htmlReady && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isBusy}
                    onClick={() => void handleReveal("bilingual_html")}
                    title="打开 HTML 所在目录"
                  >
                    <FolderOpen size={13} />
                    打开目录
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-sm"
                  data-export-action="bilingual_html"
                  disabled={!isCompleted || (!htmlReady && !htmlBuildable) || isBusy}
                  onClick={() =>
                    void runExport("bilingual_html", "双语阅读 HTML", "bilingual_html", {
                      buildFirst: !htmlReady && htmlBuildable,
                    })
                  }
                >
                  <Download size={13} />
                  {busyAction === "export:bilingual_html" ? "导出中..." : "导出 HTML"}
                </button>
              </div>
            </div>
          </div>
        </div>

        {(busyMessage || errorMessage || lastResult) && (
          <div className="export-sidebar-footer">
            {busyMessage && (
              <div className="export-status-banner">
                <span>{busyMessage}</span>
              </div>
            )}

            {errorMessage && (
              <div className="qa-issue-item error">
                <strong>操作失败：</strong> {errorMessage}
              </div>
            )}

            {lastResult && (
              <div className="export-result-banner" data-export-result={lastResult.artifact_kind}>
                <div style={{ display: "flex", alignItems: "flex-start", gap: 7, minWidth: 0 }}>
                  <CheckCircle2
                    size={15}
                    color="#0f9d68"
                    style={{ marginTop: 1, flexShrink: 0 }}
                  />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600, color: "#0b6e49", fontSize: 12 }}>
                      已导出{lastResult.label}：{lastResult.filename} (
                      {formatBytes(lastResult.size_bytes)})
                    </div>
                    <div
                      style={{
                        fontSize: 11,
                        color: "var(--text-secondary)",
                        wordBreak: "break-all",
                        marginTop: 2,
                      }}
                    >
                      {lastResult.path}
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ flexShrink: 0 }}
                  onClick={() => void handleReveal({ path: lastResult.path })}
                >
                  <FolderOpen size={12} />
                  打开目录
                </button>
              </div>
            )}
          </div>
        )}
      </aside>

      {/* Right main area: full-height live preview canvas */}
      <main className="export-preview-main" data-export-preview={selectedCategory}>
        <div className="viewer-toolbar export-preview-toolbar">
          <div className="viewer-toolbar-group" style={{ minWidth: 0, overflow: "hidden" }}>
            <span className="export-preview-title" title={previewTitleLabel}>
              {previewTitleLabel}
            </span>

            {isPdfPreviewCategory && activePdfUrl && !isBuildingActive && (
              <>
                <span className="toolbar-divider" />
                <button
                  type="button"
                  className="btn btn-sm"
                  data-preview-nav="prev"
                  disabled={activePage <= 1}
                  onClick={() =>
                    setPageByCategory((prev) => ({
                      ...prev,
                      [selectedCategory]: Math.max(1, prev[selectedCategory] - 1),
                    }))
                  }
                  title="上一页"
                >
                  <ChevronLeft size={14} />
                </button>
                <span
                  data-preview-page-indicator="true"
                  style={{ fontWeight: 600, minWidth: 74, textAlign: "center", fontSize: 12 }}
                >
                  {activeNumPages > 0 ? `第 ${activePage} / ${activeNumPages} 页` : "— / —"}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  data-preview-nav="next"
                  disabled={activeNumPages === 0 || activePage >= activeNumPages}
                  onClick={() =>
                    setPageByCategory((prev) => ({
                      ...prev,
                      [selectedCategory]: Math.min(activeNumPages, prev[selectedCategory] + 1),
                    }))
                  }
                  title="下一页"
                >
                  <ChevronRight size={14} />
                </button>

                <span className="toolbar-divider" />
                <button
                  type="button"
                  className="btn btn-sm"
                  data-preview-zoom="out"
                  onClick={() => updateActiveZoom((z) => z - 0.15, { manual: true })}
                  title="缩小"
                >
                  <ZoomOut size={13} />
                </button>
                <span
                  data-preview-zoom-value="true"
                  style={{ minWidth: 42, textAlign: "center", fontSize: 12 }}
                >
                  {Math.round(activeZoom * 100)}%
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  data-preview-zoom="in"
                  onClick={() => updateActiveZoom((z) => z + 0.15, { manual: true })}
                  title="放大"
                >
                  <ZoomIn size={13} />
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  data-preview-zoom="fit"
                  onClick={handleFitWidth}
                  title="自动缩放以适配当前预览区宽度"
                >
                  <Maximize2 size={12} />
                  适应宽度
                </button>
              </>
            )}

            {selectedCategory === "bilingual_html" && htmlReady && !isBuildingActive && (
              <>
                <span className="toolbar-divider" />
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setHtmlReloadNonce((n) => n + 1)}
                  title="重新加载 HTML 预览"
                >
                  <RefreshCw size={12} />
                  刷新预览
                </button>
              </>
            )}
          </div>

          <div className="viewer-toolbar-group">
            {isCompleted && activeBuildKind && (
              <button
                type="button"
                className="btn btn-sm"
                data-preview-rebuild={selectedCategory}
                disabled={isBusy}
                onClick={() => void handleBuildPreview(activeBuildKind)}
                title={activeNeedsBuild ? "按需生成此成品预览（不会导出）" : "重新生成当前预览"}
              >
                <RefreshCw size={12} />
                {activeNeedsBuild ? "生成预览" : "重新生成"}
              </button>
            )}
            <button
              type="button"
              className="btn btn-primary btn-sm"
              data-export-toolbar-action={selectedCategory}
              disabled={activeExportConfig.disabled}
              onClick={activeExportConfig.run}
            >
              <Download size={13} />
              {activeExportConfig.btnText}
            </button>
          </div>
        </div>

        <div className="export-preview-body" ref={previewBodyRef}>
          {!isCompleted ? (
            <div className="empty-state">
              <AlertTriangle size={24} color="#c97a00" />
              <div style={{ fontWeight: 600, color: "var(--text)" }}>
                文档尚未翻译完成（当前状态：{job.status}）
              </div>
              <div>请返回校对工作台等待翻译完成后，再在此预览并导出成品。</div>
            </div>
          ) : isBuildingActive ? (
            <div className="empty-state">
              <Sparkles size={24} color="#2f54eb" />
              <div style={{ fontWeight: 600, color: "var(--text)" }}>{busyMessage}</div>
              <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                仅生成本地预览，不会自动写入 <code>data/exports/</code> 目录。
              </div>
            </div>
          ) : selectedCategory === "translated" && isTrackC ? (
            <div className="export-trackc-preview" data-trackc-preview="true">
              <div className="export-trackc-banner">
                <div>
                  <div style={{ fontWeight: 700, fontSize: 14, color: "var(--text)" }}>
                    {track.toUpperCase()} 原格式译文预览 · {getJobDisplayInfo(job).compactLabel}
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 3 }}>
                    共 {trackCPreviewBlocks.length} 个语义段落（{job.source_lang} → {job.target_lang}
                    ）。如需分页版式或交互式双语网页预览，可一键切换查看：
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setSelectedCategory("bilingual_reflow_pdf")}
                  >
                    <BookOpen size={13} />
                    预览流式双语 PDF
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setSelectedCategory("bilingual_html")}
                  >
                    <FileCode2 size={13} />
                    预览双语阅读 HTML
                  </button>
                </div>
              </div>

              <div className="export-trackc-doc">
                {blocksLoading ? (
                  <div className="empty-state">正在加载译文段落预览...</div>
                ) : trackCPreviewBlocks.length === 0 ? (
                  <div className="empty-state">暂无可预览的译文段落</div>
                ) : (
                  trackCPreviewBlocks.map((blk) => {
                    const text = blk.translated_text || blk.source_text;
                    const isHeading =
                      blk.block_type === "title" || blk.block_type === "heading";
                    return (
                      <article key={blk.block_id} className="export-trackc-block">
                        <div className="export-trackc-block-meta">
                          <span>{blk.block_id}</span>
                          <span>{blk.block_type}</span>
                        </div>
                        <div
                          className={
                            isHeading ? "export-trackc-heading" : "export-trackc-paragraph"
                          }
                        >
                          {text}
                        </div>
                      </article>
                    );
                  })
                )}
              </div>
            </div>
          ) : selectedCategory === "bilingual_pdf" && !biPdfSupported ? (
            <div className="empty-state">
              <Columns2 size={28} color="#7c899e" />
              <div style={{ fontWeight: 700, fontSize: 15, color: "var(--text)" }}>
                {track.toUpperCase()} 格式不支持原版 PDF 页面拼版
              </div>
              <div style={{ maxWidth: 460, lineHeight: 1.6 }}>
                「第二类：双语拼版 PDF」仅用于 PDF 与 LaTeX 论文的页面级拼版对照。建议预览并导出
                <strong>「第三类：流式双语 PDF」</strong>或
                <strong>「双语阅读 HTML」</strong>。
              </div>
              <div style={{ display: "flex", gap: 8, marginTop: 6, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => setSelectedCategory("bilingual_reflow_pdf")}
                >
                  <BookOpen size={13} />
                  预览流式双语 PDF
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setSelectedCategory("bilingual_html")}
                >
                  <FileCode2 size={13} />
                  预览双语阅读 HTML
                </button>
              </div>
            </div>
          ) : isPdfPreviewCategory ? (
            activeNeedsBuild && activeBuildKind ? (
              <div className="empty-state">
                <Sparkles size={26} color="#2f54eb" />
                <div style={{ fontWeight: 700, fontSize: 15, color: "var(--text)" }}>
                  尚未生成「{previewTitleLabel}」预览
                </div>
                <div style={{ maxWidth: 440, lineHeight: 1.6 }}>
                  点击下方按钮按需生成本地预览 PDF（不会自动导出到{" "}
                  <code>data/exports/</code>）。
                </div>
                <button
                  type="button"
                  className="btn btn-primary"
                  data-preview-build={selectedCategory}
                  disabled={isBusy}
                  onClick={() => void handleBuildPreview(activeBuildKind)}
                >
                  <Sparkles size={14} />
                  生成预览
                </button>
              </div>
            ) : (
              <PdfCanvasPane
                key={`${job.job_id}:${selectedCategory}`}
                title={activePdfTitle}
                pdfUrl={activePdfUrl}
                pageNumber={activePage}
                zoom={activeZoom}
                scrollRef={previewScrollRef}
                onNumPages={(n) => handleNumPages(selectedCategory, n)}
                onBasePageDims={(dims, loadedUrl) =>
                  handleBasePageDims(selectedCategory, dims, loadedUrl)
                }
                emptyContent={
                  <div className="empty-state">
                    <div>当前分类暂未生成 PDF 产物</div>
                  </div>
                }
              />
            )
          ) : selectedCategory === "bilingual_html" ? (
            activeNeedsBuild ? (
              <div className="empty-state">
                <FileCode2 size={26} color="#2f54eb" />
                <div style={{ fontWeight: 700, fontSize: 15, color: "var(--text)" }}>
                  尚未生成「双语阅读 HTML」预览
                </div>
                <div style={{ maxWidth: 440, lineHeight: 1.6 }}>
                  点击下方按钮按需生成交互式 HTML5 双语阅读版进行预览（不会自动导出）。
                </div>
                <button
                  type="button"
                  className="btn btn-primary"
                  data-preview-build="bilingual_html"
                  disabled={isBusy}
                  onClick={() => void handleBuildPreview("bilingual_html")}
                >
                  <Sparkles size={14} />
                  生成预览
                </button>
              </div>
            ) : htmlLoading ? (
              <div className="empty-state">正在加载双语阅读 HTML 预览...</div>
            ) : htmlError ? (
              <div className="empty-state">
                <AlertTriangle size={22} color="#d93848" />
                <div>{htmlError}</div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setHtmlReloadNonce((n) => n + 1)}
                >
                  <RefreshCw size={12} />
                  重试加载
                </button>
              </div>
            ) : htmlPreview ? (
              <iframe
                className="export-html-iframe"
                data-preview-iframe="bilingual_html"
                sandbox=""
                srcDoc={htmlPreview.content}
                title="双语阅读 HTML 预览"
              />
            ) : (
              <div className="empty-state">暂无双语 HTML 产物</div>
            )
          ) : null}
        </div>
      </main>
    </section>
  );
};
