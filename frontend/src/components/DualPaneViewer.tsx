import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  Link,
  Lock,
  Maximize2,
  RefreshCw,
  ZoomIn,
  ZoomOut,
  AlertTriangle,
} from "lucide-react";
import { authHeaders } from "../api";
import type { BBox, BilingualLayout, BlockInspectItem, JobItem, PageMeta } from "../types";

// Zero-CDN local worker bundled directly by Vite into dist/
pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

export type ViewerMode =
  | "dual_pdf"
  | "bilingual_stream"
  | "bilingual_pdf"
  | "bilingual_reflow_pdf";

interface DualPaneViewerProps {
  job: JobItem | null;
  blocks: BlockInspectItem[];
  pages: PageMeta[];
  viewerMode: ViewerMode;
  selectedBlockId: string | null;
  buildingArtifactKind: string | null;
  onSelectBlock: (block: BlockInspectItem) => void;
  onChangeViewerMode: (mode: ViewerMode) => void;
  onBuildArtifact: (
    kind: "bilingual_pdf" | "bilingual_reflow_pdf",
    bilingualLayout?: BilingualLayout
  ) => Promise<void>;
  onExportArtifact: (explicitKind?: string) => Promise<void>;
  onOpenGlossaryReview: () => void;
  onResumeJob: (jobId: string) => Promise<void>;
}

interface OverlayBox {
  block: BlockInspectItem;
  bbox: BBox;
  key: string;
}

interface PdfCanvasPaneProps {
  title: string;
  pdfUrl: string | null;
  pageNumber: number; // 1-indexed
  zoom: number;
  pageMeta: PageMeta | null;
  overlays: OverlayBox[];
  selectedBlockId: string | null;
  hoveredBlockId: string | null;
  showOverlays: boolean;
  scrollRef: React.RefObject<HTMLDivElement>;
  busyLabel?: string;
  emptyContent?: React.ReactNode;
  errorAction?: React.ReactNode;
  onScroll: () => void;
  onNumPages: (n: number) => void;
  onBasePageDims?: (dims: { w: number; h: number }) => void;
  onHoverBlock: (id: string | null) => void;
  onSelectBlock: (block: BlockInspectItem) => void;
}

const PdfCanvasPane: React.FC<PdfCanvasPaneProps> = ({
  title,
  pdfUrl,
  pageNumber,
  zoom,
  pageMeta,
  overlays,
  selectedBlockId,
  hoveredBlockId,
  showOverlays,
  scrollRef,
  busyLabel,
  emptyContent,
  errorAction,
  onScroll,
  onNumPages,
  onBasePageDims,
  onHoverBlock,
  onSelectBlock,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const destroyedDocsRef = useRef<WeakSet<pdfjsLib.PDFDocumentProxy>>(new WeakSet());
  const [pdfDoc, setPdfDoc] = useState<pdfjsLib.PDFDocumentProxy | null>(null);
  const [viewportSize, setViewportSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [pdfPageDims, setPdfPageDims] = useState<{ w: number; h: number }>({ w: 612, h: 792 });
  const [loadErr, setLoadErr] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [reloadNonce, setReloadNonce] = useState<number>(0);
  const onNumPagesRef = useRef(onNumPages);
  onNumPagesRef.current = onNumPages;
  const onBasePageDimsRef = useRef(onBasePageDims);
  onBasePageDimsRef.current = onBasePageDims;

  useEffect(() => {
    let cancelled = false;
    let loadingTask: pdfjsLib.PDFDocumentLoadingTask | null = null;
    let activeDoc: pdfjsLib.PDFDocumentProxy | null = null;

    // Clear any previously loaded (soon-destroyed) PDFDocumentProxy immediately so
    // the render effect never invokes getPage() on a destroyed worker/transport.
    setPdfDoc(null);
    setViewportSize({ w: 0, h: 0 });

    if (!pdfUrl) {
      setLoadErr("");
      setLoading(false);
      onNumPagesRef.current(0);
      return;
    }

    setLoading(true);
    setLoadErr("");
    loadingTask = pdfjsLib.getDocument({
      url: pdfUrl,
      httpHeaders: authHeaders(),
      withCredentials: true,
    });
    loadingTask.promise
      .then((doc) => {
        if (cancelled) {
          void doc.destroy();
          return;
        }
        activeDoc = doc;
        setPdfDoc(doc);
        onNumPagesRef.current(doc.numPages);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setLoadErr(err instanceof Error ? err.message : "PDF 加载失败");
          setPdfDoc(null);
          onNumPagesRef.current(0);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      if (loadingTask) void loadingTask.destroy();
      if (activeDoc) {
        destroyedDocsRef.current.add(activeDoc);
        void activeDoc.destroy();
      }
    };
  }, [pdfUrl, reloadNonce]);

  useEffect(() => {
    let cancelled = false;
    let renderTask: pdfjsLib.RenderTask | null = null;
    if (!pdfDoc || destroyedDocsRef.current.has(pdfDoc) || !canvasRef.current) return;

    setLoadErr("");
    const clampedPage = Math.max(1, Math.min(pageNumber, pdfDoc.numPages));
    pdfDoc
      .getPage(clampedPage)
      .then((page) => {
        if (cancelled || !canvasRef.current) return;
        const baseViewport = page.getViewport({ scale: 1.0 });
        const dims = { w: baseViewport.width, h: baseViewport.height };
        setPdfPageDims(dims);
        onBasePageDimsRef.current?.(dims);

        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const viewport = page.getViewport({ scale: zoom });
        const canvas = canvasRef.current;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;
        setViewportSize({ w: viewport.width, h: viewport.height });

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        renderTask = page.render({ canvasContext: ctx, viewport });
        return renderTask.promise;
      })
      .catch((err: unknown) => {
        if (!cancelled && err && (err as { name?: string }).name !== "RenderingCancelledException") {
          setLoadErr(err instanceof Error ? err.message : "页面渲染错误");
        }
      });

    return () => {
      cancelled = true;
      if (renderTask) renderTask.cancel();
    };
  }, [pdfDoc, pageNumber, zoom]);

  const refWidth = pageMeta?.width || pdfPageDims.w || 612;
  const refHeight = pageMeta?.height || pdfPageDims.h || 792;
  const sx = viewportSize.w > 0 ? viewportSize.w / refWidth : zoom;
  const sy = viewportSize.h > 0 ? viewportSize.h / refHeight : zoom;

  return (
    <div className="pdf-pane">
      <div className="pdf-pane-header">
        <span>{title}</span>
        <span>
          {busyLabel
            ? busyLabel
            : loading
              ? "加载中..."
              : pdfDoc
                ? `共 ${pdfDoc.numPages} 页`
                : "暂无 PDF"}
        </span>
      </div>
      <div className="pdf-scroll-area" ref={scrollRef} onScroll={onScroll}>
        {loadErr && (
          <div className="empty-state">
            <AlertTriangle size={20} color="#d93848" />
            <div>{loadErr}</div>
            <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
              <button className="btn btn-sm" onClick={() => setReloadNonce((n) => n + 1)}>
                <RefreshCw size={12} />
                重试加载
              </button>
              {errorAction}
            </div>
          </div>
        )}
        {!loadErr && !pdfUrl && (
          emptyContent ?? <div className="empty-state">当前视图暂无对应 PDF 产物</div>
        )}
        {!loadErr && pdfUrl && viewportSize.w === 0 && (
          <div className="empty-state">{busyLabel || "正在渲染 PDF..."}</div>
        )}
        {pdfUrl && (
          <div
            className="pdf-canvas-stage"
            style={{
              width: viewportSize.w || undefined,
              height: viewportSize.h || undefined,
              display: !loadErr && viewportSize.w > 0 ? "block" : "none",
            }}
          >
            <canvas ref={canvasRef} />
            {showOverlays && viewportSize.w > 0 && (
              <div className="pdf-overlay-layer">
                {overlays.map(({ block, bbox, key }) => {
                  const isSel = block.block_id === selectedBlockId;
                  const isHov = block.block_id === hoveredBlockId;
                  const hasWarn = Boolean(
                    block.qa_report && block.qa_report.passed && block.qa_report.issues.length > 0
                  );
                  const cls = [
                    "block-box",
                    isSel ? "selected" : "",
                    isHov ? "hovered" : "",
                    block.user_locked ? "locked" : "",
                    block.failed ? "failed" : hasWarn ? "warning" : "",
                  ]
                    .filter(Boolean)
                    .join(" ");

                  return (
                    <div
                      key={key}
                      className={cls}
                      style={{
                        left: `${Math.max(0, bbox.x0 * sx)}px`,
                        top: `${Math.max(0, bbox.y0 * sy)}px`,
                        width: `${Math.max(6, (bbox.x1 - bbox.x0) * sx)}px`,
                        height: `${Math.max(6, (bbox.y1 - bbox.y0) * sy)}px`,
                      }}
                      title={`${block.block_id} (${block.block_type})${block.user_locked ? " [已锁定]" : ""}`}
                      onMouseEnter={() => onHoverBlock(block.block_id)}
                      onMouseLeave={() => onHoverBlock(null)}
                      onClick={() => onSelectBlock(block)}
                    />
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

const EMPTY_MODE_INFO: Record<ViewerMode, { title: string; desc: string }> = {
  dual_pdf: {
    title: "双栏同步 PDF 预览",
    desc: "请从左侧拖入 PDF / LaTeX / Office 论文，或输入 arXiv ID 开始翻译；完成后将同步展示原文与译文 PDF，支持段落高亮联动与局部回写。",
  },
  bilingual_stream: {
    title: "流式双语校对视图",
    desc: "请从左侧导入任意文档（PDF / LaTeX / DOCX / PPTX / EPUB / Markdown / SRT）开始翻译；完成后可逐段对照、搜索异常段并点击精修。",
  },
  bilingual_pdf: {
    title: "双语拼版 PDF 预览",
    desc: "请先从左侧导入 PDF 或 arXiv / LaTeX 论文并完成翻译，系统将自动生成左右并排 / 前后交替 / 上下对照的双语拼版 PDF。",
  },
  bilingual_reflow_pdf: {
    title: "流式双语 PDF 预览",
    desc: "请先从左侧导入任意文档（PDF / LaTeX / DOCX / Markdown 等）并完成翻译，系统将自动生成单栏自动分页、零溢出、带目录书签的流式双语精读 PDF。",
  },
};

const DEFAULT_ZOOM_BY_MODE: Record<ViewerMode, number> = {
  dual_pdf: 1.15,
  bilingual_stream: 1.15,
  bilingual_pdf: 1.0,
  bilingual_reflow_pdf: 1.05,
};

export const DualPaneViewer: React.FC<DualPaneViewerProps> = ({
  job,
  blocks,
  pages,
  viewerMode,
  selectedBlockId,
  buildingArtifactKind,
  onSelectBlock,
  onChangeViewerMode,
  onBuildArtifact,
  onExportArtifact,
  onOpenGlossaryReview,
  onResumeJob,
}) => {
  const [currentPage, setCurrentPage] = useState(1);
  const [leftNumPages, setLeftNumPages] = useState(0);
  const [rightNumPages, setRightNumPages] = useState(0);
  const [biNumPages, setBiNumPages] = useState(0);
  const [reflowNumPages, setReflowNumPages] = useState(0);
  const [zoomByMode, setZoomByMode] = useState<Record<ViewerMode, number>>(() => ({
    ...DEFAULT_ZOOM_BY_MODE,
  }));
  const [baseWidthByMode, setBaseWidthByMode] = useState<Record<ViewerMode, number>>({
    dual_pdf: 612,
    bilingual_stream: 612,
    bilingual_pdf: 612,
    bilingual_reflow_pdf: 595,
  });
  const [syncScroll, setSyncScroll] = useState(true);
  const [showOverlays, setShowOverlays] = useState(true);
  const [hoveredBlockId, setHoveredBlockId] = useState<string | null>(null);
  const [searchText, setSearchText] = useState("");
  const [failedOnly, setFailedOnly] = useState(false);

  const leftScrollRef = useRef<HTMLDivElement>(null);
  const rightScrollRef = useRef<HTMLDivElement>(null);
  const singleScrollRef = useRef<HTMLDivElement>(null);
  const syncingRef = useRef<"left" | "right" | null>(null);
  const autoFittedKeysRef = useRef<Set<string>>(new Set());

  const handleLeftNumPages = useCallback((n: number) => setLeftNumPages(n), []);
  const handleRightNumPages = useCallback((n: number) => setRightNumPages(n), []);
  const handleBiNumPages = useCallback((n: number) => setBiNumPages(n), []);
  const handleReflowNumPages = useCallback((n: number) => setReflowNumPages(n), []);

  const jobId = job?.job_id ?? "";
  const jobBiLayout = job?.bilingual_layout ?? "";

  const makeFitKey = useCallback(
    (mode: ViewerMode) =>
      `${jobId}:${mode}:${mode === "bilingual_pdf" ? jobBiLayout : ""}`,
    [jobId, jobBiLayout]
  );

  const updateModeZoom = useCallback(
    (mode: ViewerMode, updater: number | ((prev: number) => number)) => {
      autoFittedKeysRef.current.add(makeFitKey(mode));
      setZoomByMode((prev) => {
        const cur = prev[mode] ?? DEFAULT_ZOOM_BY_MODE[mode];
        const next = typeof updater === "function" ? updater(cur) : updater;
        const clamped = Math.max(0.4, Math.min(2.2, +next.toFixed(2)));
        return prev[mode] === clamped ? prev : { ...prev, [mode]: clamped };
      });
    },
    [makeFitKey]
  );

  const handleDualBaseDims = useCallback((dims: { w: number; h: number }) => {
    if (dims.w > 0) {
      setBaseWidthByMode((prev) =>
        Math.abs(prev.dual_pdf - dims.w) < 0.5 ? prev : { ...prev, dual_pdf: dims.w }
      );
    }
  }, []);

  const handleSingleBaseDims = useCallback(
    (mode: "bilingual_pdf" | "bilingual_reflow_pdf", dims: { w: number; h: number }) => {
      if (dims.w <= 0) return;
      setBaseWidthByMode((prev) =>
        Math.abs(prev[mode] - dims.w) < 0.5 ? prev : { ...prev, [mode]: dims.w }
      );
      const fitKey = makeFitKey(mode);
      if (autoFittedKeysRef.current.has(fitKey)) return;
      const container = singleScrollRef.current;
      if (!container || container.clientWidth <= 0) return;
      autoFittedKeysRef.current.add(fitKey);
      const availW = Math.max(200, container.clientWidth - 40);
      const maxAuto = mode === "bilingual_pdf" ? 1.1 : DEFAULT_ZOOM_BY_MODE.bilingual_reflow_pdf;
      const ideal = Math.max(0.4, Math.min(maxAuto, +(availW / dims.w).toFixed(2)));
      setZoomByMode((prev) => (prev[mode] === ideal ? prev : { ...prev, [mode]: ideal }));
    },
    [makeFitKey]
  );

  const handleBiBaseDims = useCallback(
    (dims: { w: number; h: number }) => handleSingleBaseDims("bilingual_pdf", dims),
    [handleSingleBaseDims]
  );

  const handleReflowBaseDims = useCallback(
    (dims: { w: number; h: number }) => handleSingleBaseDims("bilingual_reflow_pdf", dims),
    [handleSingleBaseDims]
  );

  const handleFitWidth = useCallback(
    (mode: ViewerMode) => {
      const container =
        mode === "bilingual_pdf" || mode === "bilingual_reflow_pdf"
          ? singleScrollRef.current
          : rightScrollRef.current || leftScrollRef.current;
      const baseW = baseWidthByMode[mode] || 612;
      if (!container || baseW <= 0) return;
      const availW = Math.max(200, container.clientWidth - 40);
      const nextZoom = Math.max(0.4, Math.min(2.2, +(availW / baseW).toFixed(2)));
      updateModeZoom(mode, nextZoom);
    },
    [baseWidthByMode, updateModeZoom]
  );

  const numPages = useMemo(() => {
    if (viewerMode === "bilingual_pdf") {
      return Math.max(1, biNumPages);
    }
    if (viewerMode === "bilingual_reflow_pdf") {
      return Math.max(1, reflowNumPages);
    }
    return Math.max(1, leftNumPages, rightNumPages, pages.length);
  }, [viewerMode, biNumPages, reflowNumPages, leftNumPages, rightNumPages, pages.length]);

  useEffect(() => {
    setCurrentPage(1);
    setLeftNumPages(0);
    setRightNumPages(0);
    setBiNumPages(0);
    setReflowNumPages(0);
  }, [job?.job_id]);

  useEffect(() => {
    setCurrentPage((prev) => Math.min(prev, numPages));
  }, [numPages]);

  // Jump page when user clicks a block on another page
  useEffect(() => {
    setCurrentPage((p) => Math.min(Math.max(1, p), numPages));
  }, [numPages, viewerMode]);

  useEffect(() => {
    if (!selectedBlockId) return;
    const found = blocks.find((b) => b.block_id === selectedBlockId);
    if (found && found.page_indices.length > 0) {
      const targetPage = found.page_indices[0] + 1;
      if (targetPage !== currentPage && targetPage >= 1 && targetPage <= Math.max(numPages, targetPage)) {
        setCurrentPage(targetPage);
      }
    }
  }, [selectedBlockId]); // eslint-disable-line react-hooks/exhaustive-deps

  function handleSyncScroll(side: "left" | "right"): void {
    if (!syncScroll) return;
    if (syncingRef.current && syncingRef.current !== side) return;
    const src = side === "left" ? leftScrollRef.current : rightScrollRef.current;
    const dst = side === "left" ? rightScrollRef.current : leftScrollRef.current;
    if (!src || !dst) return;

    const maxSrc = src.scrollHeight - src.clientHeight;
    const maxDst = dst.scrollHeight - dst.clientHeight;
    if (maxSrc <= 0 || maxDst <= 0) return;

    syncingRef.current = side;
    const ratio = src.scrollTop / maxSrc;
    dst.scrollTop = ratio * maxDst;
    dst.scrollLeft = src.scrollLeft;
    requestAnimationFrame(() => {
      syncingRef.current = null;
    });
  }

  const pageIdx = currentPage - 1;
  const pageMeta = useMemo(
    () => pages.find((p) => p.page_index === pageIdx) ?? null,
    [pages, pageIdx]
  );

  const pageOverlays = useMemo<OverlayBox[]>(() => {
    const list: OverlayBox[] = [];
    for (const blk of blocks) {
      let added = false;
      for (let i = 0; i < blk.anchors.length; i++) {
        const anc = blk.anchors[i];
        if (anc.page_index === pageIdx && anc.bbox) {
          list.push({ block: blk, bbox: anc.bbox, key: `${blk.block_id}_a_${i}` });
          added = true;
        }
      }
      if (!added) {
        for (let i = 0; i < blk.synctex_locations.length; i++) {
          const loc = blk.synctex_locations[i];
          if (loc.page_index === pageIdx && loc.bbox) {
            list.push({ block: blk, bbox: loc.bbox, key: `${blk.block_id}_st_${i}` });
          }
        }
      }
    }
    return list;
  }, [blocks, pageIdx]);

  const filteredStreamBlocks = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return blocks.filter((b) => {
      if (failedOnly && !b.failed) return false;
      if (!q) return true;
      return (
        b.source_text.toLowerCase().includes(q) ||
        (b.translated_text || "").toLowerCase().includes(q) ||
        b.block_id.toLowerCase().includes(q)
      );
    });
  }, [blocks, failedOnly, searchText]);

  if (!job) {
    const emptyInfo = EMPTY_MODE_INFO[viewerMode];
    return (
      <main className="wb-main">
        <div className="empty-state">
          <div style={{ fontSize: 16, fontWeight: 700, color: "var(--text)" }}>
            PaperTranslator v2 · {emptyInfo.title}
          </div>
          <div style={{ maxWidth: 520, lineHeight: 1.6 }}>{emptyInfo.desc}</div>
        </div>
      </main>
    );
  }

  const origPdfUrl = job.artifacts?.original_pdf?.url ?? null;
  const trPdfUrl = job.artifacts?.translated_pdf?.url ?? null;
  const biPdfArtifact = job.artifacts?.bilingual_pdf;
  const reflowPdfArtifact = job.artifacts?.bilingual_reflow_pdf;
  const biPdfUrl = biPdfArtifact?.available ? biPdfArtifact.url : null;
  const reflowPdfUrl = reflowPdfArtifact?.available ? reflowPdfArtifact.url : null;
  const biPdfBuildable = Boolean(biPdfArtifact?.buildable);
  const reflowPdfBuildable = Boolean(reflowPdfArtifact?.buildable);
  const effectiveMode: ViewerMode =
    viewerMode === "dual_pdf" && !origPdfUrl && !trPdfUrl ? "bilingual_stream" : viewerMode;
  const hasActivePdf =
    effectiveMode === "dual_pdf"
      ? Boolean(origPdfUrl || trPdfUrl)
      : effectiveMode === "bilingual_pdf"
        ? Boolean(biPdfUrl)
        : effectiveMode === "bilingual_reflow_pdf"
          ? Boolean(reflowPdfUrl)
          : false;
  const activeZoom = zoomByMode[effectiveMode] ?? DEFAULT_ZOOM_BY_MODE[effectiveMode];

  function renderMissingPdfState(kind: "bilingual_pdf" | "bilingual_reflow_pdf"): React.ReactNode {
    if (!job) return null;
    const isBilingual = kind === "bilingual_pdf";
    const label = isBilingual ? "双语拼版 PDF" : "流式双语 PDF";
    const buildable = isBilingual ? biPdfBuildable : reflowPdfBuildable;
    const isBuilding = buildingArtifactKind === kind;

    if (job.status === "queued" || job.status === "running") {
      const progressText =
        job.total_blocks > 0
          ? `（当前进度：${job.completed_blocks} / ${job.total_blocks} 段）`
          : "";
      return (
        <div className="empty-state">
          <div style={{ fontWeight: 700, color: "var(--text)" }}>
            正在翻译文档，完成后将自动生成{label}
          </div>
          <div>
            任务「{job.title || job.source_name}」正在执行中{progressText}，请稍候或先切到「流式双语校对」查看已译段落。
          </div>
        </div>
      );
    }

    if (job.status === "awaiting_glossary_review") {
      return (
        <div className="empty-state">
          <div style={{ fontWeight: 700, color: "var(--text)" }}>
            等待术语表审核后生成{label}
          </div>
          <div>请先审核并批准全文术语表，翻译完成后系统将自动生成{label}。</div>
          <button className="btn btn-emerald btn-sm" onClick={onOpenGlossaryReview}>
            前往审核术语并开译
          </button>
        </div>
      );
    }

    if (job.status === "paused" || job.status === "failed" || job.status === "cancelled") {
      const statusText =
        job.status === "paused"
          ? "任务已暂停"
          : job.status === "cancelled"
            ? "任务已取消"
            : "任务执行失败";
      return (
        <div className="empty-state">
          <AlertTriangle size={20} color={job.status === "failed" ? "#d93848" : "#c97a00"} />
          <div style={{ fontWeight: 700, color: "var(--text)" }}>
            {statusText}，尚未生成{label}
          </div>
          {job.error_message && (
            <div style={{ maxWidth: 520, color: "var(--rose)" }}>{job.error_message}</div>
          )}
          <button
            className="btn btn-primary btn-sm"
            onClick={() => void onResumeJob(job.job_id)}
          >
            恢复 / 重试任务
          </button>
        </div>
      );
    }

    if (buildable) {
      return (
        <div className="empty-state">
          <div style={{ fontWeight: 700, color: "var(--text)" }}>
            当前任务尚未生成{label}（或文件需重新构建）
          </div>
          <div>点击下方按钮可立即基于已完成的翻译结果按需生成{label}。</div>
          <button
            className="btn btn-primary btn-sm"
            disabled={Boolean(buildingArtifactKind)}
            onClick={() => void onBuildArtifact(kind)}
          >
            <RefreshCw size={13} />
            {isBuilding ? `正在生成${label}...` : `立即生成${label}`}
          </button>
        </div>
      );
    }

    if (isBilingual && job.track && job.track !== "pdf" && job.track !== "latex") {
      return (
        <div className="empty-state">
          <div style={{ fontWeight: 700, color: "var(--text)" }}>
            当前 {job.track.toUpperCase()} 文档不支持原版 PDF 拼版对照
          </div>
          <div style={{ maxWidth: 520, lineHeight: 1.6 }}>
            「双语拼版 PDF」用于原版 PDF / LaTeX 页面的左右并排、前后交替或上下拼版。对于{" "}
            {job.track.toUpperCase()} 文档，请使用「流式双语 PDF」或导出双语原生文件。
          </div>
          <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
            {(reflowPdfUrl || reflowPdfBuildable) && (
              <button
                className="btn btn-primary btn-sm"
                onClick={() => onChangeViewerMode("bilingual_reflow_pdf")}
              >
                切换到流式双语 PDF
              </button>
            )}
            {job.artifacts?.bilingual_output?.available && (
              <button
                className="btn btn-sm"
                onClick={() => void onExportArtifact("bilingual_output")}
              >
                <Download size={13} />
                导出双语原生文件
              </button>
            )}
          </div>
        </div>
      );
    }

    return (
      <div className="empty-state">
        <div style={{ fontWeight: 700, color: "var(--text)" }}>当前任务暂无{label}产物</div>
        <div>请确认任务已完成翻译并保留了完整中间文档产物。</div>
      </div>
    );
  }

  return (
    <main className="wb-main">
      <div className="viewer-toolbar">
        <div className="viewer-toolbar-group">
          {effectiveMode !== "bilingual_stream" ? (
            <>
              <button
                className="btn btn-sm"
                disabled={!hasActivePdf || currentPage <= 1}
                onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
              >
                <ChevronLeft size={14} />
              </button>
              <span style={{ fontWeight: 600, minWidth: 74, textAlign: "center" }}>
                {hasActivePdf ? `第 ${currentPage} / ${numPages} 页` : "— / —"}
              </span>
              <button
                className="btn btn-sm"
                disabled={!hasActivePdf || currentPage >= numPages}
                onClick={() => setCurrentPage((p) => Math.min(numPages, p + 1))}
              >
                <ChevronRight size={14} />
              </button>

              <button
                className="btn btn-sm"
                disabled={!hasActivePdf}
                onClick={() => updateModeZoom(effectiveMode, (z) => z - 0.15)}
                title="缩小"
              >
                <ZoomOut size={13} />
              </button>
              <span style={{ minWidth: 42, textAlign: "center" }}>
                {Math.round(activeZoom * 100)}%
              </span>
              <button
                className="btn btn-sm"
                disabled={!hasActivePdf}
                onClick={() => updateModeZoom(effectiveMode, (z) => z + 0.15)}
                title="放大"
              >
                <ZoomIn size={13} />
              </button>
              <button
                className="btn btn-sm"
                disabled={!hasActivePdf}
                onClick={() => handleFitWidth(effectiveMode)}
                title="自动缩放以适配当前视口宽度"
              >
                <Maximize2 size={12} />
                适应宽度
              </button>
            </>
          ) : (
            <>
              <input
                className="field-input"
                style={{ width: 240 }}
                placeholder="筛选原文 / 译文 / 块 ID..."
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
              />
              <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <input
                  type="checkbox"
                  checked={failedOnly}
                  onChange={(e) => setFailedOnly(e.target.checked)}
                />
                仅看异常/失败段
              </label>
            </>
          )}
        </div>

        <div className="viewer-toolbar-group">
          {effectiveMode === "bilingual_pdf" &&
            job.track === "pdf" &&
            job.status === "completed" &&
            biPdfBuildable && (
              <select
                className="field-select"
                style={{ width: 136, padding: "3px 7px", fontSize: 12 }}
                value={job.bilingual_layout || "side_by_side"}
                disabled={Boolean(buildingArtifactKind)}
                onChange={(e) =>
                  void onBuildArtifact("bilingual_pdf", e.target.value as BilingualLayout)
                }
                title="切换当前任务双语拼版 PDF 版式并立即重新生成"
              >
                <option value="side_by_side">版式: 左右并排</option>
                <option value="interleaved">版式: 前后交替页</option>
                <option value="top_bottom">版式: 上下对照</option>
              </select>
            )}
          {effectiveMode === "dual_pdf" && (
            <>
              <button
                className={`btn btn-sm ${syncScroll ? "btn-primary" : ""}`}
                onClick={() => setSyncScroll((s) => !s)}
                title="左右双栏同步滚动"
              >
                <Link size={12} />
                同步滚动
              </button>
              <button
                className={`btn btn-sm ${showOverlays ? "btn-primary" : ""}`}
                onClick={() => setShowOverlays((s) => !s)}
                title="显示可点击段落高亮框"
              >
                <Eye size={12} />
                段落高亮框 ({pageOverlays.length})
              </button>
            </>
          )}
          <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
            共 {blocks.length} 段 · 版本 v{job.artifact_version ?? 1}
          </span>
        </div>
      </div>

      {effectiveMode === "dual_pdf" && (
        <div className="dual-pane-grid">
          {origPdfUrl ? (
            <PdfCanvasPane
              title="原文 PDF (Original)"
              pdfUrl={origPdfUrl}
              pageNumber={currentPage}
              zoom={activeZoom}
              pageMeta={pageMeta}
              overlays={pageOverlays}
              selectedBlockId={selectedBlockId}
              hoveredBlockId={hoveredBlockId}
              showOverlays={showOverlays}
              scrollRef={leftScrollRef}
              onScroll={() => handleSyncScroll("left")}
              onNumPages={handleLeftNumPages}
              onBasePageDims={handleDualBaseDims}
              onHoverBlock={setHoveredBlockId}
              onSelectBlock={onSelectBlock}
            />
          ) : (
            <div className="pdf-pane" style={{ background: "var(--bg)" }}>
              <div className="pdf-pane-header">
                <span>源码语义块对照 (Track A / SyncTeX)</span>
                <span>点击任意段联动定位右侧译文 PDF</span>
              </div>
              <div className="bilingual-stream" style={{ padding: 12 }}>
                {blocks.map((blk) => (
                  <div
                    key={blk.block_id}
                    className={`bilingual-row ${blk.block_id === selectedBlockId ? "selected" : ""} ${
                      blk.user_locked ? "locked" : ""
                    }`}
                    style={{ gridTemplateColumns: "1fr", gap: 6 }}
                    onMouseEnter={() => setHoveredBlockId(blk.block_id)}
                    onMouseLeave={() => setHoveredBlockId(null)}
                    onClick={() => onSelectBlock(blk)}
                  >
                    <div className="bilingual-row-head">
                      <span>
                        {blk.block_id} · {blk.block_type}
                        {blk.anchors[0]?.file_path
                          ? ` (${blk.anchors[0].file_path}:${blk.anchors[0].start_line ?? ""})`
                          : ""}
                      </span>
                      {blk.user_locked && <Lock size={12} color="#0f9d68" />}
                    </div>
                    <div className="bilingual-src">{blk.source_text}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <PdfCanvasPane
            title={`译文 PDF (${job.target_lang.toUpperCase()} · v${job.artifact_version ?? 1})`}
            pdfUrl={trPdfUrl}
            pageNumber={currentPage}
            zoom={activeZoom}
            pageMeta={pageMeta}
            overlays={pageOverlays}
            selectedBlockId={selectedBlockId}
            hoveredBlockId={hoveredBlockId}
            showOverlays={showOverlays}
            scrollRef={rightScrollRef}
            onScroll={() => handleSyncScroll("right")}
            onNumPages={handleRightNumPages}
            onBasePageDims={handleDualBaseDims}
            onHoverBlock={setHoveredBlockId}
            onSelectBlock={onSelectBlock}
          />
        </div>
      )}

      {effectiveMode === "bilingual_pdf" && (
        <div className="dual-pane-single">
          <PdfCanvasPane
            key="bilingual_pdf"
            title={
              job.track === "latex"
                ? `双语源码编译 PDF (LaTeX Inline · ${job.target_lang.toUpperCase()})`
                : `双语对照拼版 PDF (${job.bilingual_layout || "side_by_side"})`
            }
            pdfUrl={biPdfUrl}
            pageNumber={currentPage}
            zoom={activeZoom}
            pageMeta={null}
            overlays={[]}
            selectedBlockId={selectedBlockId}
            hoveredBlockId={null}
            showOverlays={false}
            scrollRef={singleScrollRef}
            busyLabel={buildingArtifactKind === "bilingual_pdf" ? "正在重新生成双语拼版 PDF..." : undefined}
            emptyContent={renderMissingPdfState("bilingual_pdf")}
            errorAction={
              biPdfBuildable ? (
                <button
                  className="btn btn-primary btn-sm"
                  disabled={Boolean(buildingArtifactKind)}
                  onClick={() => void onBuildArtifact("bilingual_pdf")}
                >
                  重新生成双语拼版 PDF
                </button>
              ) : undefined
            }
            onScroll={() => {}}
            onNumPages={handleBiNumPages}
            onBasePageDims={handleBiBaseDims}
            onHoverBlock={() => {}}
            onSelectBlock={onSelectBlock}
          />
        </div>
      )}

      {effectiveMode === "bilingual_reflow_pdf" && (
        <div className="dual-pane-single">
          <PdfCanvasPane
            key="bilingual_reflow_pdf"
            title={`流式双语精读 PDF (Auto-Paginated · ${job.target_lang.toUpperCase()})`}
            pdfUrl={reflowPdfUrl}
            pageNumber={currentPage}
            zoom={activeZoom}
            pageMeta={null}
            overlays={[]}
            selectedBlockId={selectedBlockId}
            hoveredBlockId={null}
            showOverlays={false}
            scrollRef={singleScrollRef}
            busyLabel={
              buildingArtifactKind === "bilingual_reflow_pdf" ? "正在重新生成流式双语 PDF..." : undefined
            }
            emptyContent={renderMissingPdfState("bilingual_reflow_pdf")}
            errorAction={
              reflowPdfBuildable ? (
                <button
                  className="btn btn-primary btn-sm"
                  disabled={Boolean(buildingArtifactKind)}
                  onClick={() => void onBuildArtifact("bilingual_reflow_pdf")}
                >
                  重新生成流式双语 PDF
                </button>
              ) : undefined
            }
            onScroll={() => {}}
            onNumPages={handleReflowNumPages}
            onBasePageDims={handleReflowBaseDims}
            onHoverBlock={() => {}}
            onSelectBlock={onSelectBlock}
          />
        </div>
      )}

      {effectiveMode === "bilingual_stream" && (
        <div className="bilingual-stream">
          {filteredStreamBlocks.length === 0 ? (
            <div className="empty-state">
              {job.status === "running" || job.status === "queued"
                ? "正在解析与翻译文档，完成后将实时展示双栏段落..."
                : "暂无可展示段落"}
            </div>
          ) : (
            filteredStreamBlocks.map((blk) => (
              <div
                key={blk.block_id}
                className={`bilingual-row ${blk.block_id === selectedBlockId ? "selected" : ""} ${
                  blk.user_locked ? "locked" : ""
                } ${blk.failed ? "failed" : ""}`}
                onClick={() => onSelectBlock(blk)}
              >
                <div className="bilingual-row-head">
                  <span>
                    <strong>{blk.block_id}</strong> · {blk.block_type}
                    {blk.section_path ? ` · ${blk.section_path}` : ""}
                    {blk.page_indices.length > 0 ? ` · P.${blk.page_indices[0] + 1}` : ""}
                  </span>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                    {blk.user_locked && (
                      <span className="chip chip-completed">
                        <Lock size={10} /> 已锁定
                      </span>
                    )}
                    {blk.failed && <span className="chip chip-failed">待修复</span>}
                    {blk.matched_glossary.length > 0 && (
                      <span className="chip">术语 {blk.matched_glossary.length}</span>
                    )}
                  </span>
                </div>
                <div className="bilingual-src">{blk.source_text}</div>
                <div className="bilingual-tr">
                  {blk.translated_text || <span style={{ color: "var(--text-muted)" }}>[未翻译]</span>}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </main>
  );
};
