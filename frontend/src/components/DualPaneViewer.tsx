import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import {
  ChevronLeft,
  ChevronRight,
  Eye,
  Link,
  Lock,
  ZoomIn,
  ZoomOut,
  AlertTriangle,
} from "lucide-react";
import { authHeaders } from "../api";
import type { BBox, BlockInspectItem, JobItem, PageMeta } from "../types";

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
  onSelectBlock: (block: BlockInspectItem) => void;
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
  onScroll: () => void;
  onNumPages: (n: number) => void;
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
  onScroll,
  onNumPages,
  onHoverBlock,
  onSelectBlock,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [pdfDoc, setPdfDoc] = useState<pdfjsLib.PDFDocumentProxy | null>(null);
  const [viewportSize, setViewportSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [pdfPageDims, setPdfPageDims] = useState<{ w: number; h: number }>({ w: 612, h: 792 });
  const [loadErr, setLoadErr] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const onNumPagesRef = useRef(onNumPages);
  onNumPagesRef.current = onNumPages;

  useEffect(() => {
    let cancelled = false;
    let loadingTask: pdfjsLib.PDFDocumentLoadingTask | null = null;
    let activeDoc: pdfjsLib.PDFDocumentProxy | null = null;

    if (!pdfUrl) {
      setPdfDoc(null);
      setLoadErr("");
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
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      if (loadingTask) void loadingTask.destroy();
      if (activeDoc) void activeDoc.destroy();
    };
  }, [pdfUrl]);

  useEffect(() => {
    let cancelled = false;
    let renderTask: pdfjsLib.RenderTask | null = null;
    if (!pdfDoc || !canvasRef.current) return;

    const clampedPage = Math.max(1, Math.min(pageNumber, pdfDoc.numPages));
    pdfDoc
      .getPage(clampedPage)
      .then((page) => {
        if (cancelled || !canvasRef.current) return;
        const baseViewport = page.getViewport({ scale: 1.0 });
        setPdfPageDims({ w: baseViewport.width, h: baseViewport.height });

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
        <span>{loading ? "加载中..." : pdfDoc ? `共 ${pdfDoc.numPages} 页` : "暂无 PDF"}</span>
      </div>
      <div className="pdf-scroll-area" ref={scrollRef} onScroll={onScroll}>
        {loadErr ? (
          <div className="empty-state">
            <AlertTriangle size={20} color="#d93848" />
            <div>{loadErr}</div>
          </div>
        ) : !pdfUrl ? (
          <div className="empty-state">当前视图暂无对应 PDF 产物</div>
        ) : (
          <div
            className="pdf-canvas-stage"
            style={{ width: viewportSize.w || undefined, height: viewportSize.h || undefined }}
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

export const DualPaneViewer: React.FC<DualPaneViewerProps> = ({
  job,
  blocks,
  pages,
  viewerMode,
  selectedBlockId,
  onSelectBlock,
}) => {
  const [currentPage, setCurrentPage] = useState(1);
  const [leftNumPages, setLeftNumPages] = useState(0);
  const [rightNumPages, setRightNumPages] = useState(0);
  const [biNumPages, setBiNumPages] = useState(0);
  const [reflowNumPages, setReflowNumPages] = useState(0);
  const [zoom, setZoom] = useState(1.15);
  const [syncScroll, setSyncScroll] = useState(true);
  const [showOverlays, setShowOverlays] = useState(true);
  const [hoveredBlockId, setHoveredBlockId] = useState<string | null>(null);
  const [searchText, setSearchText] = useState("");
  const [failedOnly, setFailedOnly] = useState(false);

  const leftScrollRef = useRef<HTMLDivElement>(null);
  const rightScrollRef = useRef<HTMLDivElement>(null);
  const syncingRef = useRef<"left" | "right" | null>(null);

  const handleLeftNumPages = useCallback((n: number) => setLeftNumPages(n), []);
  const handleRightNumPages = useCallback((n: number) => setRightNumPages(n), []);
  const handleBiNumPages = useCallback((n: number) => setBiNumPages(n), []);
  const handleReflowNumPages = useCallback((n: number) => setReflowNumPages(n), []);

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
    return (
      <main className="wb-main">
        <div className="empty-state">
          <div style={{ fontSize: 16, fontWeight: 700, color: "var(--text)" }}>
            PaperTranslator v2 · 交互式桌面科研工作台
          </div>
          <div>请从左侧拖入 PDF / LaTeX / Office 论文，或输入 arXiv ID 开始双栏精译与精修。</div>
        </div>
      </main>
    );
  }

  const origPdfUrl = job.artifacts?.original_pdf?.url ?? null;
  const trPdfUrl = job.artifacts?.translated_pdf?.url ?? null;
  const biPdfUrl = job.artifacts?.bilingual_pdf?.url ?? null;
  const reflowPdfUrl = job.artifacts?.bilingual_reflow_pdf?.url ?? null;
  const effectiveMode: ViewerMode =
    viewerMode === "dual_pdf" && !origPdfUrl && !trPdfUrl ? "bilingual_stream" : viewerMode;

  return (
    <main className="wb-main">
      <div className="viewer-toolbar">
        <div className="viewer-toolbar-group">
          {effectiveMode !== "bilingual_stream" ? (
            <>
              <button
                className="btn btn-sm"
                disabled={currentPage <= 1}
                onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
              >
                <ChevronLeft size={14} />
              </button>
              <span style={{ fontWeight: 600, minWidth: 74, textAlign: "center" }}>
                第 {currentPage} / {numPages} 页
              </span>
              <button
                className="btn btn-sm"
                disabled={currentPage >= numPages}
                onClick={() => setCurrentPage((p) => Math.min(numPages, p + 1))}
              >
                <ChevronRight size={14} />
              </button>

              <button
                className="btn btn-sm"
                onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.15).toFixed(2)))}
                title="缩小"
              >
                <ZoomOut size={13} />
              </button>
              <span style={{ minWidth: 42, textAlign: "center" }}>{Math.round(zoom * 100)}%</span>
              <button
                className="btn btn-sm"
                onClick={() => setZoom((z) => Math.min(2.2, +(z + 0.15).toFixed(2)))}
                title="放大"
              >
                <ZoomIn size={13} />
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
              zoom={zoom}
              pageMeta={pageMeta}
              overlays={pageOverlays}
              selectedBlockId={selectedBlockId}
              hoveredBlockId={hoveredBlockId}
              showOverlays={showOverlays}
              scrollRef={leftScrollRef}
              onScroll={() => handleSyncScroll("left")}
              onNumPages={handleLeftNumPages}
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
            zoom={zoom}
            pageMeta={pageMeta}
            overlays={pageOverlays}
            selectedBlockId={selectedBlockId}
            hoveredBlockId={hoveredBlockId}
            showOverlays={showOverlays}
            scrollRef={rightScrollRef}
            onScroll={() => handleSyncScroll("right")}
            onNumPages={handleRightNumPages}
            onHoverBlock={setHoveredBlockId}
            onSelectBlock={onSelectBlock}
          />
        </div>
      )}

      {effectiveMode === "bilingual_pdf" && (
        <div className="dual-pane-single">
          <PdfCanvasPane
            title={`双语对照拼版 PDF (${job.bilingual_layout || "side_by_side"})`}
            pdfUrl={biPdfUrl}
            pageNumber={currentPage}
            zoom={zoom}
            pageMeta={null}
            overlays={[]}
            selectedBlockId={selectedBlockId}
            hoveredBlockId={null}
            showOverlays={false}
            scrollRef={rightScrollRef}
            onScroll={() => {}}
            onNumPages={handleBiNumPages}
            onHoverBlock={() => {}}
            onSelectBlock={onSelectBlock}
          />
        </div>
      )}

      {effectiveMode === "bilingual_reflow_pdf" && (
        <div className="dual-pane-single">
          <PdfCanvasPane
            title={`流式双语精读 PDF (Auto-Paginated · ${job.target_lang.toUpperCase()})`}
            pdfUrl={reflowPdfUrl}
            pageNumber={currentPage}
            zoom={zoom}
            pageMeta={null}
            overlays={[]}
            selectedBlockId={selectedBlockId}
            hoveredBlockId={null}
            showOverlays={false}
            scrollRef={rightScrollRef}
            onScroll={() => {}}
            onNumPages={handleReflowNumPages}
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
