import React, { useEffect, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { authHeaders } from "../api";
import type { BBox, BlockInspectItem, PageMeta } from "../types";

// Zero-CDN local worker bundled directly by Vite into dist/
pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

export interface OverlayBox {
  block: BlockInspectItem;
  bbox: BBox;
  key: string;
}

export interface PdfCanvasPaneProps {
  title: string;
  pdfUrl: string | null;
  pageNumber: number; // 1-indexed
  zoom: number;
  pageMeta?: PageMeta | null;
  overlays?: OverlayBox[];
  selectedBlockId?: string | null;
  hoveredBlockId?: string | null;
  showOverlays?: boolean;
  scrollRef?: React.RefObject<HTMLDivElement>;
  emptyContent?: React.ReactNode;
  statusRight?: React.ReactNode;
  onScroll?: () => void;
  onNumPages?: (n: number) => void;
  onBasePageDims?: (dims: { w: number; h: number }, loadedUrl: string) => void;
  onHoverBlock?: (id: string | null) => void;
  onSelectBlock?: (block: BlockInspectItem) => void;
}

export const PdfCanvasPane: React.FC<PdfCanvasPaneProps> = ({
  title,
  pdfUrl,
  pageNumber,
  zoom,
  pageMeta = null,
  overlays = [],
  selectedBlockId = null,
  hoveredBlockId = null,
  showOverlays = false,
  scrollRef,
  emptyContent,
  statusRight,
  onScroll,
  onNumPages,
  onBasePageDims,
  onHoverBlock,
  onSelectBlock,
}) => {
  const internalScrollRef = useRef<HTMLDivElement>(null);
  const effectiveScrollRef = scrollRef ?? internalScrollRef;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const activeRenderTaskRef = useRef<pdfjsLib.RenderTask | null>(null);
  const destroyedDocsRef = useRef<WeakSet<pdfjsLib.PDFDocumentProxy>>(new WeakSet());
  const [pdfDoc, setPdfDoc] = useState<pdfjsLib.PDFDocumentProxy | null>(null);
  const [loadedUrl, setLoadedUrl] = useState<string>("");
  const [viewportSize, setViewportSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [pdfPageDims, setPdfPageDims] = useState<{ w: number; h: number }>({ w: 612, h: 792 });
  const [renderedMeta, setRenderedMeta] = useState<{
    url: string;
    page: number;
    zoom: number;
  } | null>(null);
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

    setPdfDoc(null);
    setLoadedUrl("");
    setViewportSize({ w: 0, h: 0 });
    setRenderedMeta(null);

    if (!pdfUrl) {
      setLoadErr("");
      setLoading(false);
      onNumPagesRef.current?.(0);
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
      .then(async (doc) => {
        if (cancelled) {
          void doc.destroy();
          return;
        }
        activeDoc = doc;
        // Measure page 1 dimensions BEFORE exposing pdfDoc so parent auto-fit zoom batches
        // into the same React commit — eliminating wasted stale-zoom render & cancel races.
        try {
          const firstPage = await doc.getPage(1);
          if (cancelled) {
            void doc.destroy();
            return;
          }
          const baseVp = firstPage.getViewport({ scale: 1.0 });
          const dims = { w: baseVp.width, h: baseVp.height };
          setPdfPageDims(dims);
          onBasePageDimsRef.current?.(dims, pdfUrl);
        } catch {
          // Fall back to measuring inside the page render effect
        }
        setPdfDoc(doc);
        setLoadedUrl(pdfUrl);
        onNumPagesRef.current?.(doc.numPages);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setLoadErr(err instanceof Error ? err.message : "PDF 加载失败");
          setPdfDoc(null);
          setLoadedUrl("");
          onNumPagesRef.current?.(0);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      if (activeRenderTaskRef.current) {
        activeRenderTaskRef.current.cancel();
      }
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

    void (async () => {
      try {
        const page = await pdfDoc.getPage(clampedPage);
        if (cancelled || !canvasRef.current) return;
        const baseViewport = page.getViewport({ scale: 1.0 });
        const dims = { w: baseViewport.width, h: baseViewport.height };
        setPdfPageDims(dims);
        onBasePageDimsRef.current?.(dims, loadedUrl);

        // Wait for any previous render task on this canvas to finish cancelling so pdf.js
        // never throws "Cannot use the same canvas during multiple render() operations".
        while (activeRenderTaskRef.current) {
          const prev = activeRenderTaskRef.current;
          prev.cancel();
          try {
            await prev.promise;
          } catch {
            // Ignore RenderingCancelledException / superseded render error
          }
          if (activeRenderTaskRef.current === prev) {
            activeRenderTaskRef.current = null;
          }
          if (cancelled || !canvasRef.current) return;
        }

        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const viewport = page.getViewport({ scale: zoom });
        const canvas = canvasRef.current;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        for (let attempt = 0; attempt < 2; attempt += 1) {
          if (cancelled || !canvasRef.current) return;
          canvas.width = Math.floor(viewport.width * dpr);
          canvas.height = Math.floor(viewport.height * dpr);
          canvas.style.width = `${viewport.width}px`;
          canvas.style.height = `${viewport.height}px`;
          setViewportSize({ w: viewport.width, h: viewport.height });

          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          renderTask = page.render({ canvasContext: ctx, viewport });
          activeRenderTaskRef.current = renderTask;
          try {
            await renderTask.promise;
            if (!cancelled) {
              setRenderedMeta({ url: loadedUrl, page: clampedPage, zoom });
            }
            break;
          } catch (renderErr: unknown) {
            const isCancel =
              Boolean(renderErr) &&
              (renderErr as { name?: string }).name === "RenderingCancelledException";
            if (isCancel && !cancelled && attempt === 0) {
              // External cancel while effect is still active: retry once cleanly
              continue;
            }
            throw renderErr;
          } finally {
            if (activeRenderTaskRef.current === renderTask) {
              activeRenderTaskRef.current = null;
            }
          }
        }
      } catch (err: unknown) {
        if (
          !cancelled &&
          err &&
          (err as { name?: string }).name !== "RenderingCancelledException"
        ) {
          setLoadErr(err instanceof Error ? err.message : "页面渲染错误");
        }
      }
    })();

    return () => {
      cancelled = true;
      if (renderTask) renderTask.cancel();
    };
  }, [pdfDoc, loadedUrl, pageNumber, zoom]);

  const refWidth = pageMeta?.width || pdfPageDims.w || 612;
  const refHeight = pageMeta?.height || pdfPageDims.h || 792;
  const sx = viewportSize.w > 0 ? viewportSize.w / refWidth : zoom;
  const sy = viewportSize.h > 0 ? viewportSize.h / refHeight : zoom;
  const clampedActivePage = pdfDoc ? Math.max(1, Math.min(pageNumber, pdfDoc.numPages)) : 1;
  const isCanvasReady = Boolean(
    !loadErr &&
      pdfDoc &&
      viewportSize.w > 0 &&
      renderedMeta &&
      renderedMeta.url === loadedUrl &&
      renderedMeta.page === clampedActivePage &&
      Math.abs(renderedMeta.zoom - zoom) < 0.001
  );

  return (
    <div
      className="pdf-pane"
      data-pdf-canvas-ready={isCanvasReady ? "true" : "false"}
      data-pdf-pages={pdfDoc?.numPages ?? 0}
      data-pdf-rendered-page={pdfDoc ? clampedActivePage : 0}
      data-pdf-zoom={zoom}
    >
      <div className="pdf-pane-header">
        <span>{title}</span>
        <span>
          {statusRight ??
            (loading ? "加载中..." : pdfDoc ? `共 ${pdfDoc.numPages} 页` : "暂无 PDF")}
        </span>
      </div>
      <div className="pdf-scroll-area" ref={effectiveScrollRef} onScroll={onScroll}>
        {loadErr && (
          <div className="empty-state">
            <AlertTriangle size={20} color="#d93848" />
            <div>{loadErr}</div>
            <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setReloadNonce((n) => n + 1)}
              >
                <RefreshCw size={12} />
                重试加载
              </button>
            </div>
          </div>
        )}
        {!loadErr &&
          !pdfUrl &&
          (emptyContent ?? <div className="empty-state">当前视图暂无对应 PDF 产物</div>)}
        {!loadErr && pdfUrl && viewportSize.w === 0 && (
          <div className="empty-state">正在渲染 PDF...</div>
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
            {showOverlays && viewportSize.w > 0 && overlays.length > 0 && (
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
                      onMouseEnter={() => onHoverBlock?.(block.block_id)}
                      onMouseLeave={() => onHoverBlock?.(null)}
                      onClick={() => onSelectBlock?.(block)}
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
