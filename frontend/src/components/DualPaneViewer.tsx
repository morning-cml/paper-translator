import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Edit3,
  Eye,
  Link,
  Lock,
  Maximize2,
  Save,
  Unlock,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  BlockInspectItem,
  DocumentAlignment,
  JobItem,
  PageMeta,
  PartialWritebackResult,
} from "../types";
import { PdfCanvasPane, type OverlayBox } from "./PdfCanvasPane";

export type ViewerMode = "dual_pdf" | "bilingual_stream";
type DualSyncMode = "content" | "page" | "free";

interface DualPaneViewerProps {
  job: JobItem | null;
  blocks: BlockInspectItem[];
  pages: PageMeta[];
  alignment?: DocumentAlignment | null;
  viewerMode: ViewerMode;
  selectedBlockId: string | null;
  onSelectBlock: (block: BlockInspectItem) => void;
  onChangeViewerMode: (mode: ViewerMode) => void;
  onSaveBlockEdit: (
    blockId: string,
    payload: {
      translated_text: string;
      is_tagged: boolean;
      user_locked: boolean;
      note: string;
      rerender: boolean;
    }
  ) => Promise<{ ok: boolean; writeback: PartialWritebackResult | null }>;
  onUnlockBlock: (blockId: string) => Promise<void>;
}

const EMPTY_MODE_INFO: Record<ViewerMode, { title: string; desc: string }> = {
  dual_pdf: {
    title: "双栏同步校对",
    desc: "请从左侧拖入 PDF / LaTeX / Office 论文，或输入 arXiv ID 开始翻译；完成后将同步展示原文与译文 PDF，支持按内容锚点双向对齐翻页、段落高亮联动、流式就地精修与成品分类导出。",
  },
  bilingual_stream: {
    title: "流式双语校对",
    desc: "请从左侧导入任意文档（PDF / LaTeX / DOCX / PPTX / EPUB / Markdown / SRT）开始翻译；完成后可逐段对照、搜索异常段，点击任意段落卡片即可就地展开编辑并触发局部回写 PDF。",
  },
};

/** Piecewise-linear monotonic interpolation along sorted `[srcRatio, dstRatio]` anchor knots. */
function interpolateAnchorRatio(
  ratio: number,
  knots: Array<[number, number]>
): number {
  const clamped = Math.max(0, Math.min(1, ratio));
  if (knots.length <= 2) return clamped;
  for (let i = 0; i < knots.length - 1; i += 1) {
    const [x0, y0] = knots[i];
    const [x1, y1] = knots[i + 1];
    if (clamped >= x0 && clamped <= x1) {
      const span = x1 - x0;
      if (span <= 1e-4) return y0;
      const t = (clamped - x0) / span;
      return Math.max(0, Math.min(1, y0 + t * (y1 - y0)));
    }
  }
  return clamped;
}

export const DualPaneViewer: React.FC<DualPaneViewerProps> = ({
  job,
  blocks,
  pages,
  alignment = null,
  viewerMode,
  selectedBlockId,
  onSelectBlock,
  onChangeViewerMode,
  onSaveBlockEdit,
  onUnlockBlock,
}) => {
  const [leftPage, setLeftPage] = useState(1);
  const [rightPage, setRightPage] = useState(1);
  const [pairIdx, setPairIdx] = useState(0);
  const [leftNumPages, setLeftNumPages] = useState(0);
  const [rightNumPages, setRightNumPages] = useState(0);
  const [zoom, setZoom] = useState(1.15);
  const [basePageWidth, setBasePageWidth] = useState(612);
  const [syncScroll, setSyncScroll] = useState(true);
  const [userSyncMode, setUserSyncMode] = useState<DualSyncMode | null>(null);
  const [showOverlays, setShowOverlays] = useState(true);
  const [hoveredBlockId, setHoveredBlockId] = useState<string | null>(null);
  const [searchText, setSearchText] = useState("");
  const [failedOnly, setFailedOnly] = useState(false);

  // In-place inline paragraph editor state (for `bilingual_stream` mode)
  const [editingBlockId, setEditingBlockId] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [draftNote, setDraftNote] = useState("");
  const [draftLockOnSave, setDraftLockOnSave] = useState(true);
  const [savingBlockId, setSavingBlockId] = useState<string | null>(null);
  const [lastWritebackByBlock, setLastWritebackByBlock] = useState<
    Record<string, PartialWritebackResult>
  >({});

  const leftScrollRef = useRef<HTMLDivElement>(null);
  const rightScrollRef = useRef<HTMLDivElement>(null);
  const syncingRef = useRef<"left" | "right" | null>(null);

  const handleLeftNumPages = useCallback((n: number) => setLeftNumPages(n), []);
  const handleRightNumPages = useCallback((n: number) => setRightNumPages(n), []);

  const hasContentAlignment = Boolean(
    alignment?.available &&
      alignment.orig_to_tr_page.length > 0 &&
      alignment.tr_to_orig_page.length > 0 &&
      alignment.bilingual_pairs.length > 0 &&
      (leftNumPages === 0 || alignment.orig_num_pages === leftNumPages) &&
      (rightNumPages === 0 || alignment.tr_num_pages === rightNumPages)
  );

  const effectiveSyncMode: DualSyncMode = useMemo(() => {
    if (userSyncMode !== null) {
      if (userSyncMode === "content" && !hasContentAlignment) return "page";
      return userSyncMode;
    }
    return hasContentAlignment ? "content" : "page";
  }, [userSyncMode, hasContentAlignment]);

  const effectiveLeftTotal = useMemo(
    () =>
      Math.max(
        1,
        leftNumPages || (hasContentAlignment ? alignment?.orig_num_pages ?? 0 : 0),
        pages.length
      ),
    [leftNumPages, hasContentAlignment, alignment?.orig_num_pages, pages.length]
  );
  const effectiveRightTotal = useMemo(
    () =>
      Math.max(
        1,
        rightNumPages || (hasContentAlignment ? alignment?.tr_num_pages ?? 0 : 0),
        pages.length
      ),
    [rightNumPages, hasContentAlignment, alignment?.tr_num_pages, pages.length]
  );
  const maxDualPages = useMemo(
    () => Math.max(1, effectiveLeftTotal, effectiveRightTotal),
    [effectiveLeftTotal, effectiveRightTotal]
  );

  const alignedPairs = useMemo(
    () => (hasContentAlignment && alignment ? alignment.bilingual_pairs : []),
    [hasContentAlignment, alignment]
  );

  const findBestPairIdx = useCallback(
    (origP1: number, trP1: number): number => {
      if (alignedPairs.length === 0) return 0;
      const o0 = origP1 - 1;
      const t0 = trP1 - 1;
      const exact = alignedPairs.findIndex((p) => p.orig_page === o0 && p.tr_page === t0);
      if (exact >= 0) return exact;
      let best = 0;
      let bestDist = Infinity;
      for (let i = 0; i < alignedPairs.length; i += 1) {
        const d =
          Math.abs(alignedPairs[i].orig_page - o0) + Math.abs(alignedPairs[i].tr_page - t0);
        if (d < bestDist) {
          bestDist = d;
          best = i;
        }
      }
      return best;
    },
    [alignedPairs]
  );

  const updateZoom = useCallback((updater: number | ((prev: number) => number)) => {
    setZoom((cur) => {
      const next = typeof updater === "function" ? updater(cur) : updater;
      const clamped = Math.max(0.4, Math.min(2.2, +next.toFixed(2)));
      return cur === clamped ? cur : clamped;
    });
  }, []);

  const handleDualBaseDims = useCallback((dims: { w: number; h: number }) => {
    if (dims.w > 0) {
      setBasePageWidth((prev) => (Math.abs(prev - dims.w) < 0.5 ? prev : dims.w));
    }
  }, []);

  const handleFitWidth = useCallback(() => {
    const container = rightScrollRef.current || leftScrollRef.current;
    const baseW = basePageWidth || 612;
    if (!container || baseW <= 0) return;
    const availW = Math.max(200, container.clientWidth - 40);
    const nextZoom = Math.max(0.4, Math.min(2.2, +(availW / baseW).toFixed(2)));
    updateZoom(nextZoom);
  }, [basePageWidth, updateZoom]);

  // Reset pagination & mode when active job changes
  useEffect(() => {
    setLeftPage(1);
    setRightPage(1);
    setPairIdx(0);
    setLeftNumPages(0);
    setRightNumPages(0);
    setUserSyncMode(null);
    setEditingBlockId(null);
    setLastWritebackByBlock({});
  }, [job?.job_id]);

  // Keep page indices within loaded bounds
  useEffect(() => {
    setLeftPage((prev) => Math.min(Math.max(1, prev), effectiveLeftTotal));
  }, [effectiveLeftTotal, viewerMode]);

  useEffect(() => {
    setRightPage((prev) => Math.min(Math.max(1, prev), effectiveRightTotal));
  }, [effectiveRightTotal, viewerMode]);

  // When switching into "page" sync mode, unify both sides cleanly
  const handleSelectSyncMode = useCallback(
    (nextMode: DualSyncMode) => {
      setUserSyncMode(nextMode);
      if (nextMode === "page") {
        const unified = Math.min(Math.max(1, rightPage), maxDualPages);
        setLeftPage(Math.min(unified, effectiveLeftTotal));
        setRightPage(Math.min(unified, effectiveRightTotal));
      } else if (nextMode === "content" && hasContentAlignment && alignment) {
        const trIdx = Math.max(0, Math.min(rightPage - 1, alignment.tr_to_orig_page.length - 1));
        const mappedLeft = (alignment.tr_to_orig_page[trIdx] ?? 0) + 1;
        setLeftPage(mappedLeft);
        setPairIdx(findBestPairIdx(mappedLeft, rightPage));
      }
    },
    [rightPage, maxDualPages, effectiveLeftTotal, effectiveRightTotal, hasContentAlignment, alignment, findBestPairIdx]
  );

  // Global prev/next steppers in main toolbar
  const handleGlobalStep = useCallback(
    (delta: number) => {
      if (effectiveSyncMode === "content" && alignedPairs.length > 0) {
        const nextIdx = Math.max(0, Math.min(alignedPairs.length - 1, pairIdx + delta));
        const pair = alignedPairs[nextIdx];
        setPairIdx(nextIdx);
        setLeftPage(pair.orig_page + 1);
        setRightPage(pair.tr_page + 1);
        return;
      }
      if (effectiveSyncMode === "free") {
        setLeftPage((p) => Math.max(1, Math.min(effectiveLeftTotal, p + delta)));
        setRightPage((p) => Math.max(1, Math.min(effectiveRightTotal, p + delta)));
        return;
      }
      const next = Math.max(1, Math.min(maxDualPages, Math.max(leftPage, rightPage) + delta));
      setLeftPage(next);
      setRightPage(next);
    },
    [
      effectiveSyncMode,
      alignedPairs,
      pairIdx,
      effectiveLeftTotal,
      effectiveRightTotal,
      maxDualPages,
      leftPage,
      rightPage,
    ]
  );

  // Independent per-pane steppers (auto-follow the opposite pane in "content" mode!)
  const handleStepLeftPane = useCallback(
    (delta: number) => {
      const nextLeft = Math.max(1, Math.min(effectiveLeftTotal, leftPage + delta));
      setLeftPage(nextLeft);
      if (effectiveSyncMode === "content" && hasContentAlignment && alignment) {
        const idx = Math.max(0, Math.min(nextLeft - 1, alignment.orig_to_tr_page.length - 1));
        const mappedRight = (alignment.orig_to_tr_page[idx] ?? 0) + 1;
        setRightPage(mappedRight);
        setPairIdx(findBestPairIdx(nextLeft, mappedRight));
      } else if (effectiveSyncMode === "page") {
        setRightPage(nextLeft);
      }
    },
    [effectiveLeftTotal, leftPage, effectiveSyncMode, hasContentAlignment, alignment, findBestPairIdx]
  );

  const handleStepRightPane = useCallback(
    (delta: number) => {
      const nextRight = Math.max(1, Math.min(effectiveRightTotal, rightPage + delta));
      setRightPage(nextRight);
      if (effectiveSyncMode === "content" && hasContentAlignment && alignment) {
        const idx = Math.max(0, Math.min(nextRight - 1, alignment.tr_to_orig_page.length - 1));
        const mappedLeft = (alignment.tr_to_orig_page[idx] ?? 0) + 1;
        setLeftPage(mappedLeft);
        setPairIdx(findBestPairIdx(mappedLeft, nextRight));
      } else if (effectiveSyncMode === "page") {
        setLeftPage(nextRight);
      }
    },
    [effectiveRightTotal, rightPage, effectiveSyncMode, hasContentAlignment, alignment, findBestPairIdx]
  );

  // Scroll both panes gently to target normalized vertical ratios (0..1)
  const scrollPaneToRatio = useCallback(
    (ref: React.RefObject<HTMLDivElement>, targetRatio: number) => {
      const el = ref.current;
      if (!el) return;
      const maxScroll = el.scrollHeight - el.clientHeight;
      if (maxScroll <= 0) return;
      const clamped = Math.max(0, Math.min(1, targetRatio - 0.12));
      el.scrollTop = clamped * maxScroll;
    },
    []
  );

  // Jump both panes to exact aligned pages + vertical ratios when a block is selected
  useEffect(() => {
    if (!selectedBlockId) return;
    const found = blocks.find((b) => b.block_id === selectedBlockId);
    if (!found) return;

    const ba = alignment?.block_alignments?.[found.block_id];
    if (effectiveSyncMode === "content" && hasContentAlignment && ba) {
      const targetLeft = ba.orig_page + 1;
      const targetRight = ba.tr_page + 1;
      setLeftPage(targetLeft);
      setRightPage(targetRight);
      setPairIdx(findBestPairIdx(targetLeft, targetRight));
      requestAnimationFrame(() => {
        scrollPaneToRatio(leftScrollRef, ba.orig_y_ratio);
        scrollPaneToRatio(rightScrollRef, ba.tr_y_ratio);
      });
      return;
    }

    if (found.page_indices.length > 0) {
      const targetPage = found.page_indices[0] + 1;
      if (effectiveSyncMode === "content" && hasContentAlignment && alignment) {
        const trIdx = Math.max(0, Math.min(targetPage - 1, alignment.tr_to_orig_page.length - 1));
        const mappedLeft = (alignment.tr_to_orig_page[trIdx] ?? 0) + 1;
        setRightPage(targetPage);
        setLeftPage(mappedLeft);
        setPairIdx(findBestPairIdx(mappedLeft, targetPage));
      } else {
        setLeftPage(targetPage);
        setRightPage(targetPage);
      }
    }
  }, [selectedBlockId]); // eslint-disable-line react-hooks/exhaustive-deps

  function openInlineEditor(blk: BlockInspectItem): void {
    onSelectBlock(blk);
    setEditingBlockId(blk.block_id);
    setDraftText(blk.translated_tagged_text || blk.translated_text || "");
    setDraftNote(blk.override_note || "");
    setDraftLockOnSave(true);
  }

  function closeInlineEditor(): void {
    setEditingBlockId(null);
  }

  async function handleSaveInline(blk: BlockInspectItem): Promise<void> {
    if (!draftText.trim() || savingBlockId) return;
    setSavingBlockId(blk.block_id);
    try {
      const res = await onSaveBlockEdit(blk.block_id, {
        translated_text: draftText,
        is_tagged: blk.has_inline_tags,
        user_locked: draftLockOnSave,
        note: draftNote,
        rerender: true,
      });
      if (res.ok) {
        if (res.writeback) {
          setLastWritebackByBlock((prev) => ({ ...prev, [blk.block_id]: res.writeback! }));
        }
        setEditingBlockId(null);
      }
    } finally {
      setSavingBlockId(null);
    }
  }

  const leftPageIdx = leftPage - 1;
  const rightPageIdx = rightPage - 1;

  // Build monotonic piecewise-linear anchor knots for scroll sync on the currently displayed pair
  const scrollKnotsLeftToRight = useMemo<Array<[number, number]>>(() => {
    if (!hasContentAlignment || !alignment || effectiveSyncMode !== "content") {
      return [
        [0, 0],
        [1, 1],
      ];
    }
    const raw: Array<[number, number]> = [];
    for (const ba of Object.values(alignment.block_alignments)) {
      if (ba.orig_page === leftPageIdx && ba.tr_page === rightPageIdx) {
        raw.push([ba.orig_y_ratio, ba.tr_y_ratio]);
      }
    }
    if (raw.length === 0) {
      return [
        [0, 0],
        [1, 1],
      ];
    }
    raw.sort((a, b) => a[0] - b[0]);
    const mono: Array<[number, number]> = [[0, 0]];
    for (const [ox, ty] of raw) {
      const prev = mono[mono.length - 1];
      if (ox > prev[0] + 0.02 && ty >= prev[1]) {
        mono.push([ox, ty]);
      }
    }
    mono.push([1, 1]);
    return mono;
  }, [hasContentAlignment, alignment, effectiveSyncMode, leftPageIdx, rightPageIdx]);

  const scrollKnotsRightToLeft = useMemo<Array<[number, number]>>(() => {
    const rev: Array<[number, number]> = [[0, 0]];
    for (let i = 1; i < scrollKnotsLeftToRight.length - 1; i += 1) {
      const [ox, ty] = scrollKnotsLeftToRight[i];
      const prev = rev[rev.length - 1];
      if (ty > prev[0] + 0.02 && ox >= prev[1]) {
        rev.push([ty, ox]);
      }
    }
    rev.push([1, 1]);
    return rev;
  }, [scrollKnotsLeftToRight]);

  function handleSyncScroll(side: "left" | "right"): void {
    if (!syncScroll || effectiveSyncMode === "free") return;
    if (syncingRef.current && syncingRef.current !== side) return;
    const src = side === "left" ? leftScrollRef.current : rightScrollRef.current;
    const dst = side === "left" ? rightScrollRef.current : leftScrollRef.current;
    if (!src || !dst) return;

    const maxSrc = src.scrollHeight - src.clientHeight;
    const maxDst = dst.scrollHeight - dst.clientHeight;
    if (maxSrc <= 0 || maxDst <= 0) return;

    syncingRef.current = side;
    const srcRatio = src.scrollTop / maxSrc;
    const dstRatio =
      effectiveSyncMode === "content"
        ? interpolateAnchorRatio(
            srcRatio,
            side === "left" ? scrollKnotsLeftToRight : scrollKnotsRightToLeft
          )
        : srcRatio;
    dst.scrollTop = dstRatio * maxDst;
    dst.scrollLeft = src.scrollLeft;
    requestAnimationFrame(() => {
      syncingRef.current = null;
    });
  }

  const blockById = useMemo(() => {
    const map = new Map<string, BlockInspectItem>();
    for (const blk of blocks) {
      map.set(blk.block_id, blk);
    }
    return map;
  }, [blocks]);

  const leftPageMeta = useMemo<PageMeta | null>(() => {
    if (alignment?.orig_pages && alignment.orig_pages[leftPageIdx]) {
      const d = alignment.orig_pages[leftPageIdx];
      return {
        page_index: d.page_index,
        width: d.width,
        height: d.height,
        rotation: d.rotation,
        is_scanned: false,
      };
    }
    return pages.find((p) => p.page_index === leftPageIdx) ?? null;
  }, [alignment?.orig_pages, pages, leftPageIdx]);

  const rightPageMeta = useMemo<PageMeta | null>(() => {
    if (alignment?.tr_pages && alignment.tr_pages[rightPageIdx]) {
      const d = alignment.tr_pages[rightPageIdx];
      return {
        page_index: d.page_index,
        width: d.width,
        height: d.height,
        rotation: d.rotation,
        is_scanned: false,
      };
    }
    return pages.find((p) => p.page_index === rightPageIdx) ?? null;
  }, [alignment?.tr_pages, pages, rightPageIdx]);

  const rightPageOverlays = useMemo<OverlayBox[]>(() => {
    const list: OverlayBox[] = [];
    for (const blk of blocks) {
      let added = false;
      for (let i = 0; i < blk.anchors.length; i += 1) {
        const anc = blk.anchors[i];
        if (anc.page_index === rightPageIdx && anc.bbox) {
          list.push({ block: blk, bbox: anc.bbox, key: `${blk.block_id}_a_${i}` });
          added = true;
        }
      }
      if (!added) {
        for (let i = 0; i < blk.synctex_locations.length; i += 1) {
          const loc = blk.synctex_locations[i];
          if (loc.page_index === rightPageIdx && loc.bbox) {
            list.push({ block: blk, bbox: loc.bbox, key: `${blk.block_id}_st_${i}` });
          }
        }
      }
    }
    return list;
  }, [blocks, rightPageIdx]);

  const leftPageOverlays = useMemo<OverlayBox[]>(() => {
    if (job?.track === "latex") {
      if (!alignment?.block_alignments) return [];
      const list: OverlayBox[] = [];
      for (const ba of Object.values(alignment.block_alignments)) {
        if (ba.orig_page !== leftPageIdx) continue;
        const blk = blockById.get(ba.block_id);
        if (!blk) continue;
        list.push({
          block: blk,
          bbox: ba.orig_bbox,
          key: `${ba.block_id}_orig_${leftPageIdx}`,
        });
      }
      return list;
    }
    // Track B PDF: exact same-page anchors on left pane
    const list: OverlayBox[] = [];
    for (const blk of blocks) {
      for (let i = 0; i < blk.anchors.length; i += 1) {
        const anc = blk.anchors[i];
        if (anc.page_index === leftPageIdx && anc.bbox) {
          list.push({ block: blk, bbox: anc.bbox, key: `${blk.block_id}_la_${i}` });
        }
      }
    }
    return list;
  }, [job?.track, alignment?.block_alignments, blockById, blocks, leftPageIdx]);

  const currentAlignedPair = useMemo(() => {
    if (effectiveSyncMode !== "content" || alignedPairs.length === 0) return null;
    const exact = alignedPairs.find(
      (p) => p.orig_page === leftPageIdx && p.tr_page === rightPageIdx
    );
    return exact ?? alignedPairs[Math.min(pairIdx, alignedPairs.length - 1)] ?? null;
  }, [effectiveSyncMode, alignedPairs, leftPageIdx, rightPageIdx, pairIdx]);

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

  const selectedBlock = useMemo(
    () => blocks.find((b) => b.block_id === selectedBlockId) ?? null,
    [blocks, selectedBlockId]
  );

  if (!job) {
    const emptyInfo = EMPTY_MODE_INFO[viewerMode];
    return (
      <main className="wb-main">
        <div className="empty-state">
          <div style={{ fontSize: 16, fontWeight: 700, color: "var(--text)" }}>
            PaperTranslator v2 · {emptyInfo.title}
          </div>
          <div style={{ maxWidth: 540, lineHeight: 1.6 }}>{emptyInfo.desc}</div>
        </div>
      </main>
    );
  }

  const origPdfUrl = job.artifacts?.original_pdf?.url ?? null;
  const trPdfUrl = job.artifacts?.translated_pdf?.url ?? null;
  const effectiveMode: ViewerMode =
    viewerMode === "dual_pdf" && !origPdfUrl && !trPdfUrl ? "bilingual_stream" : viewerMode;
  const hasActivePdf = effectiveMode === "dual_pdf" && Boolean(origPdfUrl || trPdfUrl);
  const hasUnequalDualPages =
    leftNumPages > 0 && rightNumPages > 0 && leftNumPages !== rightNumPages;
  const showIndependentSteppers = Boolean(
    origPdfUrl && trPdfUrl && (hasContentAlignment || hasUnequalDualPages)
  );

  const canGlobalPrev =
    hasActivePdf &&
    (effectiveSyncMode === "content" && alignedPairs.length > 0
      ? pairIdx > 0
      : Math.max(leftPage, rightPage) > 1);
  const canGlobalNext =
    hasActivePdf &&
    (effectiveSyncMode === "content" && alignedPairs.length > 0
      ? pairIdx < alignedPairs.length - 1
      : effectiveSyncMode === "free"
        ? leftPage < effectiveLeftTotal || rightPage < effectiveRightTotal
        : Math.max(leftPage, rightPage) < maxDualPages);

  const globalPageLabel = !hasActivePdf
    ? "— / —"
    : leftPage !== rightPage && origPdfUrl && trPdfUrl
      ? `原文 P.${leftPage} ↔ 译文 P.${rightPage}`
      : `第 ${rightPage} / ${maxDualPages} 页`;

  const leftAtEnd =
    hasUnequalDualPages &&
    leftPage >= effectiveLeftTotal &&
    rightPage > effectiveLeftTotal;
  const rightAtEnd =
    hasUnequalDualPages &&
    rightPage >= effectiveRightTotal &&
    leftPage > effectiveRightTotal;

  const leftStatusRight: React.ReactNode = showIndependentSteppers ? (
    <span className="pane-page-stepper">
      <button
        type="button"
        className="pane-step-btn"
        data-pane-prev="left"
        disabled={leftPage <= 1}
        onClick={() => handleStepLeftPane(-1)}
        title="原文上一页"
      >
        <ChevronLeft size={12} />
      </button>
      <span data-pane-page="left">
        第 {Math.min(leftPage, effectiveLeftTotal)} / {effectiveLeftTotal} 页
        {leftAtEnd
          ? "（已至末页）"
          : currentAlignedPair?.orig_repeated
            ? "（续）"
            : ""}
      </span>
      <button
        type="button"
        className="pane-step-btn"
        data-pane-next="left"
        disabled={leftPage >= effectiveLeftTotal}
        onClick={() => handleStepLeftPane(1)}
        title="原文下一页"
      >
        <ChevronRight size={12} />
      </button>
    </span>
  ) : hasUnequalDualPages ? (
    leftPage > leftNumPages || leftAtEnd
      ? `第 ${leftNumPages} / ${leftNumPages} 页（已至末页）`
      : `第 ${leftPage} / ${leftNumPages} 页`
  ) : undefined;

  const rightStatusRight: React.ReactNode = showIndependentSteppers ? (
    <span className="pane-page-stepper">
      <button
        type="button"
        className="pane-step-btn"
        data-pane-prev="right"
        disabled={rightPage <= 1}
        onClick={() => handleStepRightPane(-1)}
        title="译文上一页"
      >
        <ChevronLeft size={12} />
      </button>
      <span data-pane-page="right">
        第 {Math.min(rightPage, effectiveRightTotal)} / {effectiveRightTotal} 页
        {rightAtEnd
          ? "（已至末页）"
          : currentAlignedPair?.tr_repeated
            ? "（续）"
            : ""}
      </span>
      <button
        type="button"
        className="pane-step-btn"
        data-pane-next="right"
        disabled={rightPage >= effectiveRightTotal}
        onClick={() => handleStepRightPane(1)}
        title="译文下一页"
      >
        <ChevronRight size={12} />
      </button>
    </span>
  ) : hasUnequalDualPages ? (
    rightPage > rightNumPages || rightAtEnd
      ? `第 ${rightNumPages} / ${rightNumPages} 页（已至末页）`
      : `第 ${rightPage} / ${rightNumPages} 页`
  ) : undefined;

  const sharedLandmarkSummary =
    currentAlignedPair && currentAlignedPair.shared_landmarks.length > 0
      ? currentAlignedPair.shared_landmarks.slice(0, 2).join(" · ")
      : "";

  return (
    <main className="wb-main">
      <div className="viewer-toolbar">
        <div className="viewer-toolbar-group">
          {effectiveMode !== "bilingual_stream" ? (
            <>
              <button
                type="button"
                className="btn btn-sm"
                data-nav-prev="true"
                disabled={!canGlobalPrev}
                onClick={() => handleGlobalStep(-1)}
                title={
                  effectiveSyncMode === "content" ? "上一组内容对齐页" : "上一页"
                }
              >
                <ChevronLeft size={14} />
              </button>
              <span
                data-dual-page-indicator="true"
                style={{ fontWeight: 600, minWidth: 78, textAlign: "center", whiteSpace: "nowrap" }}
                title={
                  effectiveSyncMode === "content" && alignedPairs.length > 0
                    ? `按内容锚点同步（第 ${pairIdx + 1} / ${alignedPairs.length} 组对照）`
                    : undefined
                }
              >
                {globalPageLabel}
              </span>
              <button
                type="button"
                className="btn btn-sm"
                data-nav-next="true"
                disabled={!canGlobalNext}
                onClick={() => handleGlobalStep(1)}
                title={
                  effectiveSyncMode === "content" ? "下一组内容对齐页" : "下一页"
                }
              >
                <ChevronRight size={14} />
              </button>

              {hasContentAlignment && origPdfUrl && trPdfUrl && (
                <div
                  className="sync-mode-group"
                  data-sync-mode={effectiveSyncMode}
                  role="group"
                  aria-label="左右页同步模式"
                >
                  <button
                    type="button"
                    className={`sync-mode-btn ${effectiveSyncMode === "content" ? "active" : ""}`}
                    data-sync-option="content"
                    onClick={() => handleSelectSyncMode("content")}
                    title="基于章节/图表/段落锚点自动对齐左右对应页（解决中英篇幅差串页）"
                  >
                    内容同步
                  </button>
                  <button
                    type="button"
                    className={`sync-mode-btn ${effectiveSyncMode === "page" ? "active" : ""}`}
                    data-sync-option="page"
                    onClick={() => handleSelectSyncMode("page")}
                    title="左右锁定同一页码"
                  >
                    页码同步
                  </button>
                  <button
                    type="button"
                    className={`sync-mode-btn ${effectiveSyncMode === "free" ? "active" : ""}`}
                    data-sync-option="free"
                    onClick={() => handleSelectSyncMode("free")}
                    title="左右各自独立翻页与滚动"
                  >
                    自由翻页
                  </button>
                </div>
              )}

              {sharedLandmarkSummary && (
                <span
                  className="align-landmark-pill"
                  title={`当前左右共同锚点：${currentAlignedPair?.shared_landmarks.join("、")}`}
                >
                  锚点：{sharedLandmarkSummary}
                </span>
              )}

              <button
                type="button"
                className="btn btn-sm"
                disabled={!hasActivePdf}
                onClick={() => updateZoom((z) => z - 0.15)}
                title="缩小"
              >
                <ZoomOut size={13} />
              </button>
              <span style={{ minWidth: 42, textAlign: "center" }}>{Math.round(zoom * 100)}%</span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!hasActivePdf}
                onClick={() => updateZoom((z) => z + 0.15)}
                title="放大"
              >
                <ZoomIn size={13} />
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!hasActivePdf}
                onClick={handleFitWidth}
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
          {effectiveMode === "dual_pdf" && selectedBlock && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                openInlineEditor(selectedBlock);
                onChangeViewerMode("bilingual_stream");
              }}
              title="切换到流式双语校对并编辑当前选中段落"
            >
              <Edit3 size={12} />
              编辑 {selectedBlock.block_id}
            </button>
          )}
          {effectiveMode === "dual_pdf" && (
            <>
              <button
                type="button"
                className={`btn btn-sm ${syncScroll && effectiveSyncMode !== "free" ? "btn-primary" : ""}`}
                disabled={effectiveSyncMode === "free"}
                onClick={() => setSyncScroll((s) => !s)}
                title={
                  effectiveSyncMode === "content"
                    ? "按内容锚点曲线同步滚动左右两栏"
                    : "左右双栏同步滚动"
                }
              >
                <Link size={12} />
                同步滚动
              </button>
              <button
                type="button"
                className={`btn btn-sm ${showOverlays ? "btn-primary" : ""}`}
                onClick={() => setShowOverlays((s) => !s)}
                title="显示可点击段落高亮框"
              >
                <Eye size={12} />
                段落高亮框 ({rightPageOverlays.length})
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
              pageNumber={leftPage}
              zoom={zoom}
              pageMeta={leftPageMeta}
              overlays={leftPageOverlays}
              selectedBlockId={selectedBlockId}
              hoveredBlockId={hoveredBlockId}
              showOverlays={showOverlays && leftPageOverlays.length > 0}
              statusRight={leftStatusRight}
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
            pageNumber={rightPage}
            zoom={zoom}
            pageMeta={rightPageMeta}
            overlays={rightPageOverlays}
            selectedBlockId={selectedBlockId}
            hoveredBlockId={hoveredBlockId}
            showOverlays={showOverlays}
            statusRight={rightStatusRight}
            scrollRef={rightScrollRef}
            onScroll={() => handleSyncScroll("right")}
            onNumPages={handleRightNumPages}
            onBasePageDims={handleDualBaseDims}
            onHoverBlock={setHoveredBlockId}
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
            filteredStreamBlocks.map((blk) => {
              const isEditing = editingBlockId === blk.block_id;
              const isSaving = savingBlockId === blk.block_id;
              const wbInfo = lastWritebackByBlock[blk.block_id];
              return (
                <div
                  key={blk.block_id}
                  data-block-id={blk.block_id}
                  className={`bilingual-row ${blk.block_id === selectedBlockId ? "selected" : ""} ${
                    blk.user_locked ? "locked" : ""
                  } ${blk.failed ? "failed" : ""} ${isEditing ? "editing" : ""}`}
                  onClick={() => {
                    if (!isEditing) {
                      openInlineEditor(blk);
                    }
                  }}
                >
                  <div className="bilingual-row-head">
                    <span>
                      <strong>{blk.block_id}</strong> · {blk.block_type}
                      {blk.section_path ? ` · ${blk.section_path}` : ""}
                      {blk.page_indices.length > 0 ? ` · P.${blk.page_indices[0] + 1}` : ""}
                    </span>
                    <span
                      style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
                      onClick={(e) => e.stopPropagation()}
                    >
                      {blk.user_locked && (
                        <span className="chip chip-completed">
                          <Lock size={10} /> 已锁定
                        </span>
                      )}
                      {blk.failed && <span className="chip chip-failed">待修复</span>}
                      {blk.matched_glossary.length > 0 && (
                        <span className="chip">术语 {blk.matched_glossary.length}</span>
                      )}
                      {wbInfo && !isEditing && (
                        <span className="chip chip-completed">
                          已局部回写 v{wbInfo.artifact_version}
                        </span>
                      )}
                      <button
                        type="button"
                        className="btn btn-sm"
                        data-edit-block-btn={blk.block_id}
                        style={{ padding: "2px 8px", fontSize: 11.5 }}
                        onClick={() => {
                          if (isEditing) {
                            closeInlineEditor();
                          } else {
                            openInlineEditor(blk);
                          }
                        }}
                      >
                        {isEditing ? (
                          <>
                            <X size={11} /> 收起
                          </>
                        ) : (
                          <>
                            <Edit3 size={11} /> 编辑译文
                          </>
                        )}
                      </button>
                    </span>
                  </div>

                  <div className="bilingual-src">{blk.source_text}</div>
                  <div className="bilingual-tr">
                    {blk.translated_text || (
                      <span style={{ color: "var(--text-muted)" }}>[未翻译]</span>
                    )}
                  </div>

                  {isEditing && (
                    <div
                      className="inline-editor"
                      data-inline-editor={blk.block_id}
                      onClick={(e) => e.stopPropagation()}
                    >
                      {(blk.matched_glossary.length > 0 || blk.qa_report) && (
                        <div className="inline-editor-meta">
                          {blk.matched_glossary.length > 0 && (
                            <div className="term-pill-list">
                              {blk.matched_glossary.map((g, idx) => (
                                <span
                                  key={`${g.source_term}_${idx}`}
                                  className="term-pill"
                                  title={g.note || ""}
                                >
                                  {g.source_term} → {g.target_term}
                                </span>
                              ))}
                            </div>
                          )}
                          {blk.qa_report && (
                            <div
                              style={{
                                display: "inline-flex",
                                alignItems: "center",
                                gap: 5,
                                fontSize: 11.5,
                                color: blk.qa_report.passed ? "var(--emerald)" : "var(--rose)",
                              }}
                            >
                              {blk.qa_report.passed ? (
                                <CheckCircle2 size={12} />
                              ) : (
                                <AlertCircle size={12} />
                              )}
                              QA {Math.round(blk.qa_report.score * 100)}%
                            </div>
                          )}
                        </div>
                      )}

                      {blk.qa_report && blk.qa_report.issues.length > 0 && (
                        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                          {blk.qa_report.issues.map((iss, idx) => (
                            <div
                              key={`${iss.code}_${idx}`}
                              className={`qa-issue-item ${iss.severity}`}
                            >
                              <strong>[{iss.code}]</strong> {iss.message}
                            </div>
                          ))}
                        </div>
                      )}

                      {blk.has_inline_tags && (
                        <details>
                          <summary
                            style={{ cursor: "pointer", fontSize: 11.5, color: "var(--text-muted)" }}
                          >
                            查看原文内联标签 (Inline Tags)
                          </summary>
                          <div className="code-snippet" style={{ marginTop: 4 }}>
                            {blk.source_tagged_text}
                          </div>
                        </details>
                      )}

                      <textarea
                        className="field-textarea"
                        data-inline-textarea={blk.block_id}
                        rows={4}
                        value={draftText}
                        onChange={(e) => setDraftText(e.target.value)}
                        disabled={isSaving}
                        placeholder="输入精修后的译文..."
                      />

                      <div className="inline-editor-controls">
                        <input
                          className="field-input"
                          style={{ flex: 1, minWidth: 160 }}
                          placeholder="修改备注 (可选)"
                          value={draftNote}
                          onChange={(e) => setDraftNote(e.target.value)}
                          disabled={isSaving}
                        />
                        <label
                          style={{
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 5,
                            fontSize: 12,
                            whiteSpace: "nowrap",
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={draftLockOnSave}
                            onChange={(e) => setDraftLockOnSave(e.target.checked)}
                            disabled={isSaving}
                          />
                          锁定此段 (重译/重排保留)
                        </label>
                        {blk.user_locked && (
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={isSaving}
                            onClick={() => void onUnlockBlock(blk.block_id)}
                          >
                            <Unlock size={12} />
                            解锁
                          </button>
                        )}
                      </div>

                      <div className="inline-editor-actions">
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={isSaving}
                          onClick={closeInlineEditor}
                        >
                          取消
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          data-inline-save={blk.block_id}
                          disabled={isSaving || !draftText.trim()}
                          onClick={() => void handleSaveInline(blk)}
                        >
                          <Save size={13} />
                          {isSaving ? "局部回写中..." : "保存并局部回写 PDF"}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      )}
    </main>
  );
};
