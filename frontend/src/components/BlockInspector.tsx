import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Lock,
  RefreshCw,
  Save,
  Sparkles,
  Unlock,
  X,
  AlertCircle,
} from "lucide-react";
import type { BlockInspectItem, PartialWritebackResult } from "../types";

interface BlockInspectorProps {
  block: BlockInspectItem | null;
  defaultModel: string;
  onClose: () => void;
  onSaveEdit: (
    blockId: string,
    payload: {
      translated_text: string;
      is_tagged: boolean;
      user_locked: boolean;
      note: string;
      rerender: boolean;
    }
  ) => Promise<PartialWritebackResult | null>;
  onRetranslate: (
    blockId: string,
    payload: {
      model?: string | null;
      instruction: string;
      lock_after: boolean;
      rerender: boolean;
    }
  ) => Promise<PartialWritebackResult | null>;
  onUnlock: (blockId: string) => Promise<void>;
}

export const BlockInspector: React.FC<BlockInspectorProps> = ({
  block,
  defaultModel,
  onClose,
  onSaveEdit,
  onRetranslate,
  onUnlock,
}) => {
  const [draftText, setDraftText] = useState("");
  const [lockOnSave, setLockOnSave] = useState(true);
  const [note, setNote] = useState("");
  const [customModel, setCustomModel] = useState("");
  const [instruction, setInstruction] = useState("");
  const [lockAfterRetranslate, setLockAfterRetranslate] = useState(false);
  const [busy, setBusy] = useState(false);
  const [lastWriteback, setLastWriteback] = useState<PartialWritebackResult | null>(null);

  useEffect(() => {
    setLastWriteback(null);
  }, [block?.block_id]);

  useEffect(() => {
    if (!block) return;
    setDraftText(block.translated_tagged_text || block.translated_text || "");
    setLockOnSave(true);
    setNote(block.override_note || "");
  }, [block?.block_id, block?.translated_tagged_text, block?.translated_text]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!block) {
    return (
      <aside className="wb-inspector">
        <div className="inspector-header">
          <span>段落精修面板</span>
        </div>
        <div className="empty-state">
          <Sparkles size={22} color="#2f54eb" />
          <div style={{ fontWeight: 600 }}>点击左侧任意段落</div>
          <div>查看原文、内联标签、命中术语与质量检查，手动精修并触发单页快速局部回写 PDF。</div>
        </div>
      </aside>
    );
  }

  async function handleSave(): Promise<void> {
    if (!block) return;
    setBusy(true);
    try {
      const wb = await onSaveEdit(block.block_id, {
        translated_text: draftText,
        is_tagged: block.has_inline_tags,
        user_locked: lockOnSave,
        note,
        rerender: true,
      });
      setLastWriteback(wb);
    } finally {
      setBusy(false);
    }
  }

  async function handleRetranslate(): Promise<void> {
    if (!block) return;
    setBusy(true);
    try {
      const wb = await onRetranslate(block.block_id, {
        model: customModel.trim() || null,
        instruction,
        lock_after: lockAfterRetranslate,
        rerender: true,
      });
      setLastWriteback(wb);
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside className="wb-inspector">
      <div className="inspector-header">
        <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
          <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{block.block_id}</span>
          <span className="chip">{block.block_type}</span>
          {block.user_locked && (
            <span className="chip chip-completed">
              <Lock size={10} /> 已锁定
            </span>
          )}
        </div>
        <button className="btn btn-icon" onClick={onClose} title="收起面板">
          <X size={14} />
        </button>
      </div>

      <div className="inspector-body">
        {block.section_path && (
          <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
            章节路径：{block.section_path}
          </div>
        )}

        <div className="inspector-section">
          <div className="inspector-label">
            <span>原文 (Source)</span>
            {block.page_indices.length > 0 && (
              <span>页码: P.{block.page_indices.map((p) => p + 1).join(", ")}</span>
            )}
          </div>
          <div className="source-box">{block.source_text}</div>
          {block.has_inline_tags && (
            <details>
              <summary style={{ cursor: "pointer", fontSize: 11.5, color: "var(--text-muted)" }}>
                查看原文内联语义标签 (Inline Tags)
              </summary>
              <div className="code-snippet" style={{ marginTop: 4 }}>
                {block.source_tagged_text}
              </div>
            </details>
          )}
        </div>

        {block.matched_glossary.length > 0 && (
          <div className="inspector-section">
            <div className="inspector-label">
              <span>命中术语 ({block.matched_glossary.length})</span>
            </div>
            <div className="term-pill-list">
              {block.matched_glossary.map((g, idx) => (
                <span key={`${g.source_term}_${idx}`} className="term-pill" title={g.note || ""}>
                  {g.source_term} → {g.target_term}
                </span>
              ))}
            </div>
          </div>
        )}

        {(block.vlm_latex || (block.vlm_figure_annotations && block.vlm_figure_annotations.length > 0) || block.vlm_figure_summary) && (
          <div className="inspector-section">
            <div className="inspector-label">
              <span>VLM 视觉增强解析结果</span>
              <span className="chip chip-completed">VLM</span>
            </div>
            {block.vlm_latex && (
              <div className="code-snippet" style={{ marginBottom: 4 }}>
                {block.vlm_latex}
              </div>
            )}
            {block.vlm_description && (
              <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 4 }}>
                {block.vlm_description}
              </div>
            )}
            {block.vlm_figure_summary && (
              <div style={{ fontSize: 12, color: "var(--text)", marginBottom: 4 }}>
                {block.vlm_figure_summary}
              </div>
            )}
            {block.vlm_figure_annotations && block.vlm_figure_annotations.length > 0 && (
              <div className="term-pill-list">
                {block.vlm_figure_annotations.map((a, idx) => (
                  <span key={`${a.source}_${idx}`} className="term-pill">
                    {a.source} → {a.translated}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}

        {block.qa_report && (
          <div className="inspector-section">
            <div className="inspector-label">
              <span>质量检测 (QA Score: {Math.round(block.qa_report.score * 100)}%)</span>
              {block.qa_report.passed ? (
                <span style={{ color: "var(--emerald)", display: "inline-flex", gap: 4 }}>
                  <CheckCircle2 size={12} /> 通过
                </span>
              ) : (
                <span style={{ color: "var(--rose)", display: "inline-flex", gap: 4 }}>
                  <AlertCircle size={12} /> 异常
                </span>
              )}
            </div>
            {block.qa_report.issues.length > 0 && (
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {block.qa_report.issues.map((iss, idx) => (
                  <div key={`${iss.code}_${idx}`} className={`qa-issue-item ${iss.severity}`}>
                    <strong>[{iss.code}]</strong> {iss.message}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="inspector-section">
          <div className="inspector-label">
            <span>人工精修译文 {block.has_inline_tags ? "(支持保留内联标签)" : ""}</span>
          </div>
          <textarea
            className="field-textarea"
            rows={6}
            value={draftText}
            onChange={(e) => setDraftText(e.target.value)}
            disabled={busy}
          />
          <input
            className="field-input"
            placeholder="修改备注 (可选)"
            value={note}
            onChange={(e) => setNote(e.target.value)}
            disabled={busy}
          />
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <input
                type="checkbox"
                checked={lockOnSave}
                onChange={(e) => setLockOnSave(e.target.checked)}
              />
              锁定此段 (重译/重排永久保留)
            </label>
            {block.user_locked && (
              <button
                className="btn btn-sm"
                onClick={() => void onUnlock(block.block_id)}
                disabled={busy}
              >
                <Unlock size={12} />
                解锁
              </button>
            )}
          </div>
          <button
            className="btn btn-primary"
            onClick={() => void handleSave()}
            disabled={busy || !draftText.trim()}
          >
            <Save size={14} />
            {busy ? "局部回写中..." : "保存并局部回写 PDF"}
          </button>
        </div>

        <hr style={{ border: "none", borderTop: "1px solid var(--border)", margin: "2px 0" }} />

        <div className="inspector-section">
          <div className="inspector-label">
            <span>换模型 / 加指令一键重译</span>
          </div>
          <input
            className="field-input"
            placeholder={`指定模型 (留空使用默认: ${defaultModel})`}
            value={customModel}
            onChange={(e) => setCustomModel(e.target.value)}
            disabled={busy}
          />
          <input
            className="field-input"
            placeholder="附加指令，如：更贴近顶会学术书面语，保留英文缩写"
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            disabled={busy}
          />
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
            <input
              type="checkbox"
              checked={lockAfterRetranslate}
              onChange={(e) => setLockAfterRetranslate(e.target.checked)}
            />
            重译完成后自动锁定此段
          </label>
          <button className="btn" onClick={() => void handleRetranslate()} disabled={busy}>
            <RefreshCw size={14} />
            {busy ? "重译并回写中..." : "一键重译并局部回写"}
          </button>
        </div>

        {lastWriteback && (
          <div
            style={{
              background: "var(--emerald-soft)",
              border: "1px solid #b8e8d3",
              borderRadius: "var(--radius-sm)",
              padding: "8px 10px",
              fontSize: 12,
              color: "#0b6e49",
            }}
          >
            局部回写完成 (v{lastWriteback.artifact_version} · {lastWriteback.render_time_ms} ms)
            {lastWriteback.pages_rerendered.length > 0 && (
              <div>
                仅重绘受影响页码：P.{lastWriteback.pages_rerendered.map((p) => p + 1).join(", ")}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
