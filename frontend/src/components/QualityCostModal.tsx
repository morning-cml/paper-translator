import React, { useEffect, useState } from "react";
import { Activity, RefreshCw, X } from "lucide-react";
import { fetchLedgerSummary } from "../api";
import type { JobItem, TokenLedgerEntry, TokenUsageSummary } from "../types";
import { getJobDisplayInfo } from "../utils/jobDisplay";

interface QualityCostModalProps {
  open: boolean;
  activeJob: JobItem | null;
  onClose: () => void;
  onRetryFailed: (jobId: string) => Promise<void>;
}

function currencySymbol(currency?: string): string {
  const code = (currency || "USD").toUpperCase();
  if (code === "CNY" || code === "RMB") return "¥";
  if (code === "EUR") return "€";
  if (code === "USD") return "$";
  return `${code} `;
}

export const QualityCostModal: React.FC<QualityCostModalProps> = ({
  open,
  activeJob,
  onClose,
  onRetryFailed,
}) => {
  const [scope, setScope] = useState<"job" | "all">(() => (activeJob ? "job" : "all"));
  const [summary, setSummary] = useState<TokenUsageSummary | null>(null);
  const [entries, setEntries] = useState<TokenLedgerEntry[]>([]);
  const [retrying, setRetrying] = useState(false);

  useEffect(() => {
    if (!activeJob && scope === "job") {
      setScope("all");
    }
  }, [activeJob, scope]);

  useEffect(() => {
    if (!open) return;
    const jid = scope === "job" && activeJob ? activeJob.job_id : undefined;
    void fetchLedgerSummary(jid).then((res) => {
      setSummary(res.summary);
      setEntries(res.recent_entries);
    });
  }, [open, scope, activeJob?.job_id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (ev: KeyboardEvent): void => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const qa = activeJob?.qa_summary;
  const failedCount = activeJob?.failed_block_ids?.length ?? activeJob?.failed_blocks ?? 0;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" data-modal="quality" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Activity size={16} color="#2f54eb" />
            <strong>质量看板 & Token / 费用台账</strong>
            <div className="segmented">
              <button
                className={scope === "job" ? "active" : ""}
                onClick={() => setScope("job")}
                disabled={!activeJob}
              >
                当前任务
              </button>
              <button className={scope === "all" ? "active" : ""} onClick={() => setScope("all")}>
                全局累计
              </button>
            </div>
          </div>
          <button className="btn btn-icon" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="modal-body">
          {activeJob && qa && (
            <div
              style={{
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-md)",
                padding: 12,
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 12,
                background: "var(--bg)",
              }}
            >
              <div>
                <strong>当前文档质量自检 ({getJobDisplayInfo(activeJob).compactLabel})</strong>
                <div style={{ marginTop: 4, fontSize: 12, color: "var(--text-secondary)" }}>
                  可译段 {qa.total_translatable} · 已译 {qa.translated_blocks} · 通过{" "}
                  {qa.passed_blocks} ({Math.round(qa.pass_rate * 100)}%) · 告警 {qa.warning_blocks} ·
                  异常/失败 {qa.error_blocks} · 人工锁定 {qa.locked_blocks}
                </div>
              </div>
              <button
                className="btn btn-primary btn-sm"
                disabled={retrying || failedCount === 0}
                onClick={async () => {
                  setRetrying(true);
                  try {
                    await onRetryFailed(activeJob.job_id);
                  } finally {
                    setRetrying(false);
                  }
                }}
              >
                <RefreshCw size={13} />
                {retrying ? "补齐重译中..." : `一键补齐失败段 (${failedCount})`}
              </button>
            </div>
          )}

          {summary && (
            <div className="stat-grid">
              <div className="stat-card">
                <div className="stat-label">API 调用次数</div>
                <div className="stat-value">{summary.calls}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">总 Token 消耗</div>
                <div className="stat-value">{summary.total_tokens.toLocaleString()}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">输入 / 输出 Token</div>
                <div className="stat-value" style={{ fontSize: 15 }}>
                  {summary.prompt_tokens.toLocaleString()} /{" "}
                  {summary.completion_tokens.toLocaleString()}
                </div>
                {summary.cached_tokens > 0 && (
                  <div style={{ fontSize: 11, color: "var(--emerald)", marginTop: 2 }}>
                    缓存命中: {summary.cached_tokens.toLocaleString()}
                  </div>
                )}
              </div>
              <div className="stat-card">
                <div className="stat-label">估算费用 ({summary.currency})</div>
                <div className="stat-value">
                  {currencySymbol(summary.currency)}
                  {summary.total_cost.toFixed(4)}
                </div>
              </div>
            </div>
          )}

          {summary && Object.keys(summary.by_stage).length > 0 && (
            <div>
              <div className="inspector-label" style={{ marginBottom: 6 }}>
                按阶段汇总
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>阶段</th>
                    <th>调用</th>
                    <th>Prompt Tokens</th>
                    <th>Completion Tokens</th>
                    <th>费用</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(summary.by_stage).map(([st, info]) => (
                    <tr key={st}>
                      <td>{st}</td>
                      <td>{info.calls}</td>
                      <td>{info.prompt_tokens.toLocaleString()}</td>
                      <td>{info.completion_tokens.toLocaleString()}</td>
                      <td>
                        {currencySymbol(summary.currency)}
                        {info.cost.toFixed(5)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div>
            <div className="inspector-label" style={{ marginBottom: 6 }}>
              最近调用记录 ({entries.length})
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>阶段</th>
                  <th>模型</th>
                  <th>Tokens (In/Out)</th>
                  <th>耗时</th>
                  <th>费用</th>
                </tr>
              </thead>
              <tbody>
                {entries.length === 0 ? (
                  <tr>
                    <td colSpan={5} style={{ textAlign: "center", padding: 16, color: "var(--text-muted)" }}>
                      暂无 LLM 调用记录
                    </td>
                  </tr>
                ) : (
                  entries
                    .slice(-20)
                    .reverse()
                    .map((e, idx) => (
                      <tr key={e.ledger_id ?? idx}>
                        <td>{e.stage}</td>
                        <td>{e.model}</td>
                        <td>
                          {e.prompt_tokens} / {e.completion_tokens}
                        </td>
                        <td>{Math.round(e.latency_ms)} ms</td>
                        <td>
                          {currencySymbol(e.currency)}
                          {e.cost_usd.toFixed(5)}
                        </td>
                      </tr>
                    ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
