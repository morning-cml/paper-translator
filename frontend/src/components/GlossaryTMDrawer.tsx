import React, { useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Database,
  Download,
  Lock,
  Plus,
  Search,
  Trash2,
  Unlock,
  Upload,
  X,
} from "lucide-react";
import {
  authHeaders,
  deleteGlossaryTerm,
  deleteTMEntry,
  fetchGlossary,
  importGlossaryCsv,
  importLegacyGlossary,
  searchTM,
  updateGlossaryTerm,
  upsertGlossaryTerm,
} from "../api";
import type { GlossaryEntry, JobItem, LanguageOption, TMMatchItem } from "../types";
import { getJobDisplayInfo } from "../utils/jobDisplay";

interface GlossaryTMDrawerProps {
  open: boolean;
  activeJob: JobItem | null;
  languages: LanguageOption[];
  onClose: () => void;
  onApproveGlossary: (jobId: string) => Promise<void>;
  onToast: (msg: string) => void;
}

export const GlossaryTMDrawer: React.FC<GlossaryTMDrawerProps> = ({
  open,
  activeJob,
  languages,
  onClose,
  onApproveGlossary,
  onToast,
}) => {
  const [tab, setTab] = useState<"glossary" | "tm">("glossary");
  const [sourceLang, setSourceLang] = useState("en");
  const [targetLang, setTargetLang] = useState("zh");
  const [domain, setDomain] = useState("all");
  const [docOnly, setDocOnly] = useState(false);
  const [query, setQuery] = useState("");
  const [entries, setEntries] = useState<GlossaryEntry[]>([]);
  const [loading, setLoading] = useState(false);

  // Add term form
  const [newSrc, setNewSrc] = useState("");
  const [newTgt, setNewTgt] = useState("");
  const [newNote, setNewNote] = useState("");
  const [newScopeDoc, setNewScopeDoc] = useState(true);

  // TM tab state
  const [tmQuery, setTmQuery] = useState("");
  const [tmMatches, setTmMatches] = useState<TMMatchItem[]>([]);
  const csvInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    if (activeJob) {
      if (activeJob.source_lang && activeJob.source_lang !== "auto") {
        setSourceLang(activeJob.source_lang);
      }
      if (activeJob.target_lang) {
        setTargetLang(activeJob.target_lang);
      }
      if (activeJob.status === "awaiting_glossary_review") {
        setTab("glossary");
        setDocOnly(true);
      }
    }
  }, [open, activeJob?.job_id, activeJob?.status]); // eslint-disable-line react-hooks/exhaustive-deps

  async function loadGlossaryList(): Promise<void> {
    setLoading(true);
    try {
      const list = await fetchGlossary({
        source_lang: sourceLang,
        target_lang: targetLang,
        domain: domain === "all" ? undefined : domain,
        doc_id: activeJob?.doc_id,
        include_global: !docOnly,
        q: query || undefined,
      });
      setEntries(list);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "加载术语库失败");
    } finally {
      setLoading(false);
    }
  }

  async function loadTMSearch(): Promise<void> {
    setLoading(true);
    try {
      const matches = await searchTM({
        q: tmQuery,
        source_lang: sourceLang,
        target_lang: targetLang,
        min_similarity: 0.2,
        limit: 30,
      });
      setTmMatches(matches);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "搜索翻译记忆失败");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (!open) return;
    if (tab === "glossary") {
      void loadGlossaryList();
    } else {
      void loadTMSearch();
    }
  }, [open, tab, sourceLang, targetLang, domain, docOnly]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (ev: KeyboardEvent): void => {
      if (ev.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  async function handleAddTerm(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    if (!newSrc.trim() || !newTgt.trim()) return;
    try {
      await upsertGlossaryTerm({
        source_term: newSrc.trim(),
        target_term: newTgt.trim(),
        source_lang: sourceLang === "auto" ? "en" : sourceLang,
        target_lang: targetLang,
        domain: domain === "all" ? activeJob?.domain || "general" : domain,
        scope: newScopeDoc && activeJob?.doc_id ? "document" : "global",
        doc_id: newScopeDoc && activeJob?.doc_id ? activeJob.doc_id : "",
        note: newNote.trim(),
        user_locked: true,
      });
      setNewSrc("");
      setNewTgt("");
      setNewNote("");
      onToast("术语已添加并锁定");
      await loadGlossaryList();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "添加术语失败");
    }
  }

  async function handleImportCsv(files: FileList | null): Promise<void> {
    if (!files || !files[0]) return;
    try {
      const rep = await importGlossaryCsv(files[0], {
        source_lang: sourceLang === "auto" ? "en" : sourceLang,
        target_lang: targetLang,
        domain: domain === "all" ? "general" : domain,
      });
      onToast(`CSV 导入完成：新增 ${rep.inserted}，更新 ${rep.updated}，去重 ${rep.skipped_duplicates}`);
      await loadGlossaryList();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "CSV 导入失败");
    } finally {
      if (csvInputRef.current) csvInputRef.current.value = "";
    }
  }

  async function handleImportLegacy(): Promise<void> {
    try {
      const rep = await importLegacyGlossary({
        source_lang: "en",
        target_lang: "zh",
        domain: "computer_science",
      });
      onToast(`内置 CS 术语库导入完成：新增 ${rep.inserted}，去重 ${rep.skipped_duplicates}`);
      setSourceLang("en");
      setTargetLang("zh");
      await loadGlossaryList();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "导入内置术语库失败");
    }
  }

  async function handleExportCsv(): Promise<void> {
    const qs = new URLSearchParams({
      source_lang: sourceLang === "auto" ? "en" : sourceLang,
      target_lang: targetLang,
      include_global: String(!docOnly),
    });
    if (domain !== "all") qs.set("domain", domain);
    if (activeJob?.doc_id) qs.set("doc_id", activeJob.doc_id);
    const resp = await fetch(`/api/glossary/export-csv?${qs.toString()}`, {
      headers: authHeaders(),
      credentials: "same-origin",
    });
    if (!resp.ok) {
      onToast("导出 CSV 失败");
      return;
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `glossary_${sourceLang}_${targetLang}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const awaitingReview = activeJob?.status === "awaiting_glossary_review";

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" data-modal="glossary" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Database size={16} color="#2f54eb" />
            <strong>术语库 & 翻译记忆库 (SQLite FTS5)</strong>
            <div className="segmented">
              <button
                className={tab === "glossary" ? "active" : ""}
                onClick={() => setTab("glossary")}
              >
                术语库 ({entries.length})
              </button>
              <button className={tab === "tm" ? "active" : ""} onClick={() => setTab("tm")}>
                翻译记忆检索 (TM)
              </button>
            </div>
          </div>
          <button className="btn btn-icon" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="modal-body">
          {awaitingReview && activeJob && (
            <div className="banner-review">
              <div>
                <strong>先审后译 · 术语表待确认</strong>
                <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
                  任务「{getJobDisplayInfo(activeJob).compactLabel}」已提取全文术语。您可以在下方增删、修改或锁定术语，确认后立即开始正文翻译。
                </div>
              </div>
              <button
                className="btn btn-emerald"
                onClick={async () => {
                  await onApproveGlossary(activeJob.job_id);
                  onClose();
                }}
              >
                <CheckCircle2 size={15} />
                批准术语并开始翻译
              </button>
            </div>
          )}

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <select
              className="field-select"
              style={{ width: 120 }}
              value={sourceLang}
              onChange={(e) => setSourceLang(e.target.value)}
            >
              <option value="auto">源: 全部</option>
              {languages.map((l) => (
                <option key={l.code} value={l.code}>
                  源: {l.code}
                </option>
              ))}
            </select>
            <select
              className="field-select"
              style={{ width: 120 }}
              value={targetLang}
              onChange={(e) => setTargetLang(e.target.value)}
            >
              {languages.map((l) => (
                <option key={l.code} value={l.code}>
                  译: {l.code}
                </option>
              ))}
            </select>
            <select
              className="field-select"
              style={{ width: 130 }}
              value={domain}
              onChange={(e) => setDomain(e.target.value)}
            >
              <option value="all">领域: 全部</option>
              <option value="computer_science">computer_science</option>
              <option value="physics">physics</option>
              <option value="biomedicine">biomedicine</option>
              <option value="general">general</option>
            </select>

            {tab === "glossary" ? (
              <>
                <input
                  className="field-input"
                  style={{ flex: 1, minWidth: 160 }}
                  placeholder="搜索源术语 / 译文 / 备注..."
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && void loadGlossaryList()}
                />
                <button className="btn btn-sm" onClick={() => void loadGlossaryList()}>
                  <Search size={13} /> 筛选
                </button>
                {activeJob?.doc_id && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                    <input
                      type="checkbox"
                      checked={docOnly}
                      onChange={(e) => setDocOnly(e.target.checked)}
                    />
                    仅看当前论文
                  </label>
                )}
                <button className="btn btn-sm" onClick={() => csvInputRef.current?.click()}>
                  <Upload size={13} /> 导入 CSV
                </button>
                <input
                  ref={csvInputRef}
                  type="file"
                  accept=".csv"
                  hidden
                  onChange={(e) => void handleImportCsv(e.target.files)}
                />
                <button className="btn btn-sm" onClick={() => void handleImportLegacy()}>
                  导入 CS 词库
                </button>
                <button className="btn btn-sm" onClick={() => void handleExportCsv()}>
                  <Download size={13} /> 导出 CSV
                </button>
              </>
            ) : (
              <>
                <input
                  className="field-input"
                  style={{ flex: 1, minWidth: 220 }}
                  placeholder="输入英文/中文句子进行 FTS5 模糊记忆检索..."
                  value={tmQuery}
                  onChange={(e) => setTmQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && void loadTMSearch()}
                />
                <button className="btn btn-primary btn-sm" onClick={() => void loadTMSearch()}>
                  <Search size={13} /> 检索 TM
                </button>
              </>
            )}
          </div>

          {tab === "glossary" && (
            <>
              <form
                onSubmit={(e) => void handleAddTerm(e)}
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr 1fr auto auto",
                  gap: 6,
                  alignItems: "center",
                  background: "var(--bg)",
                  padding: 10,
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--border)",
                }}
              >
                <input
                  className="field-input"
                  placeholder="源术语 (如 productive failure)"
                  value={newSrc}
                  onChange={(e) => setNewSrc(e.target.value)}
                />
                <input
                  className="field-input"
                  placeholder="目标译文 (如 生产性失败)"
                  value={newTgt}
                  onChange={(e) => setNewTgt(e.target.value)}
                />
                <input
                  className="field-input"
                  placeholder="备注 (可选)"
                  value={newNote}
                  onChange={(e) => setNewNote(e.target.value)}
                />
                {activeJob?.doc_id ? (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 12 }}>
                    <input
                      type="checkbox"
                      checked={newScopeDoc}
                      onChange={(e) => setNewScopeDoc(e.target.checked)}
                    />
                    当前论文
                  </label>
                ) : (
                  <span />
                )}
                <button className="btn btn-primary btn-sm" type="submit">
                  <Plus size={13} /> 添加
                </button>
              </form>

              <table className="data-table">
                <thead>
                  <tr>
                    <th>源术语</th>
                    <th>译文</th>
                    <th>范围 / 领域</th>
                    <th>来源</th>
                    <th>备注</th>
                    <th style={{ width: 96 }}>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {loading ? (
                    <tr>
                      <td colSpan={6} style={{ textAlign: "center", padding: 20 }}>
                        加载中...
                      </td>
                    </tr>
                  ) : entries.length === 0 ? (
                    <tr>
                      <td colSpan={6} style={{ textAlign: "center", padding: 20, color: "var(--text-muted)" }}>
                        当前语言方向暂无术语。支持手动添加、导入 CSV 或点击“导入 CS 词库”。
                      </td>
                    </tr>
                  ) : (
                    entries.map((entry) => (
                      <tr key={entry.entry_id ?? entry.source_norm}>
                        <td style={{ fontWeight: 600 }}>{entry.source_term}</td>
                        <td>
                          <input
                            key={`${entry.entry_id ?? entry.source_norm}:${entry.target_term}`}
                            className="field-input"
                            defaultValue={entry.target_term}
                            onBlur={(e) => {
                              const next = e.target.value.trim();
                              if (next && next !== entry.target_term && entry.entry_id != null) {
                                void updateGlossaryTerm(entry.entry_id, {
                                  target_term: next,
                                  user_locked: true,
                                }).then(() => {
                                  onToast(`已更新术语「${entry.source_term}」`);
                                  void loadGlossaryList();
                                });
                              }
                            }}
                          />
                        </td>
                        <td>
                          <span className="chip">{entry.scope}</span> {entry.domain}
                        </td>
                        <td>{entry.source_kind}</td>
                        <td>{entry.note}</td>
                        <td>
                          <div style={{ display: "flex", gap: 4 }}>
                            {entry.entry_id != null && (
                              <>
                                <button
                                  className="btn btn-icon"
                                  title={entry.user_locked ? "已锁定 (点击解锁)" : "点击锁定"}
                                  onClick={() =>
                                    void updateGlossaryTerm(entry.entry_id!, {
                                      user_locked: !entry.user_locked,
                                    }).then(() => loadGlossaryList())
                                  }
                                >
                                  {entry.user_locked ? (
                                    <Lock size={13} color="#0f9d68" />
                                  ) : (
                                    <Unlock size={13} />
                                  )}
                                </button>
                                <button
                                  className="btn btn-icon"
                                  title="删除术语"
                                  onClick={() =>
                                    void deleteGlossaryTerm(entry.entry_id!).then(() =>
                                      loadGlossaryList()
                                    )
                                  }
                                >
                                  <Trash2 size={13} color="#d93848" />
                                </button>
                              </>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </>
          )}

          {tab === "tm" && (
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ width: 70 }}>相似度</th>
                  <th>原文</th>
                  <th>历史译文</th>
                  <th style={{ width: 130 }}>模型 / 命中</th>
                  <th style={{ width: 54 }}>删除</th>
                </tr>
              </thead>
              <tbody>
                {loading ? (
                  <tr>
                    <td colSpan={5} style={{ textAlign: "center", padding: 20 }}>
                      检索中...
                    </td>
                  </tr>
                ) : tmMatches.length === 0 ? (
                  <tr>
                    <td colSpan={5} style={{ textAlign: "center", padding: 20, color: "var(--text-muted)" }}>
                      未检索到匹配的翻译记忆记录。
                    </td>
                  </tr>
                ) : (
                  tmMatches.map((m) => (
                    <tr key={m.entry.cache_key}>
                      <td>
                        <span className="chip chip-completed">
                          {Math.round(m.similarity * 100)}%
                        </span>
                      </td>
                      <td>{m.entry.source_plain}</td>
                      <td>{m.entry.target_plain}</td>
                      <td style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                        <div>{m.entry.model}</div>
                        <div>命中 {m.entry.hit_count} 次</div>
                      </td>
                      <td>
                        <button
                          className="btn btn-icon"
                          onClick={() =>
                            void deleteTMEntry(m.entry.cache_key).then(() => loadTMSearch())
                          }
                          title="作废此条缓存"
                        >
                          <Trash2 size={13} color="#d93848" />
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};
