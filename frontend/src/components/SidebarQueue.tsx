import React, { useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  FileUp,
  Link2,
  Pause,
  Play,
  Square,
  Trash2,
  BookOpenCheck,
} from "lucide-react";
import type { BilingualLayout, JobItem, LanguageOption } from "../types";
import type { SubmitOptions } from "../api";

interface SidebarQueueProps {
  jobs: JobItem[];
  selectedJobId: string | null;
  languages: LanguageOption[];
  defaultSourceLang: string;
  defaultTargetLang: string;
  defaultPauseGlossary?: boolean;
  defaultEnableCritic?: boolean;
  defaultEnableVlm?: boolean;
  onSelectJob: (jobId: string) => void;
  onUploadFile: (file: File, opts: SubmitOptions) => Promise<void>;
  onSubmitArxiv: (ref: string, opts: SubmitOptions) => Promise<void>;
  onPauseJob: (jobId: string) => Promise<void>;
  onResumeJob: (jobId: string) => Promise<void>;
  onCancelJob: (jobId: string) => Promise<void>;
  onDeleteJob: (jobId: string) => Promise<void>;
  onOpenGlossaryReview: (jobId: string) => void;
}

const STATUS_LABEL: Record<string, { text: string; cls: string }> = {
  queued: { text: "排队中", cls: "chip chip-queued" },
  running: { text: "执行中", cls: "chip chip-running" },
  awaiting_glossary_review: { text: "待审术语", cls: "chip chip-review" },
  paused: { text: "已暂停", cls: "chip chip-paused" },
  completed: { text: "已完成", cls: "chip chip-completed" },
  failed: { text: "失败", cls: "chip chip-failed" },
  cancelled: { text: "已取消", cls: "chip chip-cancelled" },
};

const STAGE_LABEL: Record<string, string> = {
  init: "准备",
  profile: "画像",
  glossary: "术语",
  translate: "翻译",
  critic: "润色",
  done: "完成",
};

export const SidebarQueue: React.FC<SidebarQueueProps> = ({
  jobs,
  selectedJobId,
  languages,
  defaultSourceLang,
  defaultTargetLang,
  defaultPauseGlossary = false,
  defaultEnableCritic = false,
  defaultEnableVlm = false,
  onSelectJob,
  onUploadFile,
  onSubmitArxiv,
  onPauseJob,
  onResumeJob,
  onCancelJob,
  onDeleteJob,
  onOpenGlossaryReview,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [arxivInput, setArxivInput] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [sourceLang, setSourceLang] = useState(defaultSourceLang || "auto");
  const [targetLang, setTargetLang] = useState(defaultTargetLang || "zh");
  const [domain, setDomain] = useState("auto");
  const [bilingualLayout, setBilingualLayout] = useState<BilingualLayout>("side_by_side");
  const [pauseGlossary, setPauseGlossary] = useState(defaultPauseGlossary);
  const [enableCritic, setEnableCritic] = useState(defaultEnableCritic);
  const [enableVlm, setEnableVlm] = useState(defaultEnableVlm);
  const userTouchedRef = useRef({
    sourceLang: false,
    targetLang: false,
    pauseGlossary: false,
    enableCritic: false,
    enableVlm: false,
  });

  useEffect(() => {
    if (!userTouchedRef.current.sourceLang && defaultSourceLang) {
      setSourceLang(defaultSourceLang);
    }
  }, [defaultSourceLang]);

  useEffect(() => {
    if (!userTouchedRef.current.targetLang && defaultTargetLang) {
      setTargetLang(defaultTargetLang);
    }
  }, [defaultTargetLang]);

  useEffect(() => {
    if (!userTouchedRef.current.pauseGlossary) {
      setPauseGlossary(defaultPauseGlossary);
    }
  }, [defaultPauseGlossary]);

  useEffect(() => {
    if (!userTouchedRef.current.enableCritic) {
      setEnableCritic(defaultEnableCritic);
    }
  }, [defaultEnableCritic]);

  useEffect(() => {
    if (!userTouchedRef.current.enableVlm) {
      setEnableVlm(defaultEnableVlm);
    }
  }, [defaultEnableVlm]);

  const currentOpts: SubmitOptions = {
    source_lang: sourceLang,
    target_lang: targetLang,
    domain,
    pause_for_glossary_review: pauseGlossary,
    enable_critic: enableCritic,
    enable_vlm: enableVlm,
    bilingual_layout: bilingualLayout,
  };

  async function handleFiles(files: FileList | null): Promise<void> {
    if (!files || files.length === 0) return;
    setSubmitting(true);
    try {
      for (const file of Array.from(files)) {
        await onUploadFile(file, currentOpts);
      }
    } finally {
      setSubmitting(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleArxivSubmit(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    if (!arxivInput.trim()) return;
    setSubmitting(true);
    try {
      await onSubmitArxiv(arxivInput.trim(), currentOpts);
      setArxivInput("");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <aside className="wb-sidebar">
      <div className="sidebar-ingest">
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void handleFiles(e.dataTransfer.files);
          }}
        >
          <FileUp size={18} color="#2f54eb" />
          <div className="dropzone-title">拖入论文或点击导入</div>
          <div className="dropzone-sub">
            PDF / .tex / .tar.gz / .zip / DOCX / PPTX / EPUB / MD / SRT
          </div>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            hidden
            accept=".pdf,.tex,.gz,.tgz,.zip,.docx,.pptx,.epub,.md,.markdown,.html,.htm,.srt"
            onChange={(e) => void handleFiles(e.target.files)}
          />
        </div>

        <form className="arxiv-row" onSubmit={(e) => void handleArxivSubmit(e)}>
          <input
            className="field-input"
            placeholder="输入 arXiv ID 或链接 (如 2305.12345)"
            value={arxivInput}
            onChange={(e) => setArxivInput(e.target.value)}
            disabled={submitting}
          />
          <button
            className="btn btn-primary btn-sm"
            type="submit"
            disabled={submitting || !arxivInput.trim()}
            title="拉取 arXiv LaTeX 源码并编译翻译"
          >
            <Link2 size={13} />
            arXiv
          </button>
        </form>

        <div className="ingest-options">
          <select
            className="field-select"
            value={sourceLang}
            onChange={(e) => {
              userTouchedRef.current.sourceLang = true;
              setSourceLang(e.target.value);
            }}
            title="源语言"
          >
            <option value="auto">源语言: 自动检测</option>
            {languages.map((lg) => (
              <option key={lg.code} value={lg.code}>
                源: {lg.native_name} ({lg.code})
              </option>
            ))}
          </select>

          <select
            className="field-select"
            value={targetLang}
            onChange={(e) => {
              userTouchedRef.current.targetLang = true;
              setTargetLang(e.target.value);
            }}
            title="目标语言"
          >
            {languages.map((lg) => (
              <option key={lg.code} value={lg.code}>
                译: {lg.native_name} ({lg.code})
              </option>
            ))}
          </select>

          <select
            className="field-select"
            value={domain}
            onChange={(e) => setDomain(e.target.value)}
            title="学科领域"
          >
            <option value="auto">领域: 自动识别</option>
            <option value="computer_science">计算机 / AI</option>
            <option value="physics">物理 / 数学</option>
            <option value="biomedicine">生物医学</option>
            <option value="general">通用学术</option>
          </select>

          <select
            className="field-select"
            value={bilingualLayout}
            onChange={(e) => setBilingualLayout(e.target.value as BilingualLayout)}
            title="双语对照版式"
          >
            <option value="side_by_side">对照: 左右并排</option>
            <option value="interleaved">对照: 前后交替页</option>
            <option value="top_bottom">对照: 上下对照</option>
          </select>

          <div className="checkbox-row">
            <label>
              <input
                type="checkbox"
                checked={pauseGlossary}
                onChange={(e) => {
                  userTouchedRef.current.pauseGlossary = true;
                  setPauseGlossary(e.target.checked);
                }}
              />
              先审术语再开译
            </label>
            <label>
              <input
                type="checkbox"
                checked={enableCritic}
                onChange={(e) => {
                  userTouchedRef.current.enableCritic = true;
                  setEnableCritic(e.target.checked);
                }}
              />
              二遍 Critic
            </label>
            <label title="对 PDF 复杂表格、扫描公式与图内文字启用高 DPI 视觉模型增强">
              <input
                type="checkbox"
                checked={enableVlm}
                onChange={(e) => {
                  userTouchedRef.current.enableVlm = true;
                  setEnableVlm(e.target.checked);
                }}
              />
              VLM 视觉增强
            </label>
          </div>
        </div>
      </div>

      <div className="queue-header">
        <span>任务队列 ({jobs.length})</span>
        <span>SQLite 持久化</span>
      </div>

      <div className="queue-list">
        {jobs.length === 0 ? (
          <div style={{ padding: "24px 12px", textAlign: "center", color: "var(--text-muted)" }}>
            暂无翻译任务，请拖入论文或输入 arXiv ID。
          </div>
        ) : (
          jobs.map((job) => {
            const st = STATUS_LABEL[job.status] ?? { text: job.status, cls: "chip" };
            const pct =
              job.total_blocks > 0
                ? Math.min(100, Math.round((job.completed_blocks / job.total_blocks) * 100))
                : job.status === "completed"
                  ? 100
                  : 0;
            const isSelected = job.job_id === selectedJobId;
            return (
              <div
                key={job.job_id}
                className={`job-card ${isSelected ? "selected" : ""}`}
                onClick={() => onSelectJob(job.job_id)}
              >
                <div className="job-card-top">
                  <div className="job-title" title={job.title || job.source_name || job.job_id}>
                    {job.title || job.source_name || job.job_id}
                  </div>
                  <span className={st.cls}>{st.text}</span>
                </div>

                <div className="job-meta">
                  <span>{(job.track || "pdf").toUpperCase()}</span>
                  <span>
                    {job.source_lang} → {job.target_lang}
                  </span>
                  <span>阶段: {STAGE_LABEL[job.current_stage] ?? job.current_stage}</span>
                  {job.total_blocks > 0 && (
                    <span>
                      {job.completed_blocks}/{job.total_blocks}
                    </span>
                  )}
                </div>

                <div className="progress-track">
                  <div
                    className={`progress-fill ${
                      job.status === "completed"
                        ? "completed"
                        : job.status === "failed"
                          ? "failed"
                          : ""
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>

                {job.error_message && (
                  <div
                    style={{
                      marginTop: 5,
                      fontSize: 11,
                      color: "var(--rose)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                    title={job.error_message}
                  >
                    {job.error_message}
                  </div>
                )}

                <div className="job-actions" onClick={(e) => e.stopPropagation()}>
                  {job.status === "awaiting_glossary_review" && (
                    <button
                      className="btn btn-emerald btn-sm"
                      onClick={() => onOpenGlossaryReview(job.job_id)}
                    >
                      <BookOpenCheck size={12} />
                      审核术语并开译
                    </button>
                  )}
                  {(job.status === "running" || job.status === "queued") && (
                    <>
                      <button
                        className="btn btn-sm"
                        onClick={() => void onPauseJob(job.job_id)}
                        title="暂停"
                      >
                        <Pause size={12} />
                      </button>
                      <button
                        className="btn btn-sm btn-danger"
                        onClick={() => void onCancelJob(job.job_id)}
                        title="立即取消"
                      >
                        <Square size={12} />
                      </button>
                    </>
                  )}
                  {(job.status === "paused" ||
                    job.status === "failed" ||
                    job.status === "cancelled") && (
                    <button
                      className="btn btn-sm btn-primary"
                      onClick={() => void onResumeJob(job.job_id)}
                      title="恢复/重试"
                    >
                      <Play size={12} />
                      恢复
                    </button>
                  )}
                  {job.status === "completed" && (
                    <span
                      style={{
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 4,
                        fontSize: 11,
                        color: "var(--emerald)",
                      }}
                    >
                      <CheckCircle2 size={12} />
                      v{job.artifact_version ?? 1}
                    </span>
                  )}
                  <button
                    className="btn btn-sm"
                    style={{ marginLeft: "auto" }}
                    onClick={() => void onDeleteJob(job.job_id)}
                    title="删除任务"
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
