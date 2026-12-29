import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BookOpen,
  Download,
  FolderOpen,
  KeyRound,
  Settings,
} from "lucide-react";
import {
  approveGlossary,
  buildJobArtifact,
  cancelJob,
  checkAuthStatus,
  deleteJob,
  editJobBlock,
  exportJobArtifact,
  fetchConfig,
  fetchJobBlocks,
  fetchJobs,
  getWorkbenchToken,
  pauseJob,
  resumeJob,
  retranslateJobBlock,
  retryFailedBlocks,
  revealJobArtifact,
  saveConfig,
  submitArxivJob,
  subscribeEvents,
  unlockJobBlock,
  unlockWorkbench,
  uploadDocumentJob,
  type SubmitOptions,
} from "./api";
import { BlockInspector } from "./components/BlockInspector";
import { DualPaneViewer, type ViewerMode } from "./components/DualPaneViewer";
import { GlossaryTMDrawer } from "./components/GlossaryTMDrawer";
import { QualityCostModal } from "./components/QualityCostModal";
import { SettingsModal } from "./components/SettingsModal";
import { SidebarQueue } from "./components/SidebarQueue";
import type {
  AppConfigState,
  BilingualLayout,
  BlockInspectItem,
  JobItem,
  LanguageOption,
  PageMeta,
  PartialWritebackResult,
  ProviderPreset,
} from "./types";

const DEFAULT_LANGUAGES: LanguageOption[] = [
  { code: "zh", english_name: "Chinese (Simplified)", native_name: "简体中文" },
  { code: "en", english_name: "English", native_name: "English" },
  { code: "ja", english_name: "Japanese", native_name: "日本語" },
  { code: "ko", english_name: "Korean", native_name: "한국어" },
  { code: "fr", english_name: "French", native_name: "Français" },
  { code: "de", english_name: "German", native_name: "Deutsch" },
  { code: "ru", english_name: "Russian", native_name: "Русский" },
];

export const App: React.FC = () => {
  const [authenticated, setAuthenticated] = useState<boolean>(() => Boolean(getWorkbenchToken()));
  const [authChecked, setAuthChecked] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [unlockError, setUnlockError] = useState("");

  const [jobs, setJobs] = useState<JobItem[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const selectedJobIdRef = useRef<string | null>(null);
  selectedJobIdRef.current = selectedJobId;
  const [blocks, setBlocks] = useState<BlockInspectItem[]>([]);
  const [pages, setPages] = useState<PageMeta[]>([]);
  const [selectedBlockId, setSelectedBlockId] = useState<string | null>(null);
  const [showInspector, setShowInspector] = useState(true);
  const [viewerMode, setViewerMode] = useState<ViewerMode>("dual_pdf");
  const [buildingArtifactKind, setBuildingArtifactKind] = useState<string | null>(null);

  const [config, setConfig] = useState<AppConfigState | null>(null);
  const [providers, setProviders] = useState<Record<string, ProviderPreset>>({});
  const [languages, setLanguages] = useState<LanguageOption[]>(DEFAULT_LANGUAGES);

  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [qualityOpen, setQualityOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 3800);
    return () => clearTimeout(t);
  }, [toast]);

  const refreshJobs = useCallback(async () => {
    try {
      const list = await fetchJobs();
      setJobs(list);
      setSelectedJobId((prev) => {
        if (prev && list.some((j) => j.job_id === prev)) return prev;
        return list[0]?.job_id ?? null;
      });
    } catch {
      // ignore transient error
    }
  }, []);

  const refreshBlocks = useCallback(async (jobId: string) => {
    try {
      const res = await fetchJobBlocks(jobId);
      setBlocks(res.blocks);
      setPages(res.pages);
    } catch {
      setBlocks([]);
      setPages([]);
    }
  }, []);

  // Verify initial session / startup token
  useEffect(() => {
    let active = true;
    checkAuthStatus().then((ok) => {
      if (!active) return;
      setAuthenticated(ok);
      setAuthChecked(true);
    });
    return () => {
      active = false;
    };
  }, []);

  // Initial load + live SSE subscription when authenticated
  useEffect(() => {
    if (!authenticated) return;
    void fetchConfig()
      .then((res) => {
        setConfig(res.config);
        setProviders(res.providers);
        if (res.languages.length > 0) setLanguages(res.languages);
      })
      .catch(() => {});
    void refreshJobs();

    const unsub = subscribeEvents((ev) => {
      if (
        ev.event === "job_created" ||
        ev.event === "job_updated" ||
        ev.event === "job_progress" ||
        ev.event === "stage_changed" ||
        ev.event === "glossary_ready" ||
        ev.event === "render_completed" ||
        ev.event === "job_completed" ||
        ev.event === "job_failed" ||
        ev.event === "job_cancelled" ||
        ev.event === "block_updated"
      ) {
        void refreshJobs();
        if (
          ev.job_id &&
          ev.job_id === selectedJobIdRef.current &&
          (ev.event === "render_completed" ||
            ev.event === "job_completed" ||
            ev.event === "block_updated" ||
            ev.event === "glossary_ready")
        ) {
          void refreshBlocks(ev.job_id);
        }
        if (ev.event === "glossary_ready") {
          showToast("全文术语表已提取完毕，请审校后开译！");
        }
      }
    });
    return unsub;
  }, [authenticated, refreshJobs, refreshBlocks, showToast]);

  const activeJob = useMemo(
    () => jobs.find((j) => j.job_id === selectedJobId) ?? null,
    [jobs, selectedJobId]
  );

  // Load blocks whenever active job changes or finishes/updates artifact version
  useEffect(() => {
    if (!authenticated || !selectedJobId) {
      setBlocks([]);
      setPages([]);
      return;
    }
    void refreshBlocks(selectedJobId);
  }, [authenticated, selectedJobId, activeJob?.artifact_version, activeJob?.status, refreshBlocks]);

  const selectedBlock = useMemo(
    () => blocks.find((b) => b.block_id === selectedBlockId) ?? null,
    [blocks, selectedBlockId]
  );

  async function handleUnlock(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    setUnlockError("");
    const ok = await unlockWorkbench(tokenInput.trim());
    if (!ok) {
      setUnlockError("令牌校验失败，请检查启动终端输出的本地访问令牌。");
      return;
    }
    setAuthenticated(true);
    setAuthChecked(true);
  }

  async function handleUploadFile(file: File, opts: SubmitOptions): Promise<void> {
    try {
      const job = await uploadDocumentJob(file, opts);
      await refreshJobs();
      setSelectedJobId(job.job_id);
      showToast(`已加入队列：${file.name}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "上传失败");
    }
  }

  async function handleSubmitArxiv(ref: string, opts: SubmitOptions): Promise<void> {
    try {
      const job = await submitArxivJob(ref, opts);
      await refreshJobs();
      setSelectedJobId(job.job_id);
      showToast(`arXiv 源码任务已入队：${ref}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "提交 arXiv 失败");
    }
  }

  async function handleSaveBlockEdit(
    blockId: string,
    payload: {
      translated_text: string;
      is_tagged: boolean;
      user_locked: boolean;
      note: string;
      rerender: boolean;
    }
  ): Promise<PartialWritebackResult | null> {
    if (!selectedJobId) return null;
    try {
      const res = await editJobBlock(selectedJobId, blockId, payload);
      setBlocks((prev) => prev.map((b) => (b.block_id === blockId ? res.block : b)));
      await refreshJobs();
      showToast(
        res.writeback
          ? `段落已锁定并局部回写完成 (${res.writeback.render_time_ms} ms)`
          : "段落已保存"
      );
      return res.writeback;
    } catch (err) {
      showToast(err instanceof Error ? err.message : "保存失败");
      return null;
    }
  }

  async function handleRetranslateBlock(
    blockId: string,
    payload: {
      model?: string | null;
      instruction: string;
      lock_after: boolean;
      rerender: boolean;
    }
  ): Promise<PartialWritebackResult | null> {
    if (!selectedJobId) return null;
    try {
      const res = await retranslateJobBlock(selectedJobId, blockId, payload);
      setBlocks((prev) => prev.map((b) => (b.block_id === blockId ? res.block : b)));
      await refreshJobs();
      showToast(`已使用 ${res.model} 重译并局部回写`);
      return res.writeback;
    } catch (err) {
      showToast(err instanceof Error ? err.message : "重译失败");
      return null;
    }
  }

  async function handleUnlockBlock(blockId: string): Promise<void> {
    if (!selectedJobId) return;
    try {
      await unlockJobBlock(selectedJobId, blockId);
      setBlocks((prev) =>
        prev.map((b) => (b.block_id === blockId ? { ...b, user_locked: false } : b))
      );
      showToast("已解除段落锁定");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "解锁失败");
    }
  }

  async function handleBuildArtifact(
    artifactKind: "bilingual_pdf" | "bilingual_reflow_pdf",
    bilingualLayout?: BilingualLayout
  ): Promise<void> {
    if (!activeJob) return;
    setBuildingArtifactKind(artifactKind);
    try {
      const res = await buildJobArtifact(activeJob.job_id, {
        artifact_kind: artifactKind,
        bilingual_layout: bilingualLayout,
      });
      setJobs((prev) => prev.map((j) => (j.job_id === res.job.job_id ? res.job : j)));
      const label = artifactKind === "bilingual_pdf" ? "双语拼版 PDF" : "流式双语 PDF";
      showToast(
        bilingualLayout
          ? `已切换为 ${bilingualLayout} 版式并重新生成${label}`
          : `已生成${label}`
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : "生成 PDF 失败");
    } finally {
      setBuildingArtifactKind(null);
    }
  }

  function resolveActiveArtifactKind(job: JobItem, mode: ViewerMode): string {
    const biPdfReady = Boolean(
      job.artifacts?.bilingual_pdf?.available || job.artifacts?.bilingual_pdf?.buildable
    );
    const reflowReady = Boolean(
      job.artifacts?.bilingual_reflow_pdf?.available ||
        job.artifacts?.bilingual_reflow_pdf?.buildable
    );
    const htmlReady = Boolean(
      job.artifacts?.bilingual_html?.available || job.artifacts?.bilingual_html?.buildable
    );
    if (mode === "bilingual_reflow_pdf" && reflowReady) return "bilingual_reflow_pdf";
    if (mode === "bilingual_pdf" && biPdfReady) return "bilingual_pdf";
    if (mode === "bilingual_stream" && htmlReady) return "bilingual_html";
    if (job.artifacts?.translated_pdf?.available) return "translated_pdf";
    if (job.artifacts?.translated_output?.available) return "translated_output";
    return "bilingual_html";
  }

  async function handleExportActive(explicitKind?: string): Promise<void> {
    if (!activeJob) return;
    const kind = explicitKind || resolveActiveArtifactKind(activeJob, viewerMode);
    const wasAvailable = Boolean(activeJob.artifacts?.[kind]?.available);
    try {
      const res = await exportJobArtifact(activeJob.job_id, kind);
      if (!wasAvailable) {
        await refreshJobs();
      }
      showToast(`已导出到 data/exports/${res.filename}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "导出失败");
    }
  }

  async function handleRevealActive(): Promise<void> {
    if (!activeJob) return;
    const kind = resolveActiveArtifactKind(activeJob, viewerMode);
    const wasAvailable = Boolean(activeJob.artifacts?.[kind]?.available);
    try {
      await revealJobArtifact(activeJob.job_id, kind);
      if (!wasAvailable) {
        await refreshJobs();
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "打开目录失败");
    }
  }

  if (!authChecked) {
    return (
      <div className="unlock-screen">
        <div>正在连接本地安全工作台...</div>
      </div>
    );
  }

  if (!authenticated) {
    return (
      <div className="unlock-screen">
        <form className="unlock-card" onSubmit={(e) => void handleUnlock(e)}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <KeyRound size={20} color="#2f54eb" />
            <strong style={{ fontSize: 16 }}>PaperTranslator v2 本地安全解锁</strong>
          </div>
          <div style={{ color: "var(--text-secondary)", lineHeight: 1.5 }}>
            本地服务仅绑定 <code>127.0.0.1</code> 并启用启动随机令牌隔离。请输入启动器显示的访问令牌以解锁工作台。
          </div>
          <input
            className="field-input"
            type="password"
            placeholder="粘贴 X-Workbench-Token 启动令牌..."
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            autoFocus
          />
          {unlockError && <div style={{ color: "var(--rose)", fontSize: 12 }}>{unlockError}</div>}
          <button className="btn btn-primary" type="submit" disabled={!tokenInput.trim()}>
            验证并进入工作台
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="wb-shell">
      <header className="wb-topbar">
        <div className="wb-brand">
          <span className="wb-brand-badge" title="PaperTranslator v2">
            PT
          </span>
          <span className="wb-brand-name">PaperTranslator v2</span>
          {activeJob && (
            <span
              className="chip wb-brand-chip"
              title={`${(activeJob.track || "pdf").toUpperCase()} · ${activeJob.title || activeJob.source_name}`}
            >
              {(activeJob.track || "pdf").toUpperCase()} · {activeJob.title || activeJob.source_name}
            </span>
          )}
        </div>

        <div className="wb-topbar-center">
          <div className="segmented">
            <button
              type="button"
              data-mode="dual_pdf"
              className={viewerMode === "dual_pdf" ? "active" : ""}
              onClick={() => setViewerMode("dual_pdf")}
              title="左右同步浏览原文 PDF 与译文 PDF"
            >
              双栏同步 PDF
            </button>
            <button
              type="button"
              data-mode="bilingual_stream"
              className={viewerMode === "bilingual_stream" ? "active" : ""}
              onClick={() => setViewerMode("bilingual_stream")}
              title="按段落对照浏览、搜索并精修译文"
            >
              流式双语校对
            </button>
            <button
              type="button"
              data-mode="bilingual_pdf"
              className={[
                viewerMode === "bilingual_pdf" ? "active" : "",
                !activeJob?.artifacts?.bilingual_pdf?.available ? "unavailable" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              onClick={() => setViewerMode("bilingual_pdf")}
              title={
                activeJob?.artifacts?.bilingual_pdf?.available
                  ? "预览双语对照拼版 PDF（已就绪）"
                  : activeJob
                    ? "点击查看双语拼版 PDF 状态或按需生成"
                    : "请先从左侧导入 PDF / arXiv 论文并完成翻译"
              }
            >
              {activeJob?.artifacts?.bilingual_pdf?.available && <span className="segmented-dot" />}
              双语拼版 PDF
            </button>
            <button
              type="button"
              data-mode="bilingual_reflow_pdf"
              className={[
                viewerMode === "bilingual_reflow_pdf" ? "active" : "",
                !activeJob?.artifacts?.bilingual_reflow_pdf?.available ? "unavailable" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              onClick={() => setViewerMode("bilingual_reflow_pdf")}
              title={
                activeJob?.artifacts?.bilingual_reflow_pdf?.available
                  ? "预览单栏自动分页流式双语 PDF（已就绪）"
                  : activeJob
                    ? "点击查看流式双语 PDF 状态或按需生成"
                    : "请先从左侧导入任意文档并完成翻译"
              }
            >
              {activeJob?.artifacts?.bilingual_reflow_pdf?.available && (
                <span className="segmented-dot" />
              )}
              流式双语 PDF
            </button>
          </div>
        </div>

        <div className="wb-topbar-actions">
          <button className="btn btn-sm" onClick={() => setGlossaryOpen(true)}>
            <BookOpen size={14} />
            术语与记忆
          </button>
          <button className="btn btn-sm" onClick={() => setQualityOpen(true)}>
            <Activity size={14} />
            质量与费用
          </button>
          <button className="btn btn-sm" onClick={() => setSettingsOpen(true)}>
            <Settings size={14} />
            设置
          </button>
          {activeJob && (
            <>
              <button
                className="btn btn-sm"
                onClick={() => void handleRevealActive()}
                title="在资源管理器中定位输出文件"
              >
                <FolderOpen size={14} />
              </button>
              {(activeJob.artifacts?.bilingual_html?.available ||
                activeJob.artifacts?.bilingual_html?.buildable) && (
                <button
                  className="btn btn-sm"
                  onClick={() => void handleExportActive("bilingual_html")}
                  title="导出可切换双语模式的独立 HTML5 阅读版"
                >
                  导出 HTML
                </button>
              )}
              <button className="btn btn-primary btn-sm" onClick={() => void handleExportActive()}>
                <Download size={14} />
                导出成品
              </button>
            </>
          )}
        </div>
      </header>

      <div className="wb-body">
        <SidebarQueue
          jobs={jobs}
          selectedJobId={selectedJobId}
          languages={languages}
          defaultSourceLang={config?.source_lang || "auto"}
          defaultTargetLang={config?.target_lang || "zh"}
          defaultPauseGlossary={config?.pause_for_glossary_review ?? false}
          defaultEnableCritic={config?.enable_critic ?? false}
          defaultEnableVlm={config?.enable_vlm ?? false}
          onSelectJob={(jid) => {
            setSelectedJobId(jid);
            setSelectedBlockId(null);
          }}
          onUploadFile={handleUploadFile}
          onSubmitArxiv={handleSubmitArxiv}
          onPauseJob={async (jid) => {
            await pauseJob(jid);
            await refreshJobs();
          }}
          onResumeJob={async (jid) => {
            await resumeJob(jid);
            await refreshJobs();
          }}
          onCancelJob={async (jid) => {
            await cancelJob(jid);
            await refreshJobs();
          }}
          onDeleteJob={async (jid) => {
            await deleteJob(jid);
            await refreshJobs();
          }}
          onOpenGlossaryReview={(jid) => {
            setSelectedJobId(jid);
            setGlossaryOpen(true);
          }}
        />

        <DualPaneViewer
          job={activeJob}
          blocks={blocks}
          pages={pages}
          viewerMode={viewerMode}
          selectedBlockId={selectedBlockId}
          buildingArtifactKind={buildingArtifactKind}
          onSelectBlock={(blk) => {
            setSelectedBlockId(blk.block_id);
            setShowInspector(true);
          }}
          onChangeViewerMode={setViewerMode}
          onBuildArtifact={handleBuildArtifact}
          onExportArtifact={handleExportActive}
          onOpenGlossaryReview={() => setGlossaryOpen(true)}
          onResumeJob={async (jid) => {
            await resumeJob(jid);
            await refreshJobs();
          }}
        />

        {showInspector && (
          <BlockInspector
            block={selectedBlock}
            defaultModel={config?.model || "deepseek-chat"}
            onClose={() => setShowInspector(false)}
            onSaveEdit={handleSaveBlockEdit}
            onRetranslate={handleRetranslateBlock}
            onUnlock={handleUnlockBlock}
          />
        )}
      </div>

      <GlossaryTMDrawer
        open={glossaryOpen}
        activeJob={activeJob}
        languages={languages}
        onClose={() => setGlossaryOpen(false)}
        onApproveGlossary={async (jid) => {
          await approveGlossary(jid);
          await refreshJobs();
          showToast("术语表已批准，开始翻译...");
        }}
        onToast={showToast}
      />

      <QualityCostModal
        open={qualityOpen}
        activeJob={activeJob}
        onClose={() => setQualityOpen(false)}
        onRetryFailed={async (jid) => {
          const res = await retryFailedBlocks(jid);
          await refreshJobs();
          await refreshBlocks(jid);
          showToast(`已重试补齐 ${res.retried_count} 个失败/异常段落`);
        }}
      />

      <SettingsModal
        open={settingsOpen}
        config={config}
        providers={providers}
        onClose={() => setSettingsOpen(false)}
        onSave={async (updates) => {
          const updated = await saveConfig(updates);
          setConfig(updated);
          showToast("配置已保存至本地 SQLite");
        }}
      />

      {toast && <div className="toast-bar">{toast}</div>}
    </div>
  );
};
