import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, BookOpen, Download, KeyRound, Settings } from "lucide-react";
import {
  approveGlossary,
  cancelJob,
  checkAuthStatus,
  deleteJob,
  editJobBlock,
  fetchConfig,
  fetchJobBlocks,
  fetchJobs,
  getWorkbenchToken,
  pauseJob,
  resumeJob,
  retryFailedBlocks,
  saveConfig,
  submitArxivJob,
  subscribeEvents,
  unlockJobBlock,
  unlockWorkbench,
  uploadDocumentJob,
  type SubmitOptions,
} from "./api";
import { DualPaneViewer, type ViewerMode } from "./components/DualPaneViewer";
import { ExportPage } from "./components/ExportPage";
import { GlossaryTMDrawer } from "./components/GlossaryTMDrawer";
import { QualityCostModal } from "./components/QualityCostModal";
import { SettingsModal } from "./components/SettingsModal";
import { SidebarQueue } from "./components/SidebarQueue";
import { getJobDisplayInfo } from "./utils/jobDisplay";
import type {
  AppConfigState,
  BlockInspectItem,
  DeepSeekPricingSnapshot,
  DocumentAlignment,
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
  const jobsReqSeqRef = useRef(0);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const selectedJobIdRef = useRef<string | null>(null);
  selectedJobIdRef.current = selectedJobId;
  const [blocks, setBlocks] = useState<BlockInspectItem[]>([]);
  const [blocksJobId, setBlocksJobId] = useState<string | null>(null);
  const [blocksLoading, setBlocksLoading] = useState(false);
  const blocksReqSeqRef = useRef(0);
  const [pages, setPages] = useState<PageMeta[]>([]);
  const [alignment, setAlignment] = useState<DocumentAlignment | null>(null);
  const [selectedBlockId, setSelectedBlockId] = useState<string | null>(null);
  const [viewerMode, setViewerMode] = useState<ViewerMode>("dual_pdf");

  const [config, setConfig] = useState<AppConfigState | null>(null);
  const [deepseekPricing, setDeepseekPricing] = useState<DeepSeekPricingSnapshot | null>(null);
  const [providers, setProviders] = useState<Record<string, ProviderPreset>>({});
  const [languages, setLanguages] = useState<LanguageOption[]>(DEFAULT_LANGUAGES);

  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [qualityOpen, setQualityOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 3800);
    return () => clearTimeout(t);
  }, [toast]);

  const refreshConfig = useCallback(async () => {
    try {
      const res = await fetchConfig();
      setConfig(res.config);
      setDeepseekPricing(res.deepseek_pricing ?? null);
      setProviders(res.providers);
      if (res.languages.length > 0) setLanguages(res.languages);
    } catch {
      // ignore transient error
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    const reqSeq = ++jobsReqSeqRef.current;
    try {
      const list = await fetchJobs();
      if (jobsReqSeqRef.current !== reqSeq) return;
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
    const reqSeq = ++blocksReqSeqRef.current;
    setBlocksLoading(true);
    try {
      const res = await fetchJobBlocks(jobId);
      if (blocksReqSeqRef.current !== reqSeq || selectedJobIdRef.current !== jobId) return;
      setBlocks(res.blocks);
      setPages(res.pages);
      setAlignment(res.alignment ?? null);
      setBlocksJobId(jobId);
    } catch {
      if (blocksReqSeqRef.current !== reqSeq || selectedJobIdRef.current !== jobId) return;
      setBlocks([]);
      setPages([]);
      setAlignment(null);
      setBlocksJobId(jobId);
    } finally {
      if (blocksReqSeqRef.current === reqSeq) {
        setBlocksLoading(false);
      }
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
    void refreshConfig();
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
  }, [authenticated, refreshConfig, refreshJobs, refreshBlocks, showToast]);

  // Refresh live time-based pricing whenever Settings opens
  useEffect(() => {
    if (authenticated && settingsOpen) {
      void refreshConfig();
    }
  }, [authenticated, settingsOpen, refreshConfig]);

  // Refresh artifact availability from disk whenever Export & Preview page opens
  useEffect(() => {
    if (authenticated && exportOpen) {
      void refreshJobs();
    }
  }, [authenticated, exportOpen, refreshJobs]);

  const activeJob = useMemo(
    () => jobs.find((j) => j.job_id === selectedJobId) ?? null,
    [jobs, selectedJobId]
  );

  // Leave Export page cleanly if active job is removed
  useEffect(() => {
    if (exportOpen && !activeJob) {
      setExportOpen(false);
    }
  }, [exportOpen, activeJob]);

  // Load blocks whenever active job changes or finishes/updates artifact version
  useEffect(() => {
    if (!authenticated || !selectedJobId) {
      blocksReqSeqRef.current += 1;
      setBlocks([]);
      setPages([]);
      setAlignment(null);
      setBlocksJobId(null);
      setBlocksLoading(false);
      return;
    }
    if (blocksJobId !== selectedJobId) {
      setBlocks([]);
      setPages([]);
      setAlignment(null);
    }
    void refreshBlocks(selectedJobId);
  }, [authenticated, selectedJobId, activeJob?.artifact_version, activeJob?.status, refreshBlocks]); // eslint-disable-line react-hooks/exhaustive-deps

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
  ): Promise<{ ok: boolean; writeback: PartialWritebackResult | null }> {
    if (!selectedJobId) return { ok: false, writeback: null };
    try {
      const res = await editJobBlock(selectedJobId, blockId, payload);
      setBlocks((prev) => prev.map((b) => (b.block_id === blockId ? res.block : b)));
      await refreshJobs();
      showToast(
        res.writeback
          ? `段落已锁定并局部回写完成 (${res.writeback.render_time_ms} ms)`
          : "段落已保存"
      );
      return { ok: true, writeback: res.writeback };
    } catch (err) {
      showToast(err instanceof Error ? err.message : "保存失败");
      return { ok: false, writeback: null };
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
          {activeJob && (() => {
            const disp = getJobDisplayInfo(activeJob);
            const trackLabel = (activeJob.track || "pdf").toUpperCase();
            return (
              <span
                className="chip wb-brand-chip"
                title={`${trackLabel} · ${disp.fullTooltip}`}
              >
                {trackLabel} · {disp.compactLabel}
              </span>
            );
          })()}
        </div>

        <div className="wb-topbar-center">
          <div className="segmented">
            <button
              type="button"
              data-mode="dual_pdf"
              className={!exportOpen && viewerMode === "dual_pdf" ? "active" : ""}
              onClick={() => {
                setViewerMode("dual_pdf");
                setExportOpen(false);
              }}
              title="左右同步对照浏览原文 PDF 与译文 PDF"
            >
              双栏同步校对
            </button>
            <button
              type="button"
              data-mode="bilingual_stream"
              className={!exportOpen && viewerMode === "bilingual_stream" ? "active" : ""}
              onClick={() => {
                setViewerMode("bilingual_stream");
                setExportOpen(false);
              }}
              title="按段落对照浏览、搜索并点击就地精修译文"
            >
              流式双语校对
            </button>
          </div>
        </div>

        <div className="wb-topbar-actions">
          <button type="button" className="btn btn-sm" onClick={() => setGlossaryOpen(true)}>
            <BookOpen size={14} />
            术语与记忆
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setQualityOpen(true)}>
            <Activity size={14} />
            质量与费用
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setSettingsOpen(true)}>
            <Settings size={14} />
            设置
          </button>
          {activeJob && (
            <button
              type="button"
              className={`btn btn-primary btn-sm${exportOpen ? " active" : ""}`}
              data-action="open-export-page"
              aria-pressed={exportOpen}
              onClick={() => setExportOpen(true)}
            >
              <Download size={14} />
              导出成品
            </button>
          )}
        </div>
      </header>

      <div className="wb-body">
        {exportOpen && activeJob ? (
          <ExportPage
            job={activeJob}
            jobs={jobs}
            blocks={blocksJobId === activeJob.job_id ? blocks : []}
            blocksLoading={blocksLoading && blocksJobId !== activeJob.job_id}
            onSelectJob={(jid) => {
              setSelectedJobId(jid);
              setSelectedBlockId(null);
            }}
            onBack={() => setExportOpen(false)}
            onJobUpdated={(updatedJob) => {
              jobsReqSeqRef.current += 1;
              setJobs((prev) =>
                prev.map((j) => (j.job_id === updatedJob.job_id ? updatedJob : j))
              );
            }}
            onRefreshJobs={refreshJobs}
            onToast={showToast}
          />
        ) : (
          <>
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
              blocks={activeJob && blocksJobId === activeJob.job_id ? blocks : []}
              pages={activeJob && blocksJobId === activeJob.job_id ? pages : []}
              alignment={activeJob && blocksJobId === activeJob.job_id ? alignment : null}
              viewerMode={viewerMode}
              selectedBlockId={selectedBlockId}
              onSelectBlock={(blk) => setSelectedBlockId(blk.block_id)}
              onChangeViewerMode={setViewerMode}
              onSaveBlockEdit={handleSaveBlockEdit}
              onUnlockBlock={handleUnlockBlock}
            />
          </>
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

      {settingsOpen && (
        <SettingsModal
          open={settingsOpen}
          config={config}
          providers={providers}
          deepseekPricing={deepseekPricing}
          onClose={() => setSettingsOpen(false)}
          onSave={async (updates) => {
            const updated = await saveConfig(updates);
            setConfig(updated);
            await refreshConfig();
            showToast("配置已保存至本地 SQLite");
          }}
        />
      )}

      {toast && <div className="toast-bar">{toast}</div>}
    </div>
  );
};
