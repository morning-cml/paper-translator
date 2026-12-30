import React, { useEffect, useRef, useState } from "react";
import { Lock, RotateCcw, Save, Settings, Unlock, X } from "lucide-react";
import type { AppConfigState, DeepSeekPricingSnapshot, ProviderPreset } from "../types";

interface SettingsModalProps {
  open: boolean;
  config: AppConfigState | null;
  providers: Record<string, ProviderPreset>;
  deepseekPricing: DeepSeekPricingSnapshot | null;
  onClose: () => void;
  onSave: (
    updates: Partial<AppConfigState> & { clear_api_key?: boolean; clear_vlm_api_key?: boolean }
  ) => Promise<void>;
}

const FALLBACK_DEEPSEEK_PRICING: DeepSeekPricingSnapshot = {
  period: "off_peak",
  period_label: "空闲时段",
  input_price: 1.0,
  output_price: 4.0,
  cached_input_price: 0.02,
  currency: "CNY",
  beijing_time: "",
  schedule_note: "非高峰时段及周末全天 (北京时间)",
  concurrency_limit: 2500,
};

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  config,
  providers,
  deepseekPricing,
  onClose,
  onSave,
}) => {
  const [provider, setProvider] = useState("deepseek");
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [customModelMode, setCustomModelMode] = useState(false);
  const [modelError, setModelError] = useState("");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [temperature, setTemperature] = useState(0.2);
  const [thinking, setThinking] = useState(false);
  const [batchSize, setBatchSize] = useState(8);
  const [maxConcurrency, setMaxConcurrency] = useState(6);
  const [priceIn, setPriceIn] = useState("1");
  const [priceOut, setPriceOut] = useState("4");
  const [priceCurrency, setPriceCurrency] = useState("CNY");
  const [priceManualOverride, setPriceManualOverride] = useState(false);
  const [priceInUnlocked, setPriceInUnlocked] = useState(false);
  const [priceOutUnlocked, setPriceOutUnlocked] = useState(false);
  const [autoGlossary, setAutoGlossary] = useState(true);
  const [pauseReview, setPauseReview] = useState(false);
  const [enableCritic, setEnableCritic] = useState(false);
  const [enableVlm, setEnableVlm] = useState(false);
  const [vlmProvider, setVlmProvider] = useState("");
  const [vlmModel, setVlmModel] = useState("");
  const [vlmBaseUrl, setVlmBaseUrl] = useState("");
  const [vlmApiKeyInput, setVlmApiKeyInput] = useState("");
  const [clearVlmKey, setClearVlmKey] = useState(false);
  const [vlmDpi, setVlmDpi] = useState(220);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");
  const initializedForOpenRef = useRef(false);
  const userTouchedPricingRef = useRef(false);
  const lastAppliedLivePricingRef = useRef<DeepSeekPricingSnapshot | null>(null);

  const liveDeepSeekPricing = deepseekPricing ?? FALLBACK_DEEPSEEK_PRICING;

  useEffect(() => {
    if (!open) {
      initializedForOpenRef.current = false;
      userTouchedPricingRef.current = false;
      lastAppliedLivePricingRef.current = null;
      setPriceInUnlocked(false);
      setPriceOutUnlocked(false);
      return;
    }
    if (!config || initializedForOpenRef.current) return;
    initializedForOpenRef.current = true;
    userTouchedPricingRef.current = false;
    lastAppliedLivePricingRef.current = liveDeepSeekPricing;
    const prov = config.provider || "deepseek";
    const preset = providers[prov];
    const isLocked = prov === "deepseek" || Boolean(preset?.locked_model);
    const presetModels = preset?.models ?? [];

    setProvider(prov);
    setBaseUrl(config.base_url);
    if (isLocked) {
      setModel(preset?.model || "deepseek-flash");
      setCustomModelMode(false);
    } else {
      const savedModel = (config.model || "").trim();
      setModel(savedModel);
      setCustomModelMode(Boolean(savedModel && !presetModels.includes(savedModel)));
    }
    setModelError("");
    setSaveError("");
    setApiKeyInput("");
    setTemperature(config.temperature);
    setThinking(config.thinking);
    setBatchSize(config.batch_size);
    setMaxConcurrency(config.max_concurrency);

    const isManual = Boolean(config.price_manual_override);
    setPriceManualOverride(isManual);
    if (prov === "deepseek" && !isManual) {
      setPriceIn(String(liveDeepSeekPricing.input_price));
      setPriceOut(String(liveDeepSeekPricing.output_price));
      setPriceCurrency(liveDeepSeekPricing.currency);
    } else {
      setPriceIn(String(config.price_per_million_input));
      setPriceOut(String(config.price_per_million_output));
      setPriceCurrency(config.price_currency || preset?.currency || (prov === "deepseek" ? "CNY" : "USD"));
    }
    // Always start locked read-only; user must double-click to edit prices
    setPriceInUnlocked(false);
    setPriceOutUnlocked(false);

    setAutoGlossary(config.auto_glossary);
    setPauseReview(config.pause_for_glossary_review);
    setEnableCritic(config.enable_critic);
    setEnableVlm(Boolean(config.enable_vlm));
    setVlmProvider(config.vlm_provider || "");
    setVlmModel(config.vlm_model || "");
    setVlmBaseUrl(config.vlm_base_url || "");
    setVlmApiKeyInput("");
    setClearVlmKey(false);
    setVlmDpi(config.vlm_dpi || 220);
  }, [open, config, providers, liveDeepSeekPricing]);

  // If a newer Beijing-time pricing snapshot arrives while modal is open and user hasn't
  // manually overridden or unlocked prices, keep displayed DeepSeek auto prices in sync.
  useEffect(() => {
    if (!open || !initializedForOpenRef.current) return;
    if (lastAppliedLivePricingRef.current === liveDeepSeekPricing) return;
    lastAppliedLivePricingRef.current = liveDeepSeekPricing;
    if (
      provider === "deepseek" &&
      !priceManualOverride &&
      !config?.price_manual_override &&
      !userTouchedPricingRef.current &&
      !priceInUnlocked &&
      !priceOutUnlocked
    ) {
      setPriceIn(String(liveDeepSeekPricing.input_price));
      setPriceOut(String(liveDeepSeekPricing.output_price));
      setPriceCurrency(liveDeepSeekPricing.currency);
    }
  }, [
    open,
    provider,
    priceManualOverride,
    config?.price_manual_override,
    priceInUnlocked,
    priceOutUnlocked,
    liveDeepSeekPricing,
  ]);

  // Allow Escape key to dismiss Settings modal cleanly
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (ev: KeyboardEvent): void => {
      if (ev.key === "Escape" && !saving) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, saving, onClose]);

  if (!open || !config) return null;

  const activePreset = providers[provider];
  const isDeepSeek = provider === "deepseek";
  const isLockedModel = isDeepSeek || Boolean(activePreset?.locked_model);
  const presetModels = activePreset?.models ?? [];
  const allowCustomModel = activePreset?.allow_custom_model !== false;
  const currencyUnit = priceCurrency.toUpperCase() === "CNY" ? "元 / 1M tokens" : "$ / 1M tokens";

  function handleProviderChange(next: string): void {
    setProvider(next);
    setModelError("");
    setPriceInUnlocked(false);
    setPriceOutUnlocked(false);

    const preset = providers[next];
    if (preset) {
      setBaseUrl(preset.base_url);
    }

    if (next === "deepseek" || preset?.locked_model) {
      setModel(preset?.model || "deepseek-flash");
      setCustomModelMode(false);
      if (config && next === config.provider && config.price_manual_override) {
        setPriceIn(String(config.price_per_million_input));
        setPriceOut(String(config.price_per_million_output));
        setPriceCurrency(config.price_currency || "CNY");
        setPriceManualOverride(true);
      } else {
        setPriceIn(String(liveDeepSeekPricing.input_price));
        setPriceOut(String(liveDeepSeekPricing.output_price));
        setPriceCurrency(liveDeepSeekPricing.currency);
        setPriceManualOverride(false);
      }
      return;
    }

    // Non-DeepSeek provider: if returning to the saved provider, restore its saved model;
    // otherwise do NOT silently pre-fill a hardcoded default — prompt user to pick from list.
    const nextModels = preset?.models ?? [];
    if (config && next === config.provider && config.model) {
      setModel(config.model);
      setCustomModelMode(!nextModels.includes(config.model));
      setPriceIn(String(config.price_per_million_input));
      setPriceOut(String(config.price_per_million_output));
      setPriceCurrency(config.price_currency || preset?.currency || "USD");
      setPriceManualOverride(Boolean(config.price_manual_override));
    } else {
      setModel("");
      setCustomModelMode(false);
      setPriceIn("0");
      setPriceOut("0");
      setPriceCurrency(preset?.currency || "USD");
      setPriceManualOverride(false);
    }
  }

  function handleRestoreAutoDeepSeekPricing(): void {
    userTouchedPricingRef.current = false;
    setPriceIn(String(liveDeepSeekPricing.input_price));
    setPriceOut(String(liveDeepSeekPricing.output_price));
    setPriceCurrency(liveDeepSeekPricing.currency);
    setPriceManualOverride(false);
    setPriceInUnlocked(false);
    setPriceOutUnlocked(false);
  }

  async function handleSubmit(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    const resolvedModel = isLockedModel ? activePreset?.model || "deepseek-flash" : model.trim();
    if (!resolvedModel) {
      setModelError("请先为当前服务商选择一个模型");
      return;
    }
    setModelError("");
    setSaveError("");
    setSaving(true);
    try {
      const parsedPriceIn = Number(priceIn);
      const parsedPriceOut = Number(priceOut);
      const safePriceIn = Number.isFinite(parsedPriceIn) && parsedPriceIn >= 0 ? parsedPriceIn : 0;
      const safePriceOut =
        Number.isFinite(parsedPriceOut) && parsedPriceOut >= 0 ? parsedPriceOut : 0;
      const payload: Partial<AppConfigState> & {
        clear_api_key?: boolean;
        clear_vlm_api_key?: boolean;
      } = {
        provider,
        base_url: baseUrl.trim(),
        model: resolvedModel,
        // Empty apiKeyInput intentionally never overwrites env/stored key (#23)
        ...(apiKeyInput.trim() ? { api_key: apiKeyInput.trim() } : {}),
        temperature,
        thinking,
        batch_size: batchSize,
        max_concurrency: maxConcurrency,
        price_currency: priceCurrency,
        price_manual_override: priceManualOverride,
        ...(priceManualOverride
          ? {
              price_per_million_input: safePriceIn,
              price_per_million_output: safePriceOut,
            }
          : {}),
        auto_glossary: autoGlossary,
        pause_for_glossary_review: pauseReview,
        enable_critic: enableCritic,
        enable_vlm: enableVlm,
        vlm_provider: vlmProvider.trim(),
        vlm_model: vlmModel.trim(),
        vlm_base_url: vlmBaseUrl.trim(),
        ...(vlmApiKeyInput.trim() ? { vlm_api_key: vlmApiKeyInput.trim() } : {}),
        ...(clearVlmKey ? { clear_vlm_api_key: true } : {}),
        vlm_dpi: vlmDpi,
      };
      await onSave(payload);
      onClose();
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : "保存配置失败，请检查参数后重试");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-panel"
        style={{ width: "min(660px, 94vw)" }}
        data-modal="settings"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Settings size={16} color="#2f54eb" />
            <strong>翻译引擎与工作台配置</strong>
          </div>
          <button type="button" className="btn btn-icon" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <form className="modal-form" onSubmit={(e) => void handleSubmit(e)}>
          <div className="modal-body">
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <label>
                <div className="inspector-label">服务商 (Provider)</div>
                <select
                  className="field-select"
                  data-field="provider"
                  value={provider}
                  onChange={(e) => handleProviderChange(e.target.value)}
                >
                  {Object.keys(providers).map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </label>

              <div>
                <div className="inspector-label">
                  <span>模型 (Model)</span>
                  {isLockedModel && (
                    <span
                      style={{
                        color: "var(--accent)",
                        textTransform: "none",
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 3,
                      }}
                    >
                      <Lock size={11} /> 已锁定
                    </span>
                  )}
                </div>
                {isLockedModel ? (
                  <>
                    <input
                      className="field-input field-locked"
                      data-field="model"
                      value={activePreset?.model || "deepseek-flash"}
                      readOnly
                      disabled
                    />
                    <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}>
                      DeepSeek 已锁定使用 <code>deepseek-flash</code> 模型
                    </div>
                  </>
                ) : (
                  <>
                    <select
                      className="field-select"
                      data-field="model"
                      value={customModelMode ? "__custom__" : model}
                      onChange={(e) => {
                        const val = e.target.value;
                        setModelError("");
                        if (val === "__custom__") {
                          setCustomModelMode(true);
                          setModel("");
                        } else {
                          setCustomModelMode(false);
                          setModel(val);
                        }
                      }}
                    >
                      <option value="">请选择模型...</option>
                      {presetModels.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                      {allowCustomModel && <option value="__custom__">自定义模型名称...</option>}
                    </select>
                    {customModelMode && (
                      <input
                        className="field-input"
                        data-field="custom-model"
                        style={{ marginTop: 6 }}
                        placeholder="输入自定义模型名称，如 claude-3-7-sonnet"
                        value={model}
                        onChange={(e) => {
                          setModel(e.target.value);
                          setModelError("");
                        }}
                      />
                    )}
                    {modelError && (
                      <div style={{ fontSize: 11.5, color: "var(--rose)", marginTop: 4 }}>
                        {modelError}
                      </div>
                    )}
                  </>
                )}
              </div>

              <label style={{ gridColumn: "1 / -1" }}>
                <div className="inspector-label">Base URL</div>
                <input
                  className="field-input"
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                />
              </label>

              <label style={{ gridColumn: "1 / -1" }}>
                <div className="inspector-label">
                  <span>API Key</span>
                  <span style={{ color: config.api_key_set ? "var(--emerald)" : "var(--amber)" }}>
                    {config.api_key_set
                      ? `已配置 (${config.api_key_masked}) · 留空保持不变`
                      : "未配置（可填入或使用环境变量）"}
                  </span>
                </div>
                <input
                  className="field-input"
                  type="password"
                  placeholder="留空则保留现有密钥或系统环境变量 (绝不误清)"
                  value={apiKeyInput}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                />
              </label>

              <label>
                <div className="inspector-label">温度 (Temperature)</div>
                <input
                  className="field-input"
                  type="number"
                  step="0.05"
                  min="0"
                  max="2"
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                />
              </label>

              <label>
                <div className="inspector-label">批大小 / 并发度</div>
                <div style={{ display: "flex", gap: 6 }}>
                  <input
                    className="field-input"
                    type="number"
                    min="1"
                    max="64"
                    value={batchSize}
                    onChange={(e) => setBatchSize(Number(e.target.value))}
                    title="Batch size"
                  />
                  <input
                    className="field-input"
                    type="number"
                    min="1"
                    max="64"
                    value={maxConcurrency}
                    onChange={(e) => setMaxConcurrency(Number(e.target.value))}
                    title="Max concurrency"
                  />
                </div>
              </label>

              <div>
                <div className="inspector-label">
                  <span>输入单价 ({currencyUnit})</span>
                  <span
                    style={{
                      color: priceInUnlocked ? "var(--emerald)" : "var(--text-muted)",
                      fontWeight: 500,
                      textTransform: "none",
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 3,
                    }}
                  >
                    {priceInUnlocked ? (
                      <>
                        <Unlock size={10} /> 已解锁
                      </>
                    ) : (
                      <>
                        <Lock size={10} /> 连点两下可修改
                      </>
                    )}
                  </span>
                </div>
                <input
                  className={`field-input ${!priceInUnlocked ? "field-locked" : ""}`}
                  data-price-field="input"
                  type="number"
                  step="0.01"
                  min="0"
                  value={priceIn}
                  readOnly={!priceInUnlocked}
                  title={priceInUnlocked ? "已解锁，可修改输入单价" : "默认锁定，连点两下可修改"}
                  onDoubleClick={(e) => {
                    if (!priceInUnlocked) {
                      userTouchedPricingRef.current = true;
                      setPriceInUnlocked(true);
                      setPriceManualOverride(true);
                      const el = e.currentTarget;
                      requestAnimationFrame(() => {
                        el.focus();
                        el.select();
                      });
                    }
                  }}
                  onKeyDown={(e) => {
                    if (!priceInUnlocked && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
                      e.preventDefault();
                    }
                  }}
                  onWheel={(e) => {
                    if (!priceInUnlocked) e.currentTarget.blur();
                  }}
                  onChange={(e) => {
                    if (!priceInUnlocked) return;
                    setPriceIn(e.target.value);
                    setPriceManualOverride(true);
                  }}
                />
              </div>

              <div>
                <div className="inspector-label">
                  <span>输出单价 ({currencyUnit})</span>
                  <span
                    style={{
                      color: priceOutUnlocked ? "var(--emerald)" : "var(--text-muted)",
                      fontWeight: 500,
                      textTransform: "none",
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 3,
                    }}
                  >
                    {priceOutUnlocked ? (
                      <>
                        <Unlock size={10} /> 已解锁
                      </>
                    ) : (
                      <>
                        <Lock size={10} /> 连点两下可修改
                      </>
                    )}
                  </span>
                </div>
                <input
                  className={`field-input ${!priceOutUnlocked ? "field-locked" : ""}`}
                  data-price-field="output"
                  type="number"
                  step="0.01"
                  min="0"
                  value={priceOut}
                  readOnly={!priceOutUnlocked}
                  title={priceOutUnlocked ? "已解锁，可修改输出单价" : "默认锁定，连点两下可修改"}
                  onDoubleClick={(e) => {
                    if (!priceOutUnlocked) {
                      userTouchedPricingRef.current = true;
                      setPriceOutUnlocked(true);
                      setPriceManualOverride(true);
                      const el = e.currentTarget;
                      requestAnimationFrame(() => {
                        el.focus();
                        el.select();
                      });
                    }
                  }}
                  onKeyDown={(e) => {
                    if (!priceOutUnlocked && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
                      e.preventDefault();
                    }
                  }}
                  onWheel={(e) => {
                    if (!priceOutUnlocked) e.currentTarget.blur();
                  }}
                  onChange={(e) => {
                    if (!priceOutUnlocked) return;
                    setPriceOut(e.target.value);
                    setPriceManualOverride(true);
                  }}
                />
              </div>

              {isDeepSeek && (
                <div className="pricing-info-box" style={{ gridColumn: "1 / -1" }}>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                      <span
                        className={`chip ${
                          liveDeepSeekPricing.period === "peak" ? "chip-review" : "chip-completed"
                        }`}
                      >
                        当前{liveDeepSeekPricing.period_label}
                      </span>
                      <span style={{ fontSize: 12, fontWeight: 600 }}>
                        {priceManualOverride
                          ? "已手动覆盖单价"
                          : `自动按北京时间计价：输入 ${liveDeepSeekPricing.input_price} 元 / 输出 ${liveDeepSeekPricing.output_price} 元 / 缓存命中 ${liveDeepSeekPricing.cached_input_price} 元`}
                      </span>
                    </div>
                    {(priceManualOverride || priceInUnlocked || priceOutUnlocked) && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        data-action="reset-auto-pricing"
                        onClick={handleRestoreAutoDeepSeekPricing}
                      >
                        <RotateCcw size={12} />
                        恢复自动时段单价
                      </button>
                    )}
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 4 }}>
                    deepseek-flash 官方分时价：空闲时段（输入 1 元 / 输出 4 元 / 缓存命中 0.02 元），高峰时段（输入 2 元 / 输出 8 元 / 缓存命中 0.04 元），并发上限{" "}
                    {liveDeepSeekPricing.concurrency_limit}。工作日 09:00-12:00、14:00-18:00 (北京时间) 为高峰时段，其余时段及周末为空闲时段
                    {liveDeepSeekPricing.beijing_time ? `（${liveDeepSeekPricing.beijing_time}）` : ""}。
                  </div>
                </div>
              )}
            </div>

            <div style={{ display: "flex", gap: 16, flexWrap: "wrap", paddingTop: 4 }}>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <input
                  type="checkbox"
                  checked={thinking}
                  onChange={(e) => setThinking(e.target.checked)}
                />
                启用 Thinking 模式
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <input
                  type="checkbox"
                  checked={autoGlossary}
                  onChange={(e) => setAutoGlossary(e.target.checked)}
                />
                自动提取全文术语
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <input
                  type="checkbox"
                  checked={pauseReview}
                  onChange={(e) => setPauseReview(e.target.checked)}
                />
                默认先审术语再开译
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <input
                  type="checkbox"
                  checked={enableCritic}
                  onChange={(e) => setEnableCritic(e.target.checked)}
                />
                默认开启二遍 Critic
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <input
                  type="checkbox"
                  checked={enableVlm}
                  onChange={(e) => setEnableVlm(e.target.checked)}
                />
                默认开启 VLM 疑难区增强
              </label>
            </div>

            <div
              data-section="vlm"
              style={{
                marginTop: 12,
                paddingTop: 10,
                borderTop: "1px solid var(--border)",
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: 10,
              }}
            >
              <div style={{ gridColumn: "1 / -1", fontWeight: 600, fontSize: 12.5 }}>
                VLM 视觉增强通道（可选 · 复杂表格 / 扫描公式 / 图内文字）
              </div>
              <label>
                <div className="inspector-label">VLM 服务商（留空沿用主服务商）</div>
                <select
                  className="field-select"
                  value={vlmProvider}
                  onChange={(e) => {
                    const next = e.target.value;
                    setVlmProvider(next);
                    if (next && providers[next]) {
                      setVlmBaseUrl(providers[next].base_url);
                      setVlmModel("");
                    } else if (!next) {
                      setVlmBaseUrl("");
                      setVlmModel("");
                    }
                  }}
                >
                  <option value="">沿用主服务商 ({provider})</option>
                  {Object.keys(providers).map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </label>

              <label>
                <div className="inspector-label">VLM 视觉模型（留空沿用主模型）</div>
                <input
                  className="field-input"
                  placeholder="例如 gpt-4o / qwen-vl-max"
                  value={vlmModel}
                  onChange={(e) => setVlmModel(e.target.value)}
                />
              </label>

              <label>
                <div className="inspector-label">VLM Base URL（可选独立端点）</div>
                <input
                  className="field-input"
                  placeholder="留空则跟随 VLM/主服务商默认地址"
                  value={vlmBaseUrl}
                  onChange={(e) => setVlmBaseUrl(e.target.value)}
                />
              </label>

              <label>
                <div className="inspector-label">裁剪 DPI (120–400)</div>
                <input
                  className="field-input"
                  type="number"
                  min="120"
                  max="400"
                  step="10"
                  value={vlmDpi}
                  onChange={(e) => setVlmDpi(Number(e.target.value))}
                />
              </label>

              <label style={{ gridColumn: "1 / -1" }}>
                <div className="inspector-label">
                  <span>VLM API Key（独立端点需单独填写，绝不跨厂商透传）</span>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                    <span
                      style={{
                        color:
                          config.vlm_api_key_set && !clearVlmKey
                            ? "var(--emerald)"
                            : "var(--text-muted)",
                      }}
                    >
                      {clearVlmKey
                        ? "将在保存时清除已存密钥"
                        : config.vlm_api_key_set
                          ? `已单独配置 (${config.vlm_api_key_masked})`
                          : "未单独配置（同端点时复用主密钥）"}
                    </span>
                    {config.vlm_api_key_set && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ padding: "1px 6px", fontSize: 11 }}
                        onClick={() => {
                          setClearVlmKey((c) => !c);
                          setVlmApiKeyInput("");
                        }}
                      >
                        {clearVlmKey ? "取消清除" : "清除密钥"}
                      </button>
                    )}
                  </span>
                </div>
                <input
                  className="field-input"
                  type="password"
                  placeholder="留空则保持不变"
                  value={vlmApiKeyInput}
                  onChange={(e) => {
                    setVlmApiKeyInput(e.target.value);
                    if (e.target.value.trim()) setClearVlmKey(false);
                  }}
                />
              </label>
            </div>
          </div>

          {saveError && (
            <div className="modal-error-banner" data-settings-error="true">
              <strong>保存失败：</strong> {saveError}
            </div>
          )}

          <div className="modal-footer">
            <button type="button" className="btn" onClick={onClose}>
              取消
            </button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              <Save size={14} />
              {saving ? "保存中..." : "保存配置"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
