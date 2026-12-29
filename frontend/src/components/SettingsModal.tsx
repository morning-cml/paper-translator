import React, { useEffect, useState } from "react";
import { Save, Settings, X } from "lucide-react";
import type { AppConfigState, ProviderPreset } from "../types";

interface SettingsModalProps {
  open: boolean;
  config: AppConfigState | null;
  providers: Record<string, ProviderPreset>;
  onClose: () => void;
  onSave: (
    updates: Partial<AppConfigState> & { clear_api_key?: boolean; clear_vlm_api_key?: boolean }
  ) => Promise<void>;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  config,
  providers,
  onClose,
  onSave,
}) => {
  const [provider, setProvider] = useState("deepseek");
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [temperature, setTemperature] = useState(0.2);
  const [thinking, setThinking] = useState(false);
  const [batchSize, setBatchSize] = useState(8);
  const [maxConcurrency, setMaxConcurrency] = useState(6);
  const [priceIn, setPriceIn] = useState(0);
  const [priceOut, setPriceOut] = useState(0);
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

  useEffect(() => {
    if (!open || !config) return;
    setProvider(config.provider);
    setBaseUrl(config.base_url);
    setModel(config.model);
    setApiKeyInput("");
    setTemperature(config.temperature);
    setThinking(config.thinking);
    setBatchSize(config.batch_size);
    setMaxConcurrency(config.max_concurrency);
    setPriceIn(config.price_per_million_input);
    setPriceOut(config.price_per_million_output);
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
  }, [open, config]);

  if (!open || !config) return null;

  function handleProviderChange(next: string): void {
    setProvider(next);
    const preset = providers[next];
    if (preset) {
      setBaseUrl(preset.base_url);
      setModel(preset.model);
    }
  }

  async function handleSubmit(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    setSaving(true);
    try {
      await onSave({
        provider,
        base_url: baseUrl.trim(),
        model: model.trim(),
        // Empty apiKeyInput intentionally never overwrites env/stored key (#23)
        ...(apiKeyInput.trim() ? { api_key: apiKeyInput.trim() } : {}),
        temperature,
        thinking,
        batch_size: batchSize,
        max_concurrency: maxConcurrency,
        price_per_million_input: priceIn,
        price_per_million_output: priceOut,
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
      });
      onClose();
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" style={{ width: 640 }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Settings size={16} color="#2f54eb" />
            <strong>翻译引擎与工作台配置</strong>
          </div>
          <button className="btn btn-icon" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)}>
          <div className="modal-body">
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <label>
                <div className="inspector-label">服务商 (Provider)</div>
                <select
                  className="field-select"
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

              <label>
                <div className="inspector-label">默认模型 (Model)</div>
                <input
                  className="field-input"
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                />
              </label>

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

              <label>
                <div className="inspector-label">输入单价 ($ / 1M tokens)</div>
                <input
                  className="field-input"
                  type="number"
                  step="0.01"
                  min="0"
                  value={priceIn}
                  onChange={(e) => setPriceIn(Number(e.target.value))}
                />
              </label>

              <label>
                <div className="inspector-label">输出单价 ($ / 1M tokens)</div>
                <input
                  className="field-input"
                  type="number"
                  step="0.01"
                  min="0"
                  value={priceOut}
                  onChange={(e) => setPriceOut(Number(e.target.value))}
                />
              </label>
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
