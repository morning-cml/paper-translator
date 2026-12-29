import React, { useEffect, useState } from "react";
import { Save, Settings, X } from "lucide-react";
import type { AppConfigState, ProviderPreset } from "../types";

interface SettingsModalProps {
  open: boolean;
  config: AppConfigState | null;
  providers: Record<string, ProviderPreset>;
  onClose: () => void;
  onSave: (updates: Partial<AppConfigState> & { clear_api_key?: boolean }) => Promise<void>;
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
