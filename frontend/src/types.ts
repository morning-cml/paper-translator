export type JobStatus =
  | "queued"
  | "running"
  | "awaiting_glossary_review"
  | "paused"
  | "completed"
  | "failed"
  | "cancelled";

export type JobStage = "init" | "profile" | "glossary" | "translate" | "critic" | "done";

export type TrackType =
  | "latex"
  | "pdf"
  | "docx"
  | "pptx"
  | "epub"
  | "markdown"
  | "html"
  | "srt";

export type BilingualLayout = "side_by_side" | "interleaved" | "top_bottom" | "latex_inline";

export interface ArtifactRef {
  available: boolean;
  buildable?: boolean;
  url: string | null;
}

export interface TokenUsageSummary {
  calls: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cached_tokens: number;
  estimated_calls: number;
  total_cost: number;
  currency: string;
  by_stage: Record<
    string,
    {
      calls: number;
      prompt_tokens: number;
      completion_tokens: number;
      total_tokens: number;
      cost: number;
    }
  >;
  by_model: Record<
    string,
    {
      calls: number;
      prompt_tokens: number;
      completion_tokens: number;
      total_tokens: number;
      cost: number;
    }
  >;
}

export interface QASummary {
  total_translatable: number;
  translated_blocks: number;
  passed_blocks: number;
  warning_blocks: number;
  error_blocks: number;
  locked_blocks: number;
  pass_rate: number;
}

export interface JobItem {
  job_id: string;
  doc_id: string;
  source_path: string;
  source_lang: string;
  target_lang: string;
  domain: string;
  status: JobStatus;
  current_stage: JobStage;
  total_blocks: number;
  completed_blocks: number;
  failed_blocks: number;
  error_message: string;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  finished_at: string | null;

  track?: TrackType;
  title?: string;
  source_name?: string;
  arxiv_ref?: string | null;
  arxiv_id?: string | null;
  display_identifier?: string;
  bilingual_layout?: BilingualLayout;
  output_mode?: string;
  pause_for_glossary_review?: boolean;
  enable_critic?: boolean;
  enable_vlm?: boolean;
  vlm_report?: {
    enabled: boolean;
    candidates_found: number;
    regions_processed: number;
    tables_enhanced: number;
    equations_enhanced: number;
    figures_enhanced: number;
    fallbacks: number;
    warnings: string[];
  } | null;
  artifact_version?: number;
  partial_render_count?: number;
  last_rendered_pages?: number[];
  failed_block_ids?: string[];
  qa_summary?: QASummary;
  warnings?: string[];
  artifacts?: Record<string, ArtifactRef>;
  usage_summary?: TokenUsageSummary;
}

export interface BBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface BlockAnchor {
  kind: string;
  order: number;
  page_index: number | null;
  bbox: BBox | null;
  column_index: number | null;
  rotation: number;
  file_path: string | null;
  start_line: number | null;
  end_line: number | null;
  xpath_or_selector: string | null;
  item_index: number | null;
}

export interface SyncTexLocation {
  page_index: number;
  bbox: BBox;
  file_path: string;
  orig_line: number | null;
  build_line: number;
}

export interface MatchedGlossaryTerm {
  entry_id: number | null;
  source_term: string;
  target_term: string;
  note: string;
  user_locked: boolean;
}

export interface QualityIssue {
  code: string;
  severity: "error" | "warning";
  message: string;
  remediation: string;
}

export interface QualityReport {
  passed: boolean;
  issues: QualityIssue[];
  score: number;
}

export interface BlockInspectItem {
  block_id: string;
  block_type: string;
  reading_order: number;
  section_id: string | null;
  section_path: string;
  translatable: boolean;
  user_locked: boolean;
  source_text: string;
  source_tagged_text: string;
  translated_text: string | null;
  translated_tagged_text: string;
  has_inline_tags: boolean;
  page_indices: number[];
  anchors: BlockAnchor[];
  synctex_locations: SyncTexLocation[];
  matched_glossary: MatchedGlossaryTerm[];
  qa_report: QualityReport | null;
  has_override: boolean;
  override_note: string;
  failed: boolean;
  vlm_enhanced?: boolean;
  vlm_latex?: string | null;
  vlm_description?: string | null;
  vlm_figure_annotations?: Array<{ source: string; translated: string; role: string }> | null;
  vlm_figure_summary?: string | null;
}

export interface PageMeta {
  page_index: number;
  width: number;
  height: number;
  rotation: number;
  is_scanned: boolean;
}

export interface AlignedPageDim {
  page_index: number;
  width: number;
  height: number;
  rotation: number;
}

export interface AlignedPagePair {
  orig_page: number;
  tr_page: number;
  orig_repeated: boolean;
  tr_repeated: boolean;
  similarity: number;
  shared_landmarks: string[];
}

export interface BlockAlignment {
  block_id: string;
  block_type: string;
  orig_page: number;
  orig_bbox: BBox;
  orig_y_ratio: number;
  tr_page: number;
  tr_bbox: BBox;
  tr_y_ratio: number;
  confidence: number;
}

export interface DocumentAlignment {
  available: boolean;
  version?: number;
  orig_num_pages: number;
  tr_num_pages: number;
  orig_pages: AlignedPageDim[];
  tr_pages: AlignedPageDim[];
  orig_to_tr_page: number[];
  tr_to_orig_page: number[];
  bilingual_pairs: AlignedPagePair[];
  block_alignments: Record<string, BlockAlignment>;
}

export interface BlocksInspectResponse {
  job_id: string;
  doc_id: string;
  track: TrackType;
  artifact_version: number;
  pages: PageMeta[];
  total_blocks: number;
  blocks: BlockInspectItem[];
  alignment?: DocumentAlignment | null;
}

export interface PartialWritebackResult {
  track: TrackType;
  artifact_version: number;
  pages_rerendered: number[];
  render_time_ms: number;
  translated_pdf_path: string | null;
  bilingual_pdf_path: string | null;
  bilingual_reflow_pdf_path: string | null;
  bilingual_html_path: string | null;
  warnings: string[];
}

export interface GlossaryEntry {
  entry_id: number | null;
  source_term: string;
  source_norm: string;
  target_term: string;
  source_lang: string;
  target_lang: string;
  domain: string;
  scope: string;
  doc_id: string;
  note: string;
  source_kind: string;
  user_locked: boolean;
  created_at: string;
  updated_at: string;
}

export interface TMEntry {
  cache_key: string;
  endpoint: string;
  model: string;
  source_lang: string;
  target_lang: string;
  domain: string;
  source_text: string;
  source_plain: string;
  target_text: string;
  target_plain: string;
  quality_score: number;
  hit_count: number;
  last_used_at: string;
}

export interface TMMatchItem {
  similarity: number;
  bm25_rank?: number;
  entry: TMEntry;
}

export interface DeepSeekPricingSnapshot {
  period: "off_peak" | "peak";
  period_label: string;
  input_price: number;
  output_price: number;
  cached_input_price: number;
  currency: string;
  beijing_time: string;
  schedule_note: string;
  concurrency_limit: number;
}

export interface AppConfigState {
  provider: string;
  api_key: string;
  api_key_set: boolean;
  api_key_masked: string;
  base_url: string;
  model: string;
  temperature: number;
  thinking: boolean;
  style: string;
  source_lang: string;
  target_lang: string;
  domain: string;
  batch_size: number;
  max_concurrency: number;
  timeout_seconds: number;
  max_retries: number;
  auto_glossary: boolean;
  auto_glossary_limit: number;
  pause_for_glossary_review: boolean;
  enable_critic: boolean;
  critic_model: string;
  critic_mode: "all" | "flagged_only";
  enable_vlm: boolean;
  vlm_provider: string;
  vlm_api_key: string;
  vlm_api_key_set: boolean;
  vlm_api_key_masked: string;
  vlm_base_url: string;
  vlm_model: string;
  vlm_dpi: number;
  vlm_max_regions_per_doc: number;
  vlm_timeout_seconds: number;
  use_tm_cache: boolean;
  proxy: string;
  use_system_proxy: boolean;
  verify_ssl: boolean;
  price_per_million_input: number;
  price_per_million_output: number;
  price_per_million_cached_input?: number | null;
  price_currency: string;
  price_manual_override?: boolean;
  pricing_auto?: boolean;
  pricing_period?: "off_peak" | "peak" | null;
  pricing_period_label?: string;
  pricing_beijing_time?: string;
  pricing_schedule_note?: string;
}

export interface ProviderPreset {
  base_url: string;
  model: string;
  models?: string[];
  locked_model?: boolean;
  allow_custom_model?: boolean;
  currency?: string;
  api_key_env: string;
  base_url_env: string;
  model_env: string;
}

export interface LanguageOption {
  code: string;
  english_name: string;
  native_name: string;
}

export interface TokenLedgerEntry {
  ledger_id: number | null;
  job_id: string;
  doc_id: string;
  stage: string;
  provider: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cached_tokens: number;
  estimated: boolean;
  cost_usd: number;
  currency: string;
  latency_ms: number;
  created_at: string;
}

export interface WorkbenchEventPayload {
  event: string;
  job_id: string | null;
  doc_id: string | null;
  timestamp: string;
  data: Record<string, unknown>;
}
