/**
 * portal/src/types/contracts.ts
 * Khớp 100% với contracts/schemas.py (ViHallu Enterprise v2.0 — Contract-First).
 * Khi Luồng 2 xuất contracts/openapi.json, chạy `npm run gen:types` để đối chiếu/đồng bộ tự động.
 */

export type HallucinationLabel = 'NO' | 'INTRINSIC' | 'EXTRINSIC'

export type GuardrailVerdict = 'PASS' | 'WARN_EXTRINSIC' | 'BLOCK_INTRINSIC'

export type PolicyPreset = 'STRICT' | 'BALANCED' | 'CUSTOM'

export type FailMode = 'FAIL_OPEN' | 'FAIL_CLOSED'

export type BatchStatus = 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED'

export type BatchProgressEventType = 'progress' | 'completed' | 'failed' | 'heartbeat'

export interface ClassProbabilities {
  no: number
  intrinsic: number
  extrinsic: number
}

export interface PolicyConfig {
  preset: PolicyPreset
  tau_intrinsic: number
  tau_extrinsic: number
}

export interface VerifyOptions {
  return_evidence_spans: boolean
  return_rewrite_hint: boolean
  mask_pii_in_log: boolean
  bypass_cache: boolean
}

export interface VerifyRequest {
  context: string
  prompt: string
  response: string
  model_version?: string
  policy?: PolicyConfig
  options?: VerifyOptions
}

export interface EvidenceSpan {
  sentence_index: number
  text: string
  /** Vị trí [start, end) tính trên chuỗi context gốc chưa chuẩn hóa */
  char_span: [number, number]
  retrieval_score: number
}

export interface SymbolicSignals {
  numeric_mismatch: boolean
  date_mismatch: boolean
  currency_mismatch: boolean
  negation_flip: boolean
  unmatched_entities: string[]
  latency_ms: number
}

export interface ClaimResult {
  claim_index: number
  claim_text: string
  /** Vị trí [start, end) tính trên chuỗi response gốc chưa chuẩn hóa */
  char_span: [number, number]
  label: HallucinationLabel
  probabilities: ClassProbabilities
  evidence_spans: EvidenceSpan[]
  symbolic_signals: SymbolicSignals
  rewrite_hint: string | null
}

export interface VerifyResponse {
  request_id: string
  verdict: GuardrailVerdict
  overall_label: HallucinationLabel
  confidence: number
  probabilities: ClassProbabilities
  claims: ClaimResult[]
  model_version: string
  context_hash: string
  latency_ms: number
  cache_hit: boolean
  created_at: string
}

export interface BatchSummaryMetrics {
  total_rows: number
  processed_rows: number
  pass_count: number
  warn_extrinsic_count: number
  block_intrinsic_count: number
  macro_f1: number | null
  accuracy: number | null
  /** Ma trận nhầm lẫn 3x3 theo thứ tự hàng/cột: [NO, INTRINSIC, EXTRINSIC] */
  confusion_matrix: number[][] | null
}

export interface BatchJobResponse {
  batch_id: string
  filename: string
  status: BatchStatus
  model_version: string
  policy: PolicyConfig
  metrics: BatchSummaryMetrics
  result_download_url: string | null
  error_message: string | null
  created_at: string
  updated_at: string
}

export interface BatchProgressEvent {
  batch_id: string
  status: BatchStatus
  processed_rows: number
  total_rows: number
  progress_percent: number
  event_type: BatchProgressEventType
  timestamp: string
}

export interface FeedbackRequest {
  request_id?: string | null
  context: string
  prompt: string
  response: string
  predicted_label: HallucinationLabel
  corrected_label: HallucinationLabel
  claim_index?: number | null
  notes?: string | null
}

export interface FeedbackResponse {
  feedback_id: string
  context_hash: string
  status: 'ACCEPTED'
  created_at: string
}

// --- Kiểu dữ liệu bổ sung cho Batch Auditing & Developer Console ---

export interface BatchRowAuditItem {
  row_index: number
  request_id: string
  context: string
  prompt: string
  response: string
  ground_truth_label: HallucinationLabel | null
  predicted_label: HallucinationLabel
  verdict: GuardrailVerdict
  confidence: number
  probabilities: ClassProbabilities
  latency_ms: number
  flagged_feedback_id?: string | null
}

export interface DomainPolicySetting {
  tenant_id: string
  domain_name: string
  policy: PolicyConfig
  fail_mode: FailMode
  mask_pii_in_log: boolean
  cache_ttl_seconds: number
  updated_at: string
}

export interface ApiKeyItem {
  key_id: string
  name: string
  key_prefix: string
  environment: 'production' | 'staging' | 'sandbox'
  status: 'ACTIVE' | 'REVOKED'
  scopes: string[]
  created_at: string
  last_used_at: string | null
}

export interface CreateApiKeyRequest {
  name: string
  environment: 'production' | 'staging' | 'sandbox'
  scopes?: string[]
}

export interface CreateApiKeyResponse {
  key: ApiKeyItem
  /** Khóa bí mật đầy đủ, chỉ hiển thị duy nhất 1 lần khi tạo */
  plaintext_key: string
}

export interface DailyUsagePoint {
  date: string
  total_calls: number
  blocked_calls: number
  warned_calls: number
  avg_latency_ms: number
}

export interface TenantQuotaUsage {
  tenant_name: string
  plan_tier: string
  monthly_quota_calls: number
  used_calls_this_month: number
  rate_limit_rps: number
  current_peak_rps: number
  cache_hit_ratio: number
  billing_cycle_reset: string
  daily_usage: DailyUsagePoint[]
}

export const HALLUCINATION_LABELS: readonly HallucinationLabel[] = [
  'NO',
  'INTRINSIC',
  'EXTRINSIC',
] as const

export const DEFAULT_POLICY_BY_PRESET: Record<Exclude<PolicyPreset, 'CUSTOM'>, PolicyConfig> = {
  STRICT: {
    preset: 'STRICT',
    tau_intrinsic: 0.30,
    tau_extrinsic: 0.40,
  },
  BALANCED: {
    preset: 'BALANCED',
    tau_intrinsic: 0.45,
    tau_extrinsic: 0.55,
  },
}
