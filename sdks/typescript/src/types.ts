/**
 * sdks/typescript/src/types.ts
 * Khớp 100% với contracts/schemas.py (ViHallu Enterprise v2.0).
 */

export type HallucinationLabel = 'NO' | 'INTRINSIC' | 'EXTRINSIC'

export type GuardrailVerdict = 'PASS' | 'WARN_EXTRINSIC' | 'BLOCK_INTRINSIC'

export type PolicyPreset = 'STRICT' | 'BALANCED' | 'CUSTOM'

export type FailMode = 'FAIL_OPEN' | 'FAIL_CLOSED'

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
  return_evidence_spans?: boolean
  return_rewrite_hint?: boolean
  mask_pii_in_log?: boolean
  bypass_cache?: boolean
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
  /** Metadata cục bộ của SDK khi kích hoạt cơ chế FAIL_OPEN / FAIL_CLOSED */
  fallback_triggered?: boolean
  fallback_reason?: string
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

export interface ViHalluClientConfig {
  baseUrl?: string
  apiKey: string
  timeoutMs?: number
  maxRetries?: number
  retryDelayMs?: number
  failMode?: FailMode
  /** Mặc định true: ném ViHalluGuardrailError ở chế độ FAIL_CLOSED; nếu false sẽ trả BLOCK_INTRINSIC */
  throwOnFailClosed?: boolean
  defaultPolicy?: PolicyConfig
  defaultModelVersion?: string
  fetchImpl?: typeof fetch
}
