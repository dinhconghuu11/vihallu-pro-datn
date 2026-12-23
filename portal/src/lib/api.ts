import type {
  ApiKeyItem,
  BatchRowAuditItem,
  CreateApiKeyRequest,
  CreateApiKeyResponse,
  DomainPolicySetting,
  FeedbackRequest,
  FeedbackResponse,
  GuardrailVerdict,
  HallucinationLabel,
  PolicyConfig,
  VerifyResponse,
} from '../types/contracts'
import type { components } from '../types/openapi.generated'

type OpenApiPolicyResponse = components['schemas']['DomainPolicyResponse']
type OpenApiPolicyUpsert = components['schemas']['DomainPolicyUpsertRequest']
type OpenApiKeyResponse = components['schemas']['ApiKeyResponse']
type OpenApiKeyCreateResponse = components['schemas']['ApiKeyCreateResponse']

export interface EvidenceSignalsPayload {
  contradiction_score: number
  entailment_score: number
  neutral_score: number
  semantic_similarity: number
  unigram_coverage: number
  novel_token_ratio: number
  new_entities: string[]
  symbolic_signals: {
    numeric_mismatch: boolean
    date_mismatch: boolean
    currency_mismatch: boolean
    negation_flip: boolean
    unmatched_entities: string[]
  }
}

export interface PredictResponse extends VerifyResponse {
  label: HallucinationLabel
  model_id: string
  evidence_signals: EvidenceSignalsPayload
}

export interface RandomSampleResponse {
  id: string
  context: string
  prompt: string
  response: string
  ground_truth_label: HallucinationLabel
  source: string
}

export interface EvalMetricBlock {
  n_samples: number
  macro_f1: number
  accuracy: number
  per_class_f1: {
    no: number
    intrinsic: number
    extrinsic: number
  }
  confusion_matrix: number[][]
  ece?: number
}

export interface ModelCatalogItem {
  model_id: string
  display_name: string
  stage: string
  status: 'ready' | 'pending_training' | string
  loaded_in_memory?: boolean
  is_default?: boolean
  device?: string
  latency_ms: number | null
  model_size_mb: number | null
  p0_val: EvalMetricBlock | null
  p1_dev: EvalMetricBlock | null
  p1_test: EvalMetricBlock | null
  notes?: string
}

export interface AblationStageItem {
  stage: string
  num_features: number
  p1_dev: EvalMetricBlock
  p1_test: EvalMetricBlock
}

export interface TemperatureScalingSummary {
  temperature: number
  dev_ece_before: number
  dev_ece_after: number
  test_ece_before: number
  test_ece_after: number
}

export interface ModelCatalogResponse {
  project?: string
  updated_at?: string
  active_default_model: string | null
  available_model_ids: string[]
  models: ModelCatalogItem[]
  ablation_report?: {
    stages: AblationStageItem[]
    calibrated_p1_test?: EvalMetricBlock
  }
  temperature_scaling?: TemperatureScalingSummary
}

export interface BatchEvaluateResponse {
  batch_id: string
  filename: string
  status: string
  model_id: string
  policy: PolicyConfig
  latency_ms: number
  avg_row_latency_ms: number
  download_url: string
  metrics: {
    total_rows: number
    processed_rows: number
    pass_count: number
    warn_extrinsic_count: number
    block_intrinsic_count: number
    macro_f1: number | null
    accuracy: number | null
    per_class_f1: { no: number; intrinsic: number; extrinsic: number } | null
    ece: number | null
    confusion_matrix: number[][] | null
  }
  rows: Array<
    BatchRowAuditItem & {
      id: string
      context_hash: string
    }
  >
  created_at: string
}

export interface WorkspaceUsageSummary {
  tenant_name: string
  plan_tier: string
  period_month: string
  rate_limit_rps: number
  monthly_quota_calls: number
  verify_calls: number
  batch_rows_processed: number
  blocked_calls: number
  warned_calls: number
  avg_latency_ms: number
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (init?.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const method = (init?.method ?? 'GET').toUpperCase()
  const res = await fetch(path, {
    ...init,
    method,
    headers,
  })

  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const errBody = (await res.json()) as { detail?: string }
      if (errBody.detail) detail = errBody.detail
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail)
  }

  if (res.status === 204) {
    return undefined as T
  }

  return (await res.json()) as T
}

export async function predictSingle(payload: {
  context: string
  prompt: string
  response: string
  model_id?: string | null
  policy: PolicyConfig
}): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    body: JSON.stringify({
      context: payload.context,
      prompt: payload.prompt,
      response: payload.response,
      model_id: payload.model_id ?? undefined,
      policy: payload.policy,
      options: {
        return_evidence_spans: true,
        return_rewrite_hint: true,
        mask_pii_in_log: true,
        bypass_cache: false,
      },
    }),
  })
}

export async function evaluateBatchCsv(params: {
  file: File
  modelId?: string | null
  policy: PolicyConfig
}): Promise<BatchEvaluateResponse> {
  const form = new FormData()
  form.append('file', params.file, params.file.name)
  if (params.modelId) {
    form.append('model_id', params.modelId)
  }
  form.append('preset', params.policy.preset)
  form.append('tau_intrinsic', String(params.policy.tau_intrinsic))
  form.append('tau_extrinsic', String(params.policy.tau_extrinsic))

  return requestJson<BatchEvaluateResponse>('/api/evaluate', {
    method: 'POST',
    body: form,
  })
}

export async function getModelsCatalog(): Promise<ModelCatalogResponse> {
  return requestJson<ModelCatalogResponse>('/api/models')
}

export async function getRandomViHalluSample(
  label?: 'no' | 'intrinsic' | 'extrinsic',
): Promise<RandomSampleResponse> {
  const qs = label ? `?label=${encodeURIComponent(label)}` : ''
  return requestJson<RandomSampleResponse>(`/api/samples/random${qs}`)
}

export async function submitFeedback(payload: FeedbackRequest): Promise<FeedbackResponse> {
  return requestJson<FeedbackResponse>('/api/feedback', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

function mapOpenApiPolicy(item: OpenApiPolicyResponse): DomainPolicySetting {
  return {
    tenant_id: item.tenant_id,
    domain_name: item.description ?? item.name,
    policy: {
      preset: item.preset,
      tau_intrinsic: item.tau_intrinsic,
      tau_extrinsic: item.tau_extrinsic,
    },
    fail_mode: item.fail_mode,
    mask_pii_in_log: true,
    cache_ttl_seconds: 900,
    updated_at: item.updated_at,
  }
}

export async function getDomainPolicy(): Promise<DomainPolicySetting> {
  const data = await requestJson<OpenApiPolicyResponse[]>('/api/policies')
  const primary = data.find((p) => p.is_default) ?? data[0]
  if (primary) return mapOpenApiPolicy(primary)
  return {
    tenant_id: 'default',
    domain_name: 'Chính sách kiểm chứng mặc định',
    policy: { preset: 'BALANCED', tau_intrinsic: 0.45, tau_extrinsic: 0.55 },
    fail_mode: 'FAIL_CLOSED',
    mask_pii_in_log: true,
    cache_ttl_seconds: 900,
    updated_at: new Date().toISOString(),
  }
}

export async function updateDomainPolicy(
  payload: Partial<DomainPolicySetting>,
): Promise<DomainPolicySetting> {
  const body: OpenApiPolicyUpsert = {
    name: 'default',
    preset: payload.policy?.preset ?? 'BALANCED',
    tau_intrinsic: payload.policy?.tau_intrinsic ?? 0.45,
    tau_extrinsic: payload.policy?.tau_extrinsic ?? 0.55,
    fail_mode: payload.fail_mode ?? 'FAIL_CLOSED',
    is_default: true,
    description: payload.domain_name ?? null,
  }
  const data = await requestJson<OpenApiPolicyResponse>('/api/policies', {
    method: 'PUT',
    body: JSON.stringify(body),
  })
  return {
    ...mapOpenApiPolicy(data),
    mask_pii_in_log: payload.mask_pii_in_log ?? true,
  }
}

function mapOpenApiKey(item: OpenApiKeyResponse): ApiKeyItem {
  const env: ApiKeyItem['environment'] = item.key_prefix.startsWith('vh_test_')
    ? 'sandbox'
    : item.key_prefix.startsWith('vh_stg_')
      ? 'staging'
      : 'production'
  return {
    key_id: item.key_id,
    name: item.name,
    key_prefix: item.key_prefix,
    environment: env,
    status: item.is_active && !item.revoked_at ? 'ACTIVE' : 'REVOKED',
    scopes: item.scopes,
    created_at: item.created_at,
    last_used_at: item.last_used_at ?? null,
  }
}

export async function getApiKeysAndUsage(): Promise<{
  items: ApiKeyItem[]
  usage: WorkspaceUsageSummary
}> {
  const data = await requestJson<{
    items: OpenApiKeyResponse[]
    usage: WorkspaceUsageSummary
  }>('/api/api-keys')
  return {
    items: data.items.map(mapOpenApiKey),
    usage: data.usage,
  }
}

export async function createApiKey(
  payload: CreateApiKeyRequest,
): Promise<CreateApiKeyResponse> {
  const data = await requestJson<OpenApiKeyCreateResponse>('/api/api-keys', {
    method: 'POST',
    body: JSON.stringify({
      name: payload.name,
      scopes: payload.scopes ?? [
        'guardrail:verify',
        'batches:read',
        'batches:write',
        'feedback:write',
        'policies:read',
      ],
    }),
  })
  return {
    key: mapOpenApiKey(data),
    plaintext_key: data.api_key,
  }
}

export async function revokeApiKey(keyId: string): Promise<void> {
  await requestJson<void>(`/api/api-keys/${keyId}`, {
    method: 'DELETE',
  })
}

export type { GuardrailVerdict }
