import type {
  ApiKeyItem,
  BatchJobResponse,
  BatchProgressEvent,
  BatchRowAuditItem,
  CreateApiKeyRequest,
  CreateApiKeyResponse,
  DomainPolicySetting,
  FeedbackRequest,
  FeedbackResponse,
  GuardrailVerdict,
  HallucinationLabel,
  PolicyConfig,
  TenantQuotaUsage,
  VerifyRequest,
  VerifyResponse,
} from '../types/contracts'
import type { components } from '../types/openapi.generated'
import { INITIAL_QUOTA_USAGE } from '../mocks/data'
import { parseCsvMatrix } from './csv'

export const USE_MOCK = (import.meta.env.VITE_USE_MOCK ?? 'true').toLowerCase() !== 'false'

export const API_BASE_URL = USE_MOCK
  ? ''
  : (import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000').replace(/\/$/, '')

const DEFAULT_API_KEY =
  import.meta.env.VITE_DEFAULT_API_KEY ?? 'vh_live_demo_enterprise_2026'

type OpenApiPolicyResponse = components['schemas']['DomainPolicyResponse']
type OpenApiPolicyUpsert = components['schemas']['DomainPolicyUpsertRequest']
type OpenApiKeyResponse = components['schemas']['ApiKeyResponse']
type OpenApiKeyCreateResponse = components['schemas']['ApiKeyCreateResponse']

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra)
  if (!headers.has('X-API-Key')) {
    headers.set('X-API-Key', DEFAULT_API_KEY)
  }
  return headers
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = buildHeaders(init?.headers)
  if (init?.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
  })

  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const errBody = (await res.json()) as { detail?: string }
      if (errBody.detail) detail = errBody.detail
    } catch {
      // ignore parse failure
    }
    throw new Error(detail)
  }

  if (res.status === 204) {
    return undefined as T
  }

  return (await res.json()) as T
}

export async function verifyGuardrail(payload: VerifyRequest): Promise<VerifyResponse> {
  return requestJson<VerifyResponse>('/v1/guardrail/verify', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export async function listBatches(): Promise<BatchJobResponse[]> {
  const data = await requestJson<BatchJobResponse[] | { items: BatchJobResponse[] }>(
    '/v1/batches',
  )
  return Array.isArray(data) ? data : data.items
}

export async function createBatchJob(params: {
  filename: string
  csvContent: string
  policy: PolicyConfig
  modelVersion?: string
}): Promise<BatchJobResponse> {
  // Khớp 100% Body_create_batch_job_v1_batches_post trong contracts/openapi.json
  const form = new FormData()
  const blob = new Blob([params.csvContent], { type: 'text/csv;charset=utf-8' })
  form.append('file', blob, params.filename)
  form.append('model_version', params.modelVersion ?? 'b2-evidence-onnx-v2.0')
  form.append('preset', params.policy.preset)
  form.append('tau_intrinsic', String(params.policy.tau_intrinsic))
  form.append('tau_extrinsic', String(params.policy.tau_extrinsic))

  return requestJson<BatchJobResponse>('/v1/batches', {
    method: 'POST',
    body: form,
  })
}

export async function getBatchDetail(batchId: string): Promise<BatchJobResponse> {
  return requestJson<BatchJobResponse>(`/v1/batches/${batchId}`)
}

/**
 * Tải chi tiết từng dòng batch từ `/v1/batches/{batch_id}/result` (CSV)
 * và parse ngay tại trình duyệt — hoạt động đồng nhất cả với MSW Mock lẫn FastAPI thật.
 */
export async function getBatchRows(batchId: string): Promise<BatchRowAuditItem[]> {
  const res = await fetch(`${API_BASE_URL}/v1/batches/${batchId}/result`, {
    headers: buildHeaders(),
  })
  if (!res.ok) {
    return []
  }
  const csvText = await res.text()
  const matrix = parseCsvMatrix(csvText)
  if (matrix.length < 2) return []

  const headers = matrix[0].map((h) => h.trim().toLowerCase())
  const col = (name: string) => headers.indexOf(name)

  return matrix.slice(1).map((cells, idx) => {
    const get = (name: string) => {
      const i = col(name)
      return i >= 0 ? (cells[i] ?? '').trim() : ''
    }
    const rawGt = get('label') || get('ground_truth_label')
    const rawPred = (get('predicted_label') || get('overall_label') || 'NO').toUpperCase()
    const rawVerdict = (get('verdict') || 'PASS').toUpperCase()
    const probNo = parseFloat(get('prob_no')) || 0
    const probInt = parseFloat(get('prob_intrinsic')) || 0
    const probExt = parseFloat(get('prob_extrinsic')) || 0

    return {
      row_index: parseInt(get('row_index'), 10) || idx + 1,
      request_id: get('request_id') || crypto.randomUUID(),
      context: get('context'),
      prompt: get('prompt'),
      response: get('response'),
      ground_truth_label: rawGt ? (rawGt.toUpperCase() as HallucinationLabel) : null,
      predicted_label: rawPred as HallucinationLabel,
      verdict: rawVerdict as GuardrailVerdict,
      confidence: parseFloat(get('confidence')) || Math.max(probNo, probInt, probExt),
      probabilities: { no: probNo, intrinsic: probInt, extrinsic: probExt },
      latency_ms: parseFloat(get('latency_ms')) || 0,
    }
  })
}

/**
 * Đọc luồng SSE `/v1/batches/{id}/events` qua Fetch ReadableStream
 * để đính kèm được header `X-API-Key` và hoạt động đồng nhất cả với MSW lẫn FastAPI thật.
 */
export function subscribeBatchEvents(
  batchId: string,
  callbacks: {
    onEvent: (event: BatchProgressEvent) => void
    onError?: (error: Error) => void
    onClose?: () => void
  },
): () => void {
  const controller = new AbortController()

  void (async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/v1/batches/${batchId}/events`, {
        method: 'GET',
        headers: buildHeaders({ Accept: 'text/event-stream' }),
        signal: controller.signal,
      })

      if (!response.ok || !response.body) {
        throw new Error(`Không thể kết nối luồng SSE (HTTP ${response.status})`)
      }

      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const frames = buffer.split('\n\n')
        buffer = frames.pop() ?? ''

        for (const frame of frames) {
          const dataLines = frame
            .split('\n')
            .filter((line) => line.startsWith('data:'))
            .map((line) => line.slice(5).trim())
          if (dataLines.length === 0) continue
          try {
            const parsed = JSON.parse(dataLines.join('\n')) as BatchProgressEvent
            callbacks.onEvent(parsed)
          } catch {
            // Bỏ qua frame giữ kết nối không phải JSON
          }
        }
      }

      callbacks.onClose?.()
    } catch (err) {
      if ((err as Error).name === 'AbortError') return
      callbacks.onError?.(err instanceof Error ? err : new Error(String(err)))
    }
  })()

  return () => controller.abort()
}

export async function submitFeedback(payload: FeedbackRequest): Promise<FeedbackResponse> {
  return requestJson<FeedbackResponse>('/v1/feedback', {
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
  const data = await requestJson<DomainPolicySetting | OpenApiPolicyResponse[]>('/v1/policies')
  if (Array.isArray(data)) {
    const primary = data.find((p) => p.is_default) ?? data[0]
    if (primary) return mapOpenApiPolicy(primary)
    return {
      tenant_id: 'default',
      domain_name: 'Chính sách mặc định',
      policy: { preset: 'BALANCED', tau_intrinsic: 0.45, tau_extrinsic: 0.55 },
      fail_mode: 'FAIL_CLOSED',
      mask_pii_in_log: true,
      cache_ttl_seconds: 900,
      updated_at: new Date().toISOString(),
    }
  }
  return data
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
  const data = await requestJson<DomainPolicySetting | OpenApiPolicyResponse>('/v1/policies', {
    method: 'PUT',
    body: JSON.stringify(body),
  })
  if ('policy_id' in data) {
    return {
      ...mapOpenApiPolicy(data),
      mask_pii_in_log: payload.mask_pii_in_log ?? true,
    }
  }
  return data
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

export async function getApiKeysAndQuota(): Promise<{
  items: ApiKeyItem[]
  quota: TenantQuotaUsage
}> {
  const data = await requestJson<
    OpenApiKeyResponse[] | { items: ApiKeyItem[]; quota: TenantQuotaUsage }
  >('/v1/api-keys')

  if (Array.isArray(data)) {
    return {
      items: data.map(mapOpenApiKey),
      quota: INITIAL_QUOTA_USAGE,
    }
  }
  return data
}

export async function createApiKey(
  payload: CreateApiKeyRequest,
): Promise<CreateApiKeyResponse> {
  const data = await requestJson<CreateApiKeyResponse | OpenApiKeyCreateResponse>(
    '/v1/api-keys',
    {
      method: 'POST',
      body: JSON.stringify({
        name: payload.name,
        scopes: payload.scopes ?? ['verify', 'batches', 'feedback'],
        environment: payload.environment,
      }),
    },
  )

  if ('api_key' in data) {
    return {
      key: mapOpenApiKey(data),
      plaintext_key: data.api_key,
    }
  }
  return data
}

export async function revokeApiKey(keyId: string): Promise<ApiKeyItem | null> {
  const data = await requestJson<ApiKeyItem | undefined>(`/v1/api-keys/${keyId}`, {
    method: 'DELETE',
  })
  return data ?? null
}
