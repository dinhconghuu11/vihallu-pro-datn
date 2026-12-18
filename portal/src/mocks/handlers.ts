import { http, HttpResponse, delay } from 'msw'
import type {
  BatchJobResponse,
  BatchProgressEvent,
  BatchRowAuditItem,
  FailMode,
  FeedbackRequest,
  FeedbackResponse,
  PolicyConfig,
  PolicyPreset,
  VerifyRequest,
} from '../types/contracts'
import { computeContextHash } from '../lib/policy'
import { exportBatchResultsToCsv, validateAuditCsv } from '../lib/csv'
import {
  INITIAL_API_KEYS,
  INITIAL_DOMAIN_POLICY,
  INITIAL_QUOTA_USAGE,
  buildSeededBatchRecord,
  computeBatchEvaluationMetrics,
  mockVerifyGuardrail,
  type MockBatchRecord,
} from './data'

interface MockBackendPolicy {
  policy_id: string
  tenant_id: string
  name: string
  preset: PolicyPreset
  tau_intrinsic: number
  tau_extrinsic: number
  fail_mode: FailMode
  is_default: boolean
  description: string | null
  created_at: string
  updated_at: string
}

interface MockBackendApiKey {
  key_id: string
  tenant_id: string
  name: string
  key_prefix: string
  scopes: string[]
  rate_limit_rps_override: number | null
  is_active: boolean
  expires_at: string | null
  last_used_at: string | null
  revoked_at: string | null
  created_at: string
}

const TENANT_ID = '00000000-0000-4000-8000-000000000001'

// In-memory state cho phiên MSW Mock (Chặng 1 — khớp 100% OpenAPI 3.1 của Backend)
const seededBatch = buildSeededBatchRecord()
const batchStore = new Map<string, MockBatchRecord>([[seededBatch.job.batch_id, seededBatch]])

let policiesStore: MockBackendPolicy[] = [
  {
    policy_id: '00000000-0000-4000-8000-000000000010',
    tenant_id: TENANT_ID,
    name: 'default',
    preset: INITIAL_DOMAIN_POLICY.policy.preset,
    tau_intrinsic: INITIAL_DOMAIN_POLICY.policy.tau_intrinsic,
    tau_extrinsic: INITIAL_DOMAIN_POLICY.policy.tau_extrinsic,
    fail_mode: INITIAL_DOMAIN_POLICY.fail_mode,
    is_default: true,
    description: INITIAL_DOMAIN_POLICY.domain_name,
    created_at: INITIAL_DOMAIN_POLICY.updated_at,
    updated_at: INITIAL_DOMAIN_POLICY.updated_at,
  },
]

let apiKeysStore: MockBackendApiKey[] = INITIAL_API_KEYS.map((item, idx) => ({
  key_id: `00000000-0000-4000-8000-00000000010${idx + 1}`,
  tenant_id: TENANT_ID,
  name: item.name,
  key_prefix: item.key_prefix,
  scopes: [...item.scopes],
  rate_limit_rps_override: null,
  is_active: item.status === 'ACTIVE',
  expires_at: null,
  last_used_at: item.last_used_at,
  revoked_at: item.status === 'REVOKED' ? item.created_at : null,
  created_at: item.created_at,
}))

const quotaStore = structuredClone(INITIAL_QUOTA_USAGE)

const encoder = new TextEncoder()

function sseFrame(event: BatchProgressEvent): Uint8Array {
  return encoder.encode(`event: ${event.event_type}\ndata: ${JSON.stringify(event)}\n\n`)
}

export const handlers = [
  // 1. Health Check
  http.get('*/health/ready', () => {
    return HttpResponse.json({
      status: 'ready',
      version: '2.0.0',
      checks: {
        database: { ok: true },
        cache: { ok: true },
        rate_limiter: { ok: true },
        storage: { ok: true },
        broker: { ok: true },
        engine: { status: 'ready', mode: 'msw-mock', device: 'cpu' },
      },
      timestamp: new Date().toISOString(),
    })
  }),

  // 2. Real-time Guardrail Verify
  http.post('*/v1/guardrail/verify', async ({ request }) => {
    const body = (await request.json()) as VerifyRequest
    await delay(240)
    const response = await mockVerifyGuardrail(body)
    quotaStore.used_calls_this_month += 1
    return HttpResponse.json(response, { status: 200 })
  }),

  // 3. List Batches (returns BatchJobResponse[] matching OpenAPI)
  http.get('*/v1/batches', async () => {
    await delay(100)
    const items = Array.from(batchStore.values())
      .map((entry) => entry.job)
      .sort((a, b) => b.created_at.localeCompare(a.created_at))
    return HttpResponse.json(items)
  }),

  // 4. Create Batch Job (multipart/form-data: file, model_version, preset, tau_intrinsic, tau_extrinsic)
  http.post('*/v1/batches', async ({ request }) => {
    const contentType = request.headers.get('content-type') ?? ''
    let filename = 'uploaded_audit.csv'
    let csvContent = ''
    let modelVersion = 'b2-evidence-onnx-v2.0'
    const defaultPolicy = policiesStore[0]
    let policy: PolicyConfig = {
      preset: defaultPolicy?.preset ?? 'BALANCED',
      tau_intrinsic: defaultPolicy?.tau_intrinsic ?? 0.45,
      tau_extrinsic: defaultPolicy?.tau_extrinsic ?? 0.55,
    }

    if (contentType.includes('multipart/form-data')) {
      const formData = await request.formData()
      const file = formData.get('file')
      if (file instanceof File) {
        filename = file.name
        csvContent = await file.text()
      }
      const rawModelVersion = formData.get('model_version')
      if (typeof rawModelVersion === 'string' && rawModelVersion.trim()) {
        modelVersion = rawModelVersion.trim()
      }
      const rawPreset = formData.get('preset')
      const rawTauI = formData.get('tau_intrinsic')
      const rawTauE = formData.get('tau_extrinsic')
      if (typeof rawPreset === 'string' && rawPreset.trim()) {
        policy = {
          preset: rawPreset.trim() as PolicyPreset,
          tau_intrinsic:
            typeof rawTauI === 'string' ? Number.parseFloat(rawTauI) || 0.45 : policy.tau_intrinsic,
          tau_extrinsic:
            typeof rawTauE === 'string' ? Number.parseFloat(rawTauE) || 0.55 : policy.tau_extrinsic,
        }
      } else {
        const rawPolicy = formData.get('policy')
        if (typeof rawPolicy === 'string' && rawPolicy.trim()) {
          policy = JSON.parse(rawPolicy) as PolicyConfig
        }
      }
    } else {
      const json = (await request.json()) as {
        filename?: string
        csv_content: string
        policy?: PolicyConfig
      }
      filename = json.filename ?? filename
      csvContent = json.csv_content
      if (json.policy) policy = json.policy
    }

    const parsed = validateAuditCsv(csvContent)
    if (!parsed.valid) {
      return HttpResponse.json({ detail: parsed.errors.join(' ') }, { status: 400 })
    }

    const batchId = crypto.randomUUID()
    const now = new Date().toISOString()

    const evaluatedRows: BatchRowAuditItem[] = []
    for (const row of parsed.rows) {
      const res = await mockVerifyGuardrail({
        context: row.context,
        prompt: row.prompt,
        response: row.response,
        model_version: modelVersion,
        policy,
      })
      evaluatedRows.push({
        row_index: row.rowIndex,
        request_id: res.request_id,
        context: row.context,
        prompt: row.prompt,
        response: row.response,
        ground_truth_label: row.label,
        predicted_label: res.overall_label,
        verdict: res.verdict,
        confidence: res.confidence,
        probabilities: res.probabilities,
        latency_ms: res.latency_ms,
      })
    }

    const job: BatchJobResponse = {
      batch_id: batchId,
      filename,
      status: 'QUEUED',
      model_version: modelVersion,
      policy,
      metrics: {
        total_rows: evaluatedRows.length,
        processed_rows: 0,
        pass_count: 0,
        warn_extrinsic_count: 0,
        block_intrinsic_count: 0,
        macro_f1: null,
        accuracy: null,
        confusion_matrix: null,
      },
      result_download_url: null,
      error_message: null,
      created_at: now,
      updated_at: now,
    }

    batchStore.set(batchId, { job, rows: evaluatedRows })
    quotaStore.used_calls_this_month += evaluatedRows.length
    await delay(140)
    return HttpResponse.json(job, { status: 202 })
  }),

  // 5. Get Batch Detail
  http.get('*/v1/batches/:batchId', async ({ params }) => {
    const batchId = String(params.batchId)
    const record = batchStore.get(batchId)
    if (!record) {
      return HttpResponse.json({ detail: 'Batch job not found.' }, { status: 404 })
    }
    return HttpResponse.json(record.job)
  }),

  // 6. Download Batch Result CSV (matches GET /v1/batches/{batch_id}/result)
  http.get('*/v1/batches/:batchId/result', async ({ params }) => {
    const batchId = String(params.batchId)
    const record = batchStore.get(batchId)
    if (!record) {
      return HttpResponse.json({ detail: 'Batch job not found.' }, { status: 404 })
    }
    if (record.job.status !== 'COMPLETED') {
      return HttpResponse.json({ detail: 'Batch result is not yet available.' }, { status: 409 })
    }
    const csv = exportBatchResultsToCsv(record.rows)
    return new HttpResponse(csv, {
      status: 200,
      headers: {
        'Content-Type': 'text/csv; charset=utf-8',
        'Content-Disposition': `attachment; filename="result_${batchId}.csv"`,
      },
    })
  }),

  // 7. Real-time SSE Batch Progress Stream (text/event-stream)
  http.get('*/v1/batches/:batchId/events', ({ params }) => {
    const batchId = String(params.batchId)
    const record = batchStore.get(batchId)
    if (!record) {
      return HttpResponse.json({ detail: 'Batch job not found.' }, { status: 404 })
    }

    const total = record.rows.length
    const stream = new ReadableStream<Uint8Array>({
      async start(controller) {
        const steps = [0.22, 0.48, 0.76, 1.0]
        for (let i = 0; i < steps.length; i++) {
          await new Promise((resolve) => setTimeout(resolve, 340))
          const processed = Math.min(total, Math.max(1, Math.round(total * steps[i])))
          const pct = Number(((processed / Math.max(1, total)) * 100).toFixed(1))

          if (i === 1) {
            controller.enqueue(encoder.encode(': heartbeat\n\n'))
          }

          const isLast = i === steps.length - 1
          const partialRows = record.rows.slice(0, processed)
          const partialMetrics = computeBatchEvaluationMetrics(partialRows)

          record.job = {
            ...record.job,
            status: isLast ? 'COMPLETED' : 'RUNNING',
            metrics: {
              ...partialMetrics,
              total_rows: total,
              processed_rows: processed,
            },
            result_download_url: isLast ? `/v1/batches/${batchId}/result` : null,
            updated_at: new Date().toISOString(),
          }

          controller.enqueue(
            sseFrame({
              batch_id: batchId,
              status: isLast ? 'COMPLETED' : 'RUNNING',
              processed_rows: processed,
              total_rows: total,
              progress_percent: isLast ? 100 : pct,
              event_type: isLast ? 'completed' : 'progress',
              timestamp: new Date().toISOString(),
            }),
          )
        }
        controller.close()
      },
    })

    return new HttpResponse(stream, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      },
    })
  }),

  // 8. Submit Feedback ("Báo sai" 1 chạm -> feedback_pool)
  http.post('*/v1/feedback', async ({ request }) => {
    const body = (await request.json()) as FeedbackRequest
    await delay(180)
    const contextHash = await computeContextHash(body.context)
    const response: FeedbackResponse = {
      feedback_id: crypto.randomUUID(),
      context_hash: contextHash,
      status: 'ACCEPTED',
      created_at: new Date().toISOString(),
    }

    if (body.request_id) {
      for (const entry of batchStore.values()) {
        const matched = entry.rows.find((r) => r.request_id === body.request_id)
        if (matched) {
          matched.flagged_feedback_id = response.feedback_id
        }
      }
    }

    return HttpResponse.json(response, { status: 201 })
  }),

  // 9. Policies GET & PUT (OpenAPI: DomainPolicyResponse[] and DomainPolicyUpsertRequest)
  http.get('*/v1/policies', async () => {
    await delay(100)
    return HttpResponse.json(policiesStore)
  }),

  http.put('*/v1/policies', async ({ request }) => {
    const payload = (await request.json()) as {
      name?: string
      preset?: PolicyPreset
      tau_intrinsic?: number
      tau_extrinsic?: number
      fail_mode?: FailMode
      is_default?: boolean
      description?: string | null
    }
    await delay(180)
    const now = new Date().toISOString()
    const targetName = payload.name?.trim() || 'default'
    const existingIdx = policiesStore.findIndex((p) => p.name === targetName)

    const updated: MockBackendPolicy = {
      policy_id:
        existingIdx >= 0 ? policiesStore[existingIdx].policy_id : crypto.randomUUID(),
      tenant_id: TENANT_ID,
      name: targetName,
      preset: payload.preset ?? 'BALANCED',
      tau_intrinsic: payload.tau_intrinsic ?? 0.45,
      tau_extrinsic: payload.tau_extrinsic ?? 0.55,
      fail_mode: payload.fail_mode ?? 'FAIL_CLOSED',
      is_default: payload.is_default ?? true,
      description: payload.description ?? null,
      created_at: existingIdx >= 0 ? policiesStore[existingIdx].created_at : now,
      updated_at: now,
    }

    if (existingIdx >= 0) {
      policiesStore[existingIdx] = updated
    } else {
      policiesStore = [updated, ...policiesStore]
    }
    return HttpResponse.json(updated)
  }),

  // 10. API Keys GET, POST, DELETE (OpenAPI: ApiKeyResponse[], ApiKeyCreateResponse, 204)
  http.get('*/v1/api-keys', async () => {
    await delay(100)
    return HttpResponse.json(apiKeysStore)
  }),

  http.post('*/v1/api-keys', async ({ request }) => {
    const body = (await request.json()) as { name: string; scopes?: string[] }
    await delay(200)
    const randomHex = Array.from(crypto.getRandomValues(new Uint8Array(18)))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('')
    const plaintextKey = `vh_live_${randomHex}`
    const now = new Date().toISOString()

    const item: MockBackendApiKey = {
      key_id: crypto.randomUUID(),
      tenant_id: TENANT_ID,
      name: body.name.trim() || 'API Key Doanh nghiệp',
      key_prefix: plaintextKey.slice(0, 16),
      scopes: body.scopes ?? [
        'guardrail:verify',
        'batches:read',
        'batches:write',
        'feedback:write',
        'policies:read',
      ],
      rate_limit_rps_override: null,
      is_active: true,
      expires_at: null,
      last_used_at: null,
      revoked_at: null,
      created_at: now,
    }

    apiKeysStore = [item, ...apiKeysStore]

    return HttpResponse.json({ ...item, api_key: plaintextKey }, { status: 201 })
  }),

  http.delete('*/v1/api-keys/:keyId', async ({ params }) => {
    const keyId = String(params.keyId)
    await delay(150)
    const found = apiKeysStore.find((k) => k.key_id === keyId)
    if (!found) {
      return HttpResponse.json({ detail: 'API key not found.' }, { status: 404 })
    }
    found.is_active = false
    found.revoked_at = new Date().toISOString()
    return new HttpResponse(null, { status: 204 })
  }),
]
