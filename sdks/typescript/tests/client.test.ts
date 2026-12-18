import test from 'node:test'
import assert from 'node:assert/strict'
import {
  ViHalluAuthError,
  ViHalluClient,
  ViHalluGuardrailError,
  computeContextHash,
} from '../src/index.js'

async function sampleResponseJson() {
  return {
    request_id: crypto.randomUUID(),
    verdict: 'BLOCK_INTRINSIC',
    overall_label: 'INTRINSIC',
    confidence: 0.91,
    probabilities: { no: 0.04, intrinsic: 0.91, extrinsic: 0.05 },
    claims: [
      {
        claim_index: 0,
        claim_text: 'Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.',
        char_span: [0, 41],
        label: 'INTRINSIC',
        probabilities: { no: 0.04, intrinsic: 0.91, extrinsic: 0.05 },
        evidence_spans: [
          {
            sentence_index: 0,
            text: 'Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.',
            char_span: [0, 41],
            retrieval_score: 0.95,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: true,
          date_mismatch: false,
          currency_mismatch: false,
          negation_flip: false,
          unmatched_entities: [],
          latency_ms: 1.1,
        },
        rewrite_hint: 'Sửa lãi suất thành 8,2%/năm.',
      },
    ],
    model_version: 'b2-evidence-onnx-v2.0',
    context_hash: await computeContextHash('Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.'),
    latency_ms: 35.2,
    cache_hit: false,
    created_at: new Date().toISOString(),
  }
}

test('computeContextHash chuẩn hóa đúng 5 bước', async () => {
  const h1 = await computeContextHash('  TP.  HCM\nĐiều 2.1  ')
  const h2 = await computeContextHash('tp. hcm điều 2.1')
  assert.equal(h1, h2)
  assert.equal(h1.length, 64)
})

test('verify() thành công và truyền đúng header X-API-Key', async () => {
  let capturedApiKey = ''
  const mockBody = await sampleResponseJson()

  const client = new ViHalluClient({
    baseUrl: 'http://127.0.0.1:8000',
    apiKey: 'vh_live_ts_key',
    fetchImpl: async (_input, init) => {
      const headers = init?.headers as Record<string, string>
      capturedApiKey = headers['X-API-Key']
      return new Response(JSON.stringify(mockBody), { status: 200 })
    },
  })

  const res = await client.verify({
    context: 'Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.',
    prompt: 'Lãi suất năm đầu?',
    response: 'Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.',
  })

  assert.equal(capturedApiKey, 'vh_live_ts_key')
  assert.equal(res.verdict, 'BLOCK_INTRINSIC')
  assert.equal(res.claims.length, 1)
  assert.equal(res.claims[0].symbolic_signals.numeric_mismatch, true)
})

test('retry 503 rồi thành công ở lần thử thứ 2', async () => {
  let attempts = 0
  const mockBody = await sampleResponseJson()

  const client = new ViHalluClient({
    apiKey: 'vh_live_retry',
    maxRetries: 2,
    retryDelayMs: 0,
    fetchImpl: async () => {
      attempts++
      if (attempts === 1) {
        return new Response('{"detail":"temporary busy"}', { status: 503 })
      }
      return new Response(JSON.stringify(mockBody), { status: 200 })
    },
  })

  const res = await client.verify({
    context: 'Ngữ cảnh',
    prompt: 'Hỏi',
    response: 'Đáp',
  })
  assert.equal(attempts, 2)
  assert.equal(res.verdict, 'BLOCK_INTRINSIC')
})

test('FAIL_OPEN trả PASS khi dịch vụ timeout', async () => {
  let attempts = 0
  const client = new ViHalluClient({
    apiKey: 'vh_live_open',
    timeoutMs: 30,
    maxRetries: 1,
    retryDelayMs: 0,
    failMode: 'FAIL_OPEN',
    fetchImpl: async (_input, init) => {
      attempts++
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const err = new Error('The operation was aborted')
          err.name = 'AbortError'
          reject(err)
        })
      })
    },
  })

  const res = await client.verify({
    context: 'Chính sách đổi trả 15 ngày.',
    prompt: 'Đổi trả bao lâu?',
    response: 'Đổi trả trong 15 ngày.',
  })

  assert.equal(attempts, 2)
  assert.equal(res.verdict, 'PASS')
  assert.equal(res.overall_label, 'NO')
  assert.equal(res.fallback_triggered, true)
  assert.equal(res.model_version, 'fallback-fail-open')
  assert.equal(res.context_hash.length, 64)
})

test('FAIL_CLOSED ném ViHalluGuardrailError theo mặc định khi lỗi 502', async () => {
  const client = new ViHalluClient({
    apiKey: 'vh_live_closed',
    maxRetries: 1,
    retryDelayMs: 0,
    failMode: 'FAIL_CLOSED',
    throwOnFailClosed: true,
    fetchImpl: async () => new Response('{"detail":"Bad Gateway"}', { status: 502 }),
  })

  await assert.rejects(
    () =>
      client.verify({
        context: 'Ngữ cảnh ngân hàng',
        prompt: 'Lãi suất?',
        response: '6,5%/năm',
      }),
    ViHalluGuardrailError,
  )
})

test('FAIL_CLOSED trả BLOCK_INTRINSIC khi cấu hình throwOnFailClosed=false', async () => {
  const client = new ViHalluClient({
    apiKey: 'vh_live_closed_block',
    maxRetries: 0,
    failMode: 'FAIL_CLOSED',
    throwOnFailClosed: false,
    fetchImpl: async () => {
      throw new Error('ECONNREFUSED')
    },
  })

  const res = await client.verify({
    context: 'Ngữ cảnh pháp lý',
    prompt: 'Thời hạn?',
    response: '15 ngày làm việc',
  })

  assert.equal(res.verdict, 'BLOCK_INTRINSIC')
  assert.equal(res.overall_label, 'INTRINSIC')
  assert.equal(res.fallback_triggered, true)
  assert.equal(res.model_version, 'fallback-fail-closed')
})

test('Lỗi xác thực 401 luôn ném ViHalluAuthError kể cả ở chế độ FAIL_OPEN', async () => {
  const client = new ViHalluClient({
    apiKey: 'vh_invalid',
    failMode: 'FAIL_OPEN',
    fetchImpl: async () => new Response('{"detail":"Invalid API key"}', { status: 401 }),
  })

  await assert.rejects(
    () => client.verify({ context: 'A', prompt: 'B', response: 'C' }),
    ViHalluAuthError,
  )
})

test('submitFeedback() trả về status ACCEPTED và context_hash 64 ký tự', async () => {
  const client = new ViHalluClient({
    apiKey: 'vh_live_fb',
    fetchImpl: async (_input, init) => {
      const body = JSON.parse(String(init?.body)) as { context: string }
      return new Response(
        JSON.stringify({
          feedback_id: crypto.randomUUID(),
          context_hash: await computeContextHash(body.context),
          status: 'ACCEPTED',
          created_at: new Date().toISOString(),
        }),
        { status: 201 },
      )
    },
  })

  const fb = await client.submitFeedback({
    context: 'Ngữ cảnh gốc',
    prompt: 'Câu hỏi',
    response: 'Phản hồi',
    predicted_label: 'EXTRINSIC',
    corrected_label: 'NO',
    claim_index: 0,
    notes: 'Đã đối chiếu tài liệu gốc',
  })

  assert.equal(fb.status, 'ACCEPTED')
  assert.equal(fb.context_hash.length, 64)
})
