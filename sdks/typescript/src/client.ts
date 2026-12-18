import {
  ViHalluAuthError,
  ViHalluGuardrailError,
  ViHalluRateLimitError,
} from './errors.js'
import type {
  FailMode,
  FeedbackRequest,
  FeedbackResponse,
  PolicyConfig,
  VerifyRequest,
  VerifyResponse,
  ViHalluClientConfig,
} from './types.js'

const RETRYABLE_STATUS = new Set([408, 429, 500, 502, 503, 504])

/**
 * Chuẩn hóa văn bản tạo context_hash theo đúng 5 bước khóa trong AGENTS.md:
 * 1) NFKC -> 2) lowercase -> 3) gộp khoảng trắng -> 4) strip -> 5) SHA-256
 */
export async function computeContextHash(rawContext: string): Promise<string> {
  const normalized = rawContext
    .normalize('NFKC')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim()

  const bytes = new TextEncoder().encode(normalized)
  const digest = await crypto.subtle.digest('SHA-256', bytes)
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
}

function sleep(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  return new Promise((resolve) => setTimeout(resolve, ms))
}

export class ViHalluClient {
  private readonly baseUrl: string
  private readonly apiKey: string
  private readonly timeoutMs: number
  private readonly maxRetries: number
  private readonly retryDelayMs: number
  private readonly failMode: FailMode
  private readonly throwOnFailClosed: boolean
  private readonly defaultPolicy: PolicyConfig
  private readonly defaultModelVersion: string
  private readonly fetchImpl: typeof fetch

  constructor(config: ViHalluClientConfig) {
    this.baseUrl = (config.baseUrl ?? 'http://127.0.0.1:8000').replace(/\/$/, '')
    this.apiKey = config.apiKey
    this.timeoutMs = config.timeoutMs ?? 5000
    this.maxRetries = Math.max(0, config.maxRetries ?? 2)
    this.retryDelayMs = Math.max(0, config.retryDelayMs ?? 250)
    this.failMode = config.failMode ?? 'FAIL_OPEN'
    this.throwOnFailClosed = config.throwOnFailClosed ?? true
    this.defaultPolicy = config.defaultPolicy ?? {
      preset: 'BALANCED',
      tau_intrinsic: 0.45,
      tau_extrinsic: 0.55,
    }
    this.defaultModelVersion = config.defaultModelVersion ?? 'b2-evidence-onnx-v2.0'
    this.fetchImpl = config.fetchImpl ?? globalThis.fetch
  }

  private async postWithRetry<T>(path: string, payload: unknown): Promise<T> {
    const url = `${this.baseUrl}${path}`
    let lastStatus: number | undefined
    let lastErr: unknown

    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      const controller = new AbortController()
      const timer = setTimeout(() => controller.abort(), this.timeoutMs)

      try {
        const res = await this.fetchImpl(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Accept: 'application/json',
            'X-API-Key': this.apiKey,
            'User-Agent': 'vihallu-ts-sdk/2.0.0',
          },
          body: JSON.stringify(payload),
          signal: controller.signal,
        })

        lastStatus = res.status

        if (res.ok) {
          return (await res.json()) as T
        }

        if (res.status === 401 || res.status === 403) {
          throw new ViHalluAuthError(
            `Xác thực X-API-Key thất bại (HTTP ${res.status}).`,
            res.status,
          )
        }

        const detail = (await res.text()).slice(0, 300)

        if (res.status === 429 && attempt === this.maxRetries) {
          throw new ViHalluRateLimitError(
            `Vượt hạn mức tốc độ hoặc quota tháng (HTTP 429): ${detail}`,
          )
        }

        if (RETRYABLE_STATUS.has(res.status) && attempt < this.maxRetries) {
          await sleep(this.retryDelayMs * 2 ** attempt)
          continue
        }

        throw new ViHalluGuardrailError(`ViHallu API trả về HTTP ${res.status}: ${detail}`, {
          statusCode: res.status,
        })
      } catch (err) {
        if (err instanceof ViHalluAuthError || err instanceof ViHalluRateLimitError) {
          throw err
        }
        if (err instanceof ViHalluGuardrailError) {
          throw err
        }

        lastErr = err
        if (attempt < this.maxRetries) {
          await sleep(this.retryDelayMs * 2 ** attempt)
          continue
        }

        const reason =
          err instanceof Error && err.name === 'AbortError'
            ? `Quá thời gian chờ (${this.timeoutMs} ms)`
            : err instanceof Error
              ? err.message
              : String(err)

        throw new ViHalluGuardrailError(
          `Không thể kết nối ViHallu Guardrail sau ${this.maxRetries + 1} lần thử: ${reason}`,
          { statusCode: lastStatus, cause: err },
        )
      } finally {
        clearTimeout(timer)
      }
    }

    throw new ViHalluGuardrailError('Yêu cầu ViHallu thất bại không xác định.', {
      statusCode: lastStatus,
      cause: lastErr,
    })
  }

  /**
   * Kiểm chứng đầu ra LLM ở cấp độ mệnh đề qua `POST /v1/guardrail/verify`.
   */
  async verify(
    request: VerifyRequest,
    override?: { failMode?: FailMode },
  ): Promise<VerifyResponse> {
    const effectiveFailMode = override?.failMode ?? this.failMode
    const started = performance.now()
    const payload: VerifyRequest = {
      context: request.context.trim(),
      prompt: request.prompt.trim(),
      response: request.response.trim(),
      model_version: request.model_version ?? this.defaultModelVersion,
      policy: request.policy ?? this.defaultPolicy,
      options: {
        return_evidence_spans: request.options?.return_evidence_spans ?? true,
        return_rewrite_hint: request.options?.return_rewrite_hint ?? true,
        mask_pii_in_log: request.options?.mask_pii_in_log ?? true,
        bypass_cache: request.options?.bypass_cache ?? false,
      },
    }

    try {
      return await this.postWithRetry<VerifyResponse>('/v1/guardrail/verify', payload)
    } catch (err) {
      if (err instanceof ViHalluAuthError) {
        throw err
      }

      const latencyMs = Number((performance.now() - started).toFixed(2))
      const contextHash = await computeContextHash(request.context)
      const createdAt = new Date().toISOString()
      const reason = err instanceof Error ? err.message : String(err)

      if (effectiveFailMode === 'FAIL_OPEN') {
        return {
          request_id: crypto.randomUUID(),
          verdict: 'PASS',
          overall_label: 'NO',
          confidence: 0.0,
          probabilities: { no: 1.0, intrinsic: 0.0, extrinsic: 0.0 },
          claims: [],
          model_version: 'fallback-fail-open',
          context_hash: contextHash,
          latency_ms: latencyMs,
          cache_hit: false,
          created_at: createdAt,
          fallback_triggered: true,
          fallback_reason: reason,
        }
      }

      if (this.throwOnFailClosed) {
        if (err instanceof ViHalluGuardrailError) {
          throw err
        }
        throw new ViHalluGuardrailError(
          `FAIL_CLOSED kích hoạt chặn phản hồi do sự cố dịch vụ: ${reason}`,
          { cause: err },
        )
      }

      return {
        request_id: crypto.randomUUID(),
        verdict: 'BLOCK_INTRINSIC',
        overall_label: 'INTRINSIC',
        confidence: 1.0,
        probabilities: { no: 0.0, intrinsic: 1.0, extrinsic: 0.0 },
        claims: [],
        model_version: 'fallback-fail-closed',
        context_hash: contextHash,
        latency_ms: latencyMs,
        cache_hit: false,
        created_at: createdAt,
        fallback_triggered: true,
        fallback_reason: reason,
      }
    }
  }

  /**
   * Gửi phản hồi sửa nhãn về `POST /v1/feedback`.
   */
  async submitFeedback(request: FeedbackRequest): Promise<FeedbackResponse> {
    return this.postWithRetry<FeedbackResponse>('/v1/feedback', request)
  }
}
