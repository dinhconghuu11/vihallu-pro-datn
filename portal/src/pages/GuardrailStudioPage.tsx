import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Database,
  FileSearch,
  Flag,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  Zap,
} from 'lucide-react'
import type {
  ClaimResult,
  EvidenceSpan,
  HallucinationLabel,
  PolicyConfig,
  PolicyPreset,
} from '../types/contracts'
import { HALLUCINATION_LABELS } from '../types/contracts'
import {
  getModelsCatalog,
  getRandomViHalluSample,
  predictSingle,
  submitFeedback,
  type ModelCatalogItem,
  type PredictResponse,
} from '../lib/api'
import {
  clampThreshold,
  createPolicyFromPreset,
  labelMeta,
  simulatePolicyOnClaims,
  verdictMeta,
} from '../lib/policy'

interface TextSegment {
  text: string
  start: number
  end: number
  highlight?: {
    id: string
    kind: 'active-evidence' | 'passive-evidence'
    evidence: EvidenceSpan
  }
}

function buildContextSegments(
  rawContext: string,
  allClaims: ClaimResult[],
  activeClaimIndex: number | null,
): TextSegment[] {
  if (!rawContext) return []

  const activeClaim =
    activeClaimIndex !== null
      ? allClaims.find((c) => c.claim_index === activeClaimIndex) ?? null
      : null

  const candidateSpans: Array<{
    id: string
    start: number
    end: number
    kind: 'active-evidence' | 'passive-evidence'
    evidence: EvidenceSpan
  }> = []

  if (activeClaim && activeClaim.evidence_spans.length > 0) {
    activeClaim.evidence_spans.forEach((ev, idx) => {
      const start = Math.max(0, Math.min(rawContext.length, ev.char_span[0]))
      const end = Math.max(start, Math.min(rawContext.length, ev.char_span[1]))
      if (end > start) {
        candidateSpans.push({
          id: `active-ev-${activeClaim.claim_index}-${idx}`,
          start,
          end,
          kind: 'active-evidence',
          evidence: ev,
        })
      }
    })
  } else {
    allClaims.forEach((claim) => {
      claim.evidence_spans.forEach((ev, idx) => {
        const start = Math.max(0, Math.min(rawContext.length, ev.char_span[0]))
        const end = Math.max(start, Math.min(rawContext.length, ev.char_span[1]))
        if (end > start) {
          candidateSpans.push({
            id: `passive-ev-${claim.claim_index}-${idx}`,
            start,
            end,
            kind: 'passive-evidence',
            evidence: ev,
          })
        }
      })
    })
  }

  candidateSpans.sort((a, b) => a.start - b.start || b.end - a.end)
  const nonOverlapping: typeof candidateSpans = []
  let cursor = 0
  for (const sp of candidateSpans) {
    if (sp.start >= cursor) {
      nonOverlapping.push(sp)
      cursor = sp.end
    }
  }

  const segments: TextSegment[] = []
  let pos = 0
  for (const sp of nonOverlapping) {
    if (sp.start > pos) {
      segments.push({ text: rawContext.slice(pos, sp.start), start: pos, end: sp.start })
    }
    segments.push({
      text: rawContext.slice(sp.start, sp.end),
      start: sp.start,
      end: sp.end,
      highlight: { id: sp.id, kind: sp.kind, evidence: sp.evidence },
    })
    pos = sp.end
  }
  if (pos < rawContext.length) {
    segments.push({ text: rawContext.slice(pos), start: pos, end: rawContext.length })
  }
  return segments
}

interface ResponseSegment {
  text: string
  claim?: ClaimResult
}

function buildResponseSegments(rawResponse: string, claims: ClaimResult[]): ResponseSegment[] {
  if (!rawResponse) return []
  const sorted = [...claims].sort((a, b) => a.char_span[0] - b.char_span[0])
  const segments: ResponseSegment[] = []
  let pos = 0
  for (const claim of sorted) {
    const start = Math.max(pos, Math.min(rawResponse.length, claim.char_span[0]))
    const end = Math.max(start, Math.min(rawResponse.length, claim.char_span[1]))
    if (start > pos) {
      segments.push({ text: rawResponse.slice(pos, start) })
    }
    if (end > start) {
      segments.push({ text: rawResponse.slice(start, end), claim })
      pos = end
    }
  }
  if (pos < rawResponse.length) {
    segments.push({ text: rawResponse.slice(pos) })
  }
  return segments
}

export function GuardrailStudioPage() {
  const [contextText, setContextText] = useState<string>('')
  const [promptText, setPromptText] = useState<string>('')
  const [responseText, setResponseText] = useState<string>('')
  const [sampleInfo, setSampleInfo] = useState<{ id: string; gt: HallucinationLabel } | null>(null)

  const [models, setModels] = useState<ModelCatalogItem[]>([])
  const [selectedModelId, setSelectedModelId] = useState<string>('b0_tfidf_svm')

  const [policy, setPolicy] = useState<PolicyConfig>(createPolicyFromPreset('BALANCED'))
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [isLoading, setIsLoading] = useState<boolean>(false)
  const [loadingSample, setLoadingSample] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const [selectedClaimIndex, setSelectedClaimIndex] = useState<number | null>(null)
  const [hoveredClaimIndex, setHoveredClaimIndex] = useState<number | null>(null)
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  const [feedbackOpenIndex, setFeedbackOpenIndex] = useState<number | null>(null)
  const [feedbackTargetLabel, setFeedbackTargetLabel] = useState<HallucinationLabel>('NO')
  const [feedbackNote, setFeedbackNote] = useState<string>('')
  const [submittedClaims, setSubmittedClaims] = useState<Record<number, string>>({})
  const [submittingFeedback, setSubmittingFeedback] = useState<boolean>(false)

  const evidenceRefs = useRef<Record<string, HTMLSpanElement | null>>({})
  const activeClaimIndex = hoveredClaimIndex ?? selectedClaimIndex

  useEffect(() => {
    void (async () => {
      try {
        const catalog = await getModelsCatalog()
        setModels(catalog.models)
        if (catalog.active_default_model) {
          setSelectedModelId(catalog.active_default_model)
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Không thể tải danh sách mô hình.')
      }
    })()
  }, [])

  const runVerification = async (
    ctx: string,
    prm: string,
    resp: string,
    pol: PolicyConfig,
    modelId: string,
  ) => {
    if (!ctx.trim() || !prm.trim() || !resp.trim()) {
      setError('Vui lòng nhập đầy đủ Context, Prompt và Response trước khi kiểm chứng.')
      return
    }
    setIsLoading(true)
    setError(null)
    setSubmittedClaims({})
    setFeedbackOpenIndex(null)
    try {
      const data = await predictSingle({
        context: ctx,
        prompt: prm,
        response: resp,
        model_id: modelId,
        policy: pol,
      })
      setResult(data)
      const firstIssue = data.claims.find((c) => c.label !== 'NO') ?? data.claims[0] ?? null
      setSelectedClaimIndex(firstIssue ? firstIssue.claim_index : null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lỗi gọi API /api/predict.')
    } finally {
      setIsLoading(false)
    }
  }

  const handleLoadViHalluSample = async () => {
    setLoadingSample(true)
    setError(null)
    try {
      const sample = await getRandomViHalluSample()
      setContextText(sample.context)
      setPromptText(sample.prompt)
      setResponseText(sample.response)
      setSampleInfo({ id: sample.id, gt: sample.ground_truth_label })
      await runVerification(sample.context, sample.prompt, sample.response, policy, selectedModelId)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể nạp mẫu từ bộ dữ liệu ViHallu.')
    } finally {
      setLoadingSample(false)
    }
  }

  const simulated = useMemo(() => {
    if (!result) return null
    return simulatePolicyOnClaims(result.claims, result.probabilities, policy)
  }, [result, policy])

  const effectiveClaims = simulated?.claims ?? []
  const effectiveVerdict = simulated?.verdict ?? result?.verdict ?? 'PASS'
  const effectiveLabel = simulated?.overall_label ?? result?.label ?? 'NO'
  const effectiveConfidence = simulated?.confidence ?? result?.confidence ?? 0
  const isSimulatedDiverged =
    result !== null && simulated !== null && simulated.verdict !== result.verdict

  const contextSegments = useMemo(
    () => buildContextSegments(contextText, effectiveClaims, activeClaimIndex),
    [contextText, effectiveClaims, activeClaimIndex],
  )

  const responseSegments = useMemo(
    () => buildResponseSegments(responseText, effectiveClaims),
    [responseText, effectiveClaims],
  )

  useEffect(() => {
    if (activeClaimIndex === null) return
    const firstEvidenceKey = `active-ev-${activeClaimIndex}-0`
    const el = evidenceRefs.current[firstEvidenceKey]
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  }, [activeClaimIndex, contextSegments])

  const handlePresetChange = (preset: PolicyPreset) => {
    setPolicy((prev) => createPolicyFromPreset(preset, prev))
  }

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      setCopiedKey(id)
      setTimeout(() => setCopiedKey(null), 1600)
    } catch {
      // ignore clipboard errors
    }
  }

  const handleOpenFeedback = (claim: ClaimResult) => {
    setFeedbackOpenIndex(claim.claim_index)
    setFeedbackTargetLabel(claim.label === 'NO' ? 'INTRINSIC' : 'NO')
    setFeedbackNote('')
  }

  const handleSendFeedback = async (claim: ClaimResult) => {
    setSubmittingFeedback(true)
    try {
      const fb = await submitFeedback({
        request_id: result?.request_id ?? null,
        context: contextText,
        prompt: promptText,
        response: responseText,
        predicted_label: claim.label,
        corrected_label: feedbackTargetLabel,
        claim_index: claim.claim_index,
        notes: feedbackNote.trim() || 'Báo sai từ màn hình Kiểm tra đơn lẻ',
      })
      setSubmittedClaims((prev) => ({ ...prev, [claim.claim_index]: fb.feedback_id }))
      setFeedbackOpenIndex(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể gửi phản hồi.')
    } finally {
      setSubmittingFeedback(false)
    }
  }

  const vMeta = verdictMeta(effectiveVerdict)
  const activeClaim = effectiveClaims.find((c) => c.claim_index === activeClaimIndex) ?? null
  const evSignals = result?.evidence_signals

  return (
    <div className="space-y-5">
      {/* Khối nhập liệu thật + chọn model + nút Nạp 1 mẫu từ ViHallu */}
      <section className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-[#09090B]">
              Kiểm chứng ảo giác đơn lẻ (Model thật · Claim-Level Evidence)
            </h2>
            <p className="text-xs text-[#52525B]">
              Nhập trực tiếp ngữ cảnh, câu hỏi và câu trả lời LLM hoặc nạp 1 mẫu thực từ tập <code className="font-mono text-sky-600">vihallu-train.csv</code>.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Chọn mô hình suy luận"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-[#09090B] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/25"
            >
              {models.length === 0 ? (
                <option value="b0_tfidf_svm">b0_tfidf_svm (CPU)</option>
              ) : (
                models.map((m) => (
                  <option key={m.model_id} value={m.model_id} disabled={m.status !== 'ready'}>
                    {m.model_id} — {m.status === 'ready' ? 'Sẵn sàng' : 'Chờ train Colab'}
                  </option>
                ))
              )}
            </select>

            <button
              type="button"
              disabled={loadingSample || isLoading}
              onClick={() => void handleLoadViHalluSample()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-sky-700 transition hover:bg-sky-100 disabled:opacity-50"
            >
              <Database className="h-3.5 w-3.5" />
              {loadingSample ? 'Đang nạp...' : 'Nạp 1 mẫu từ ViHallu'}
            </button>

            <button
              type="button"
              disabled={isLoading || !contextText.trim() || !promptText.trim() || !responseText.trim()}
              onClick={() =>
                void runVerification(contextText, promptText, responseText, policy, selectedModelId)
              }
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-sky-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500/40 disabled:opacity-50"
            >
              {isLoading ? (
                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Kiểm chứng ngay
            </button>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 lg:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between">
              <label className="text-xs font-semibold text-[#09090B]">
                Ngữ cảnh nguồn (Context gốc)
              </label>
              {sampleInfo && (
                <span className="rounded bg-[#F8FAFC] px-2 py-0.5 font-mono text-[10px] text-[#52525B] ring-1 ring-[#E4E4E7]">
                  ViHallu ID: {sampleInfo.id.slice(0, 8)} · Nhãn gốc: {sampleInfo.gt}
                </span>
              )}
            </div>
            <textarea
              rows={5}
              value={contextText}
              onChange={(e) => {
                setSampleInfo(null)
                setContextText(e.target.value)
              }}
              placeholder="Dán đoạn văn bản gốc (tài liệu tham chiếu) vào đây..."
              className="w-full rounded-lg border border-zinc-300 bg-white p-2.5 text-xs leading-relaxed text-[#09090B] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/25"
            />
          </div>
          <div className="space-y-2.5">
            <div>
              <label className="mb-1 block text-xs font-semibold text-[#09090B]">
                Câu hỏi người dùng (Prompt)
              </label>
              <input
                type="text"
                value={promptText}
                onChange={(e) => {
                  setSampleInfo(null)
                  setPromptText(e.target.value)
                }}
                placeholder="Nhập câu hỏi gửi tới LLM..."
                className="w-full rounded-lg border border-zinc-300 bg-white px-2.5 py-2 text-xs text-[#09090B] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/25"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-semibold text-[#09090B]">
                Phản hồi từ LLM cần kiểm chứng (Response)
              </label>
              <textarea
                rows={3}
                value={responseText}
                onChange={(e) => {
                  setSampleInfo(null)
                  setResponseText(e.target.value)
                }}
                placeholder="Dán câu trả lời của LLM cần kiểm tra tính trung thực..."
                className="w-full rounded-lg border border-zinc-300 bg-white p-2.5 text-xs leading-relaxed text-[#09090B] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/25"
              />
            </div>
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Bảng Phán quyết tổng hợp + Threshold Simulator */}
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className={`rounded-xl border p-4 xl:col-span-7 ${vMeta.bannerClass}`}>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="mt-0.5 rounded-lg bg-white/85 p-2 shadow-2xs">
                {effectiveVerdict === 'BLOCK_INTRINSIC' ? (
                  <ShieldAlert className="h-6 w-6 text-rose-600" />
                ) : effectiveVerdict === 'WARN_EXTRINSIC' ? (
                  <AlertTriangle className="h-6 w-6 text-amber-600" />
                ) : (
                  <ShieldCheck className="h-6 w-6 text-emerald-600" />
                )}
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-xs font-bold ${vMeta.badgeClass}`}
                  >
                    {result ? effectiveLabel : 'CHỜ KIỂM CHỨNG'}
                  </span>
                  <span className="text-sm font-bold">
                    {result ? vMeta.label : 'Nhập dữ liệu hoặc bấm "Nạp 1 mẫu từ ViHallu"'}
                  </span>
                  {isSimulatedDiverged && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-sky-500 px-2 py-0.5 text-[10px] font-semibold text-white">
                      <Sliders className="h-3 w-3" /> Mô phỏng ngưỡng
                    </span>
                  )}
                </div>

                {/* Xác suất 3 lớp từ model thật */}
                {result && (
                  <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[11px]">
                    <span className="rounded bg-white/85 px-2 py-0.5 font-mono font-semibold text-emerald-800">
                      NO: {(result.probabilities.no * 100).toFixed(1)}%
                    </span>
                    <span className="rounded bg-white/85 px-2 py-0.5 font-mono font-semibold text-rose-800">
                      INTRINSIC: {(result.probabilities.intrinsic * 100).toFixed(1)}%
                    </span>
                    <span className="rounded bg-white/85 px-2 py-0.5 font-mono font-semibold text-amber-800">
                      EXTRINSIC: {(result.probabilities.extrinsic * 100).toFixed(1)}%
                    </span>
                  </div>
                )}
              </div>
            </div>

            <div className="text-right">
              <div className="text-[11px] font-medium uppercase tracking-wider opacity-75">
                Độ tin cậy
              </div>
              <div className="font-mono text-2xl font-bold">
                {result ? `${(effectiveConfidence * 100).toFixed(1)}%` : '--'}
              </div>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-black/10 pt-3 text-[11px]">
            <span className="inline-flex items-center gap-1 rounded-md bg-white/85 px-2 py-1 font-mono text-[#09090B]">
              <Zap className="h-3 w-3 text-sky-500" />
              {result ? `${result.latency_ms} ms` : '--'}
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-white/85 px-2 py-1 font-mono text-[#09090B]">
              <Cpu className="h-3 w-3 text-[#52525B]" />
              {result?.model_id ?? selectedModelId}
            </span>
            {result?.context_hash && (
              <button
                type="button"
                onClick={() => void handleCopy('ctx-hash', result.context_hash)}
                className="ml-auto inline-flex items-center gap-1 rounded-md bg-white/85 px-2 py-1 font-mono text-[#09090B] hover:bg-white"
              >
                #{result.context_hash.slice(0, 12)}
                {copiedKey === 'ctx-hash' ? (
                  <Check className="h-3 w-3 text-emerald-600" />
                ) : (
                  <Copy className="h-3 w-3 text-[#52525B]" />
                )}
              </button>
            )}
          </div>
        </div>

        {/* Threshold Simulator */}
        <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs xl:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <Sliders className="h-4 w-4 text-sky-500" />
              <h3 className="text-xs font-bold uppercase tracking-wide text-[#09090B]">
                Threshold Simulator (Tức thì)
              </h3>
            </div>
            <div className="flex rounded-lg border border-[#E4E4E7] bg-[#F8FAFC] p-0.5">
              {(['STRICT', 'BALANCED', 'CUSTOM'] as PolicyPreset[]).map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => handlePresetChange(preset)}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition ${
                    policy.preset === preset
                      ? 'bg-sky-500 text-white shadow-2xs'
                      : 'text-[#52525B] hover:text-[#09090B]'
                  }`}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-3.5 space-y-3">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor="tau-intrinsic-slider" className="font-medium text-[#09090B]">
                  Ngưỡng chặn <code className="font-mono text-rose-700">tau_intrinsic</code>
                </label>
                <span className="rounded bg-rose-50 px-1.5 py-0.5 font-mono text-xs font-bold text-rose-700">
                  {policy.tau_intrinsic.toFixed(2)}
                </span>
              </div>
              <input
                id="tau-intrinsic-slider"
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={policy.tau_intrinsic}
                onChange={(e) =>
                  setPolicy((prev) => ({
                    ...prev,
                    preset: 'CUSTOM',
                    tau_intrinsic: clampThreshold(parseFloat(e.target.value)),
                  }))
                }
                className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-rose-200 accent-rose-600"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor="tau-extrinsic-slider" className="font-medium text-[#09090B]">
                  Ngưỡng cảnh báo <code className="font-mono text-amber-700">tau_extrinsic</code>
                </label>
                <span className="rounded bg-amber-50 px-1.5 py-0.5 font-mono text-xs font-bold text-amber-700">
                  {policy.tau_extrinsic.toFixed(2)}
                </span>
              </div>
              <input
                id="tau-extrinsic-slider"
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={policy.tau_extrinsic}
                onChange={(e) =>
                  setPolicy((prev) => ({
                    ...prev,
                    preset: 'CUSTOM',
                    tau_extrinsic: clampThreshold(parseFloat(e.target.value)),
                  }))
                }
                className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-amber-200 accent-amber-500"
              />
            </div>
          </div>
        </div>
      </section>

      {/* Evidence Signals Panel */}
      {evSignals && (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[#E4E4E7] bg-white p-3.5 shadow-xs">
            <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[#52525B]">
              Contradiction Score
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-rose-700">
              {(evSignals.contradiction_score * 100).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-xl border border-[#E4E4E7] bg-white p-3.5 shadow-xs">
            <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[#52525B]">
              Semantic Similarity
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-sky-600">
              {(evSignals.semantic_similarity * 100).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-xl border border-[#E4E4E7] bg-white p-3.5 shadow-xs">
            <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[#52525B]">
              Novel Token Ratio
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-amber-700">
              {(evSignals.novel_token_ratio * 100).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-xl border border-[#E4E4E7] bg-white p-3.5 shadow-xs">
            <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[#52525B]">
              New Entities ({evSignals.new_entities.length})
            </div>
            <div className="mt-1 truncate font-mono text-xs font-semibold text-[#09090B]">
              {evSignals.new_entities.length > 0 ? evSignals.new_entities.join(', ') : 'Không phát hiện'}
            </div>
          </div>
        </section>
      )}

      {/* Bố cục 2 cột: Trái = Context gốc char_span | Phải = Response mệnh đề */}
      {result && (
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="flex flex-col rounded-xl border border-[#E4E4E7] bg-white shadow-xs lg:col-span-6">
            <div className="flex items-center justify-between border-b border-zinc-100 px-4 py-3">
              <div className="flex items-center gap-2">
                <FileSearch className="h-4 w-4 text-sky-500" />
                <h3 className="text-sm font-bold text-[#09090B]">
                  Ngữ cảnh nguồn & Câu bằng chứng (char_span)
                </h3>
              </div>
              <span className="rounded-md bg-[#F8FAFC] px-2 py-0.5 font-mono text-[11px] text-[#52525B] ring-1 ring-[#E4E4E7]">
                {contextText.length} ký tự
              </span>
            </div>

            <div className="custom-scrollbar max-h-[520px] flex-1 overflow-y-auto px-5 py-4">
              <div className="whitespace-pre-wrap text-[13.5px] leading-7 text-[#09090B]">
                {contextSegments.map((seg, idx) => {
                  if (!seg.highlight) return <span key={idx}>{seg.text}</span>
                  const isActive = seg.highlight.kind === 'active-evidence'
                  return (
                    <span
                      key={seg.highlight.id}
                      ref={(el) => {
                        evidenceRefs.current[seg.highlight!.id] = el
                      }}
                      title={`Câu #${seg.highlight.evidence.sentence_index} · RRF ${seg.highlight.evidence.retrieval_score.toFixed(2)} · char_span [${seg.start}, ${seg.end})`}
                      className={`rounded px-1 py-0.5 transition-all duration-200 ${
                        isActive
                          ? 'bg-sky-100 text-[#09090B] ring-2 ring-sky-500 evidence-active font-medium'
                          : 'bg-sky-50 text-[#09090B] underline decoration-sky-400 decoration-dotted underline-offset-4'
                      }`}
                    >
                      {seg.text}
                    </span>
                  )
                })}
              </div>
            </div>

            <div className="border-t border-zinc-100 bg-[#F8FAFC] px-4 py-2.5">
              {activeClaim && activeClaim.evidence_spans.length > 0 ? (
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#52525B]">
                  <span className="font-semibold text-sky-600">
                    Bằng chứng Mệnh đề #{activeClaim.claim_index + 1}:
                  </span>
                  {activeClaim.evidence_spans.map((ev, idx) => (
                    <span
                      key={idx}
                      className="rounded border border-sky-200 bg-white px-2 py-0.5 font-mono text-[11px] text-[#09090B]"
                    >
                      Câu #{ev.sentence_index} · [{ev.char_span[0]}, {ev.char_span[1]}) · score{' '}
                      {ev.retrieval_score.toFixed(2)}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-[11px] text-[#52525B]">
                  Di chuột hoặc bấm vào mệnh đề bên phải để bôi sáng vùng bằng chứng tương ứng.
                </p>
              )}
            </div>
          </div>

          <div className="flex flex-col space-y-4 lg:col-span-6">
            <div className="rounded-xl border border-[#E4E4E7] bg-white shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 px-4 py-3">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-sky-500" />
                  <h3 className="text-sm font-bold text-[#09090B]">
                    Phản hồi LLM — Phân tích cấp độ mệnh đề
                  </h3>
                </div>
                <div className="flex items-center gap-1.5 text-[10px] font-semibold">
                  <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-emerald-800">NO</span>
                  <span className="rounded bg-rose-100 px-1.5 py-0.5 text-rose-800">INTRINSIC</span>
                  <span className="rounded bg-amber-100 px-1.5 py-0.5 text-amber-800">EXTRINSIC</span>
                </div>
              </div>

              <div className="px-5 py-4 text-[13.5px] leading-7 text-[#09090B]">
                {responseSegments.map((seg, idx) => {
                  if (!seg.claim) return <span key={idx}>{seg.text}</span>
                  const claim = seg.claim
                  const meta = labelMeta(claim.label)
                  const isSelected = activeClaimIndex === claim.claim_index
                  return (
                    <span
                      key={`claim-span-${claim.claim_index}`}
                      role="button"
                      tabIndex={0}
                      onMouseEnter={() => setHoveredClaimIndex(claim.claim_index)}
                      onMouseLeave={() => setHoveredClaimIndex(null)}
                      onClick={() => setSelectedClaimIndex(claim.claim_index)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault()
                          setSelectedClaimIndex(claim.claim_index)
                        }
                      }}
                      className={`cursor-pointer rounded px-1 py-0.5 transition ${
                        isSelected ? meta.activeClass : meta.highlightClass
                      }`}
                    >
                      {seg.text}
                    </span>
                  )
                })}
              </div>
            </div>

            <div className="custom-scrollbar max-h-[380px] space-y-3 overflow-y-auto pr-1">
              {effectiveClaims.map((claim) => {
                const meta = labelMeta(claim.label)
                const isSelected = activeClaimIndex === claim.claim_index
                const sig = claim.symbolic_signals
                const activeSignals: string[] = []
                if (sig.numeric_mismatch) activeSignals.push('numeric_mismatch')
                if (sig.date_mismatch) activeSignals.push('date_mismatch')
                if (sig.currency_mismatch) activeSignals.push('currency_mismatch')
                if (sig.negation_flip) activeSignals.push('negation_flip')

                return (
                  <div
                    key={claim.claim_index}
                    onMouseEnter={() => setHoveredClaimIndex(claim.claim_index)}
                    onMouseLeave={() => setHoveredClaimIndex(null)}
                    onClick={() => setSelectedClaimIndex(claim.claim_index)}
                    className={`cursor-pointer rounded-xl border bg-white p-3.5 transition ${
                      isSelected
                        ? 'border-sky-500 shadow-sm ring-2 ring-sky-500/25'
                        : 'border-[#E4E4E7] hover:border-sky-300'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="rounded bg-[#F8FAFC] px-1.5 py-0.5 font-mono text-[11px] font-bold text-[#09090B] ring-1 ring-[#E4E4E7]">
                          #{claim.claim_index + 1}
                        </span>
                        <span className={`rounded-md border px-2 py-0.5 text-[11px] font-bold ${meta.chipClass}`}>
                          {meta.vi}
                        </span>
                        <span className="font-mono text-[10px] text-[#52525B]">
                          [{claim.char_span[0]}, {claim.char_span[1]})
                        </span>
                      </div>

                      {submittedClaims[claim.claim_index] ? (
                        <span className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
                          <CheckCircle2 className="h-3 w-3" /> Đã gửi báo sai
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            handleOpenFeedback(claim)
                          }}
                          className="inline-flex items-center gap-1 rounded-md border border-[#E4E4E7] px-2 py-0.5 text-[11px] font-medium text-[#52525B] hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700"
                        >
                          <Flag className="h-3 w-3" /> Báo sai
                        </button>
                      )}
                    </div>

                    <p className="mt-2 text-xs leading-relaxed text-[#09090B]">“{claim.claim_text}”</p>

                    <div className="mt-2 flex flex-wrap items-center gap-1.5">
                      {activeSignals.map((s) => (
                        <span
                          key={s}
                          className="rounded border border-rose-200 bg-rose-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-rose-700"
                        >
                          {s}
                        </span>
                      ))}
                      {sig.unmatched_entities.map((ent) => (
                        <span
                          key={ent}
                          className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800"
                        >
                          unmatched: {ent}
                        </span>
                      ))}
                    </div>

                    {claim.rewrite_hint && (
                      <div className="mt-2.5 rounded-lg border border-sky-200 bg-sky-50/80 p-2.5 text-xs text-[#09090B]">
                        <span className="block text-[10px] font-bold uppercase tracking-wide text-sky-700">
                          Gợi ý hiệu chỉnh
                        </span>
                        {claim.rewrite_hint}
                      </div>
                    )}

                    {feedbackOpenIndex === claim.claim_index && (
                      <div
                        onClick={(e) => e.stopPropagation()}
                        className="mt-3 rounded-lg border border-[#E4E4E7] bg-[#F8FAFC] p-3"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-[#09090B]">
                            Gắn nhãn đúng vào Feedback Pool
                          </span>
                          <div className="flex gap-1">
                            {HALLUCINATION_LABELS.map((lbl) => (
                              <button
                                key={lbl}
                                type="button"
                                onClick={() => setFeedbackTargetLabel(lbl)}
                                className={`rounded px-2 py-0.5 text-[11px] font-semibold ${
                                  feedbackTargetLabel === lbl
                                    ? 'bg-sky-500 text-white'
                                    : 'border border-[#E4E4E7] bg-white text-[#09090B]'
                                }`}
                              >
                                {lbl}
                              </button>
                            ))}
                          </div>
                        </div>
                        <div className="mt-2 flex gap-2">
                          <input
                            type="text"
                            value={feedbackNote}
                            onChange={(e) => setFeedbackNote(e.target.value)}
                            placeholder="Ghi chú kiểm định (tùy chọn)..."
                            className="flex-1 rounded-md border border-zinc-300 bg-white px-2.5 py-1 text-xs text-[#09090B] focus:border-sky-500 focus:outline-none"
                          />
                          <button
                            type="button"
                            disabled={submittingFeedback}
                            onClick={() => void handleSendFeedback(claim)}
                            className="rounded-md bg-sky-500 px-3 py-1 text-xs font-semibold text-white hover:bg-sky-600 disabled:opacity-50"
                          >
                            Gửi
                          </button>
                          <button
                            type="button"
                            onClick={() => setFeedbackOpenIndex(null)}
                            className="rounded-md border border-[#E4E4E7] bg-white px-2.5 py-1 text-xs text-[#52525B]"
                          >
                            Hủy
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        </section>
      )}
    </div>
  )
}
