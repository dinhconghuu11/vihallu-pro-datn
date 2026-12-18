import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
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
  VerifyResponse,
} from '../types/contracts'
import { HALLUCINATION_LABELS } from '../types/contracts'
import { submitFeedback, verifyGuardrail } from '../lib/api'
import {
  clampThreshold,
  createPolicyFromPreset,
  labelMeta,
  simulatePolicyOnClaims,
  verdictMeta,
} from '../lib/policy'
import { STUDIO_SCENARIOS, type StudioScenario } from '../mocks/data'

interface TextSegment {
  text: string
  start: number
  end: number
  highlight?: {
    id: string
    kind: 'active-evidence' | 'passive-evidence'
    label?: HallucinationLabel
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
    label: HallucinationLabel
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
          label: activeClaim.label,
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
            label: claim.label,
            evidence: ev,
          })
        }
      })
    })
  }

  // Sắp xếp và loại bỏ chồng lấn để cắt lát chuỗi gốc chính xác từng ký tự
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
      segments.push({
        text: rawContext.slice(pos, sp.start),
        start: pos,
        end: sp.start,
      })
    }
    segments.push({
      text: rawContext.slice(sp.start, sp.end),
      start: sp.start,
      end: sp.end,
      highlight: {
        id: sp.id,
        kind: sp.kind,
        label: sp.label,
        evidence: sp.evidence,
      },
    })
    pos = sp.end
  }
  if (pos < rawContext.length) {
    segments.push({
      text: rawContext.slice(pos),
      start: pos,
      end: rawContext.length,
    })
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
  const initialScenario = STUDIO_SCENARIOS[0]
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>(initialScenario.id)
  const [contextText, setContextText] = useState<string>(initialScenario.context)
  const [promptText, setPromptText] = useState<string>(initialScenario.prompt)
  const [responseText, setResponseText] = useState<string>(initialScenario.response)
  const [showEditor, setShowEditor] = useState<boolean>(false)

  const [policy, setPolicy] = useState<PolicyConfig>(initialScenario.recommendedPolicy)
  const [result, setResult] = useState<VerifyResponse | null>(null)
  const [isLoading, setIsLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const [selectedClaimIndex, setSelectedClaimIndex] = useState<number | null>(null)
  const [hoveredClaimIndex, setHoveredClaimIndex] = useState<number | null>(null)
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  // Báo sai 1 chạm ngay trên từng mệnh đề
  const [feedbackOpenIndex, setFeedbackOpenIndex] = useState<number | null>(null)
  const [feedbackTargetLabel, setFeedbackTargetLabel] = useState<HallucinationLabel>('NO')
  const [feedbackNote, setFeedbackNote] = useState<string>('')
  const [submittedClaims, setSubmittedClaims] = useState<Record<number, string>>({})
  const [submittingFeedback, setSubmittingFeedback] = useState<boolean>(false)

  const evidenceRefs = useRef<Record<string, HTMLSpanElement | null>>({})

  const activeClaimIndex = hoveredClaimIndex ?? selectedClaimIndex

  const runVerification = async (
    ctx: string,
    prm: string,
    resp: string,
    pol: PolicyConfig,
  ) => {
    setIsLoading(true)
    setError(null)
    setSubmittedClaims({})
    setFeedbackOpenIndex(null)
    try {
      const data = await verifyGuardrail({
        context: ctx,
        prompt: prm,
        response: resp,
        model_version: 'b2-evidence-onnx-v2.0',
        policy: pol,
        options: {
          return_evidence_spans: true,
          return_rewrite_hint: true,
          mask_pii_in_log: true,
          bypass_cache: false,
        },
      })
      setResult(data)
      // Tự động chọn mệnh đề lỗi đầu tiên (nếu có) để người dùng thấy ngay liên kết char_span
      const firstIssue = data.claims.find((c) => c.label !== 'NO') ?? data.claims[0] ?? null
      setSelectedClaimIndex(firstIssue ? firstIssue.claim_index : null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lỗi gọi API kiểm chứng.')
    } finally {
      setIsLoading(false)
    }
  }

  useEffect(() => {
    void runVerification(
      initialScenario.context,
      initialScenario.prompt,
      initialScenario.response,
      initialScenario.recommendedPolicy,
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Mô phỏng ngưỡng tức thì trên trình duyệt
  const simulated = useMemo(() => {
    if (!result) return null
    return simulatePolicyOnClaims(result.claims, result.probabilities, policy)
  }, [result, policy])

  const effectiveClaims = simulated?.claims ?? []
  const effectiveVerdict = simulated?.verdict ?? result?.verdict ?? 'PASS'
  const effectiveConfidence = simulated?.confidence ?? result?.confidence ?? 0
  const isSimulatedDiverged = result !== null && simulated !== null && simulated.verdict !== result.verdict

  const contextSegments = useMemo(
    () => buildContextSegments(contextText, effectiveClaims, activeClaimIndex),
    [contextText, effectiveClaims, activeClaimIndex],
  )

  const responseSegments = useMemo(
    () => buildResponseSegments(responseText, effectiveClaims),
    [responseText, effectiveClaims],
  )

  // Tự động cuộn tới vùng char_span tương ứng bên cột Context khi bấm hoặc di chuột vào mệnh đề
  useEffect(() => {
    if (activeClaimIndex === null) return
    const firstEvidenceKey = `active-ev-${activeClaimIndex}-0`
    const el = evidenceRefs.current[firstEvidenceKey]
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  }, [activeClaimIndex, contextSegments])

  const handleSelectScenario = (scenario: StudioScenario) => {
    setSelectedScenarioId(scenario.id)
    setContextText(scenario.context)
    setPromptText(scenario.prompt)
    setResponseText(scenario.response)
    setPolicy(scenario.recommendedPolicy)
    setShowEditor(false)
    void runVerification(
      scenario.context,
      scenario.prompt,
      scenario.response,
      scenario.recommendedPolicy,
    )
  }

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
    const fallbackLabel: HallucinationLabel =
      claim.label === 'NO' ? 'INTRINSIC' : 'NO'
    setFeedbackTargetLabel(fallbackLabel)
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
        notes: feedbackNote.trim() || 'Báo sai trực tiếp từ Guardrail Studio',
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

  return (
    <div className="space-y-5">
      {/* Thanh chọn kịch bản mẫu doanh nghiệp tiếng Việt */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Kịch bản kiểm chứng mẫu Doanh nghiệp (Tiếng Việt)
            </h2>
            <p className="text-xs text-slate-500">
              Chọn nhanh bộ dữ liệu miền thực tế hoặc mở trình soạn thảo để dán Context / Response tùy ý.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setShowEditor((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100"
            >
              {showEditor ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              {showEditor ? 'Thu gọn trình nhập liệu' : 'Tùy chỉnh Context / Prompt / Response'}
            </button>
            <button
              type="button"
              disabled={isLoading}
              onClick={() => void runVerification(contextText, promptText, responseText, policy)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:opacity-60"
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

        <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-3">
          {STUDIO_SCENARIOS.map((sc) => {
            const active = sc.id === selectedScenarioId
            return (
              <button
                key={sc.id}
                type="button"
                onClick={() => handleSelectScenario(sc)}
                className={`group rounded-lg border p-3 text-left transition ${
                  active
                    ? 'border-indigo-500 bg-indigo-50/70 ring-1 ring-indigo-500/40'
                    : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wide text-indigo-700">
                    {sc.domain}
                  </span>
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                    {sc.badge}
                  </span>
                </div>
                <p className="mt-1 line-clamp-1 text-xs font-medium text-slate-800">{sc.title}</p>
              </button>
            )
          })}
        </div>

        {showEditor && (
          <div className="mt-4 grid grid-cols-1 gap-3 border-t border-slate-100 pt-4 lg:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">
                Ngữ cảnh nguồn (Context gốc — giữ nguyên để tính char_span)
              </label>
              <textarea
                rows={5}
                value={contextText}
                onChange={(e) => {
                  setSelectedScenarioId('custom')
                  setContextText(e.target.value)
                }}
                className="w-full rounded-lg border border-slate-300 bg-white p-2.5 text-xs leading-relaxed text-slate-800 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
              />
            </div>
            <div className="space-y-2.5">
              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">
                  Câu hỏi người dùng (Prompt)
                </label>
                <input
                  type="text"
                  value={promptText}
                  onChange={(e) => {
                    setSelectedScenarioId('custom')
                    setPromptText(e.target.value)
                  }}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-800 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">
                  Phản hồi từ LLM cần kiểm chứng (Response)
                </label>
                <textarea
                  rows={3}
                  value={responseText}
                  onChange={(e) => {
                    setSelectedScenarioId('custom')
                    setResponseText(e.target.value)
                  }}
                  className="w-full rounded-lg border border-slate-300 bg-white p-2.5 text-xs leading-relaxed text-slate-800 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                />
              </div>
            </div>
          </div>
        )}
      </section>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Bảng Phán quyết tổng hợp + Threshold Simulator chạy tức thì */}
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Verdict Banner */}
        <div className={`rounded-xl border p-4 xl:col-span-7 ${vMeta.bannerClass}`}>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="mt-0.5 rounded-lg bg-white/80 p-2 shadow-2xs">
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
                  <span className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-xs font-bold ${vMeta.badgeClass}`}>
                    {vMeta.shortLabel}
                  </span>
                  <span className="text-sm font-bold">{vMeta.label}</span>
                  {isSimulatedDiverged && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-indigo-600 px-2 py-0.5 text-[10px] font-semibold text-white">
                      <Sliders className="h-3 w-3" /> Mô phỏng trực tiếp
                    </span>
                  )}
                </div>
                <p className="mt-1 text-xs opacity-85">
                  Câu hỏi: <span className="font-medium">{promptText}</span>
                </p>
              </div>
            </div>

            <div className="text-right">
              <div className="text-[11px] font-medium uppercase tracking-wider opacity-75">
                Độ tin cậy phán quyết
              </div>
              <div className="font-mono text-2xl font-bold">
                {(effectiveConfidence * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-black/10 pt-3 text-[11px]">
            <span className="inline-flex items-center gap-1 rounded-md bg-white/80 px-2 py-1 font-medium text-emerald-800">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              NO: {simulated?.counts.no ?? 0}
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-white/80 px-2 py-1 font-medium text-rose-800">
              <span className="h-2 w-2 rounded-full bg-rose-500" />
              INTRINSIC: {simulated?.counts.intrinsic ?? 0}
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-white/80 px-2 py-1 font-medium text-amber-800">
              <span className="h-2 w-2 rounded-full bg-amber-500" />
              EXTRINSIC: {simulated?.counts.extrinsic ?? 0}
            </span>
            <span className="ml-auto inline-flex items-center gap-1 rounded-md bg-white/70 px-2 py-1 font-mono text-slate-700">
              <Zap className="h-3 w-3 text-indigo-600" />
              {result ? `${result.latency_ms} ms` : '--'}
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-white/70 px-2 py-1 font-mono text-slate-700">
              <Cpu className="h-3 w-3 text-slate-500" />
              {result?.model_version ?? 'b2-evidence-onnx-v2.0'}
            </span>
            {result?.context_hash && (
              <button
                type="button"
                onClick={() => void handleCopy('ctx-hash', result.context_hash)}
                title={`context_hash (SHA-256 5 bước): ${result.context_hash}`}
                className="inline-flex items-center gap-1 rounded-md bg-white/70 px-2 py-1 font-mono text-slate-700 hover:bg-white"
              >
                #{result.context_hash.slice(0, 10)}
                {copiedKey === 'ctx-hash' ? (
                  <Check className="h-3 w-3 text-emerald-600" />
                ) : (
                  <Copy className="h-3 w-3 text-slate-400" />
                )}
              </button>
            )}
          </div>
        </div>

        {/* Threshold Simulator */}
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <Sliders className="h-4 w-4 text-indigo-600" />
              <h3 className="text-xs font-bold uppercase tracking-wide text-slate-800">
                Threshold Simulator (Tức thì)
              </h3>
            </div>
            <div className="flex rounded-lg bg-slate-100 p-0.5">
              {(['STRICT', 'BALANCED', 'CUSTOM'] as PolicyPreset[]).map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => handlePresetChange(preset)}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition ${
                    policy.preset === preset
                      ? 'bg-indigo-600 text-white shadow-2xs'
                      : 'text-slate-600 hover:text-slate-900'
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
                <label htmlFor="tau-intrinsic-slider" className="font-medium text-slate-700">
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
                <label htmlFor="tau-extrinsic-slider" className="font-medium text-slate-700">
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

          <p className="mt-2.5 text-[11px] text-slate-500">
            Kéo thanh trượt để thử nghiệm độ nhạy chặn ảo giác mà không cần gọi lại máy chủ.
          </p>
        </div>
      </section>

      {/* Bố cục 2 cột chính: Trái = Context gốc | Phải = Response mệnh đề + Chi tiết kiểm chứng */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Cột trái: Ngữ cảnh nguồn (Context gốc) */}
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-6">
          <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
            <div className="flex items-center gap-2">
              <FileSearch className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-bold text-slate-900">
                Ngữ cảnh nguồn (Context gốc)
              </h3>
            </div>
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-600">
              {contextText.length} ký tự · nguyên bản
            </span>
          </div>

          <div className="custom-scrollbar max-h-[560px] flex-1 overflow-y-auto px-5 py-4">
            <div className="whitespace-pre-wrap text-[13.5px] leading-7 text-slate-700">
              {contextSegments.map((seg, idx) => {
                if (!seg.highlight) {
                  return <span key={idx}>{seg.text}</span>
                }
                const isActive = seg.highlight.kind === 'active-evidence'
                const activeStyles =
                  seg.highlight.label === 'INTRINSIC'
                    ? 'bg-rose-200/90 text-rose-950 ring-2 ring-rose-500'
                    : seg.highlight.label === 'EXTRINSIC'
                      ? 'bg-amber-200/90 text-amber-950 ring-2 ring-amber-500'
                      : 'bg-emerald-200/90 text-emerald-950 ring-2 ring-emerald-500'

                return (
                  <span
                    key={seg.highlight.id}
                    ref={(el) => {
                      evidenceRefs.current[seg.highlight!.id] = el
                    }}
                    title={`Bằng chứng Câu #${seg.highlight.evidence.sentence_index} · RRF ${seg.highlight.evidence.retrieval_score.toFixed(2)} · char_span [${seg.start}, ${seg.end})`}
                    className={`rounded px-1 py-0.5 transition-all duration-200 ${
                      isActive
                        ? `${activeStyles} evidence-active font-medium`
                        : 'bg-indigo-50 text-slate-900 underline decoration-indigo-300 decoration-dotted underline-offset-4'
                    }`}
                  >
                    {seg.text}
                  </span>
                )
              })}
            </div>
          </div>

          {/* Thanh thông tin char_span bằng chứng đang chiếu sáng */}
          <div className="border-t border-slate-100 bg-slate-50/80 px-4 py-2.5">
            {activeClaim && activeClaim.evidence_spans.length > 0 ? (
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
                <span className="font-semibold text-indigo-700">
                  Bằng chứng cho Mệnh đề #{activeClaim.claim_index + 1}:
                </span>
                {activeClaim.evidence_spans.map((ev, idx) => (
                  <span
                    key={idx}
                    className="inline-flex items-center gap-1 rounded border border-indigo-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700"
                  >
                    Câu #{ev.sentence_index} · span [{ev.char_span[0]}, {ev.char_span[1]}) · score{' '}
                    {ev.retrieval_score.toFixed(2)}
                  </span>
                ))}
              </div>
            ) : (
              <p className="text-[11px] text-slate-500">
                Di chuột hoặc bấm vào một mệnh đề ở cột phải để tự động cuộn và bôi sáng vùng bằng chứng{' '}
                <code className="font-mono">char_span</code> tương ứng.
              </p>
            )}
          </div>
        </div>

        {/* Cột phải: Phản hồi LLM tách mệnh đề + Thẻ tín hiệu Symbolic & Rewrite Hint */}
        <div className="flex flex-col space-y-4 lg:col-span-6">
          {/* Hộp văn bản Response tô màu theo mệnh đề */}
          <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-indigo-600" />
                <h3 className="text-sm font-bold text-slate-900">
                  Phản hồi LLM — Tô màu cấp độ mệnh đề
                </h3>
              </div>
              <div className="flex items-center gap-2 text-[10px] font-semibold">
                <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-emerald-800">
                  Xanh: NO
                </span>
                <span className="rounded bg-rose-100 px-1.5 py-0.5 text-rose-800">
                  Đỏ: INTRINSIC
                </span>
                <span className="rounded bg-amber-100 px-1.5 py-0.5 text-amber-800">
                  Cam: EXTRINSIC
                </span>
              </div>
            </div>

            <div className="px-5 py-4 text-[13.5px] leading-7 text-slate-800">
              {responseSegments.map((seg, idx) => {
                if (!seg.claim) {
                  return <span key={idx}>{seg.text}</span>
                }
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

          {/* Danh sách thẻ phân tích từng mệnh đề */}
          <div className="custom-scrollbar max-h-[410px] space-y-3 overflow-y-auto pr-1">
            {effectiveClaims.map((claim) => {
              const meta = labelMeta(claim.label)
              const isSelected = activeClaimIndex === claim.claim_index
              const sig = claim.symbolic_signals
              const activeSignals: Array<{ key: string; text: string }> = []
              if (sig.numeric_mismatch) activeSignals.push({ key: 'num', text: 'numeric_mismatch' })
              if (sig.date_mismatch) activeSignals.push({ key: 'date', text: 'date_mismatch' })
              if (sig.currency_mismatch) activeSignals.push({ key: 'cur', text: 'currency_mismatch' })
              if (sig.negation_flip) activeSignals.push({ key: 'neg', text: 'negation_flip' })

              return (
                <div
                  key={claim.claim_index}
                  onMouseEnter={() => setHoveredClaimIndex(claim.claim_index)}
                  onMouseLeave={() => setHoveredClaimIndex(null)}
                  onClick={() => setSelectedClaimIndex(claim.claim_index)}
                  className={`cursor-pointer rounded-xl border bg-white p-3.5 transition ${
                    isSelected
                      ? 'border-indigo-500 shadow-sm ring-2 ring-indigo-500/20'
                      : 'border-slate-200 hover:border-slate-300'
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-bold text-slate-700">
                        Mệnh đề #{claim.claim_index + 1}
                      </span>
                      <span
                        className={`rounded-md border px-2 py-0.5 text-[11px] font-bold ${meta.chipClass}`}
                      >
                        {meta.vi}
                      </span>
                      <span className="font-mono text-[10px] text-slate-400">
                        span [{claim.char_span[0]}, {claim.char_span[1]})
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5">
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
                          className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-0.5 text-[11px] font-medium text-slate-600 hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700"
                        >
                          <Flag className="h-3 w-3" /> Báo sai
                        </button>
                      )}
                    </div>
                  </div>

                  <p className="mt-2 text-xs leading-relaxed text-slate-800">
                    “{claim.claim_text}”
                  </p>

                  {/* Thanh xác suất 3 lớp */}
                  <div className="mt-2.5 grid grid-cols-3 gap-2">
                    {(
                      [
                        { label: 'NO', val: claim.probabilities.no, color: 'bg-emerald-500' },
                        {
                          label: 'INTRINSIC',
                          val: claim.probabilities.intrinsic,
                          color: 'bg-rose-500',
                        },
                        {
                          label: 'EXTRINSIC',
                          val: claim.probabilities.extrinsic,
                          color: 'bg-amber-500',
                        },
                      ] as const
                    ).map((bar) => (
                      <div key={bar.label} className="rounded-md bg-slate-50 px-2 py-1.5">
                        <div className="flex items-center justify-between text-[10px] font-semibold text-slate-600">
                          <span>{bar.label}</span>
                          <span className="font-mono">{(bar.val * 100).toFixed(0)}%</span>
                        </div>
                        <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                          <div
                            className={`h-full rounded-full ${bar.color}`}
                            style={{ width: `${Math.round(bar.val * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Thẻ tín hiệu Symbolic (FastSymbolicExtractor) */}
                  <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                    <span className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                      Symbolic ({sig.latency_ms.toFixed(1)} ms):
                    </span>
                    {activeSignals.length === 0 && sig.unmatched_entities.length === 0 ? (
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-500">
                        Không có xung đột ký hiệu
                      </span>
                    ) : (
                      <>
                        {activeSignals.map((s) => (
                          <span
                            key={s.key}
                            className="rounded border border-rose-200 bg-rose-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-rose-700"
                          >
                            {s.text}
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
                      </>
                    )}
                  </div>

                  {/* Gợi ý viết lại (rewrite_hint) */}
                  {claim.rewrite_hint && (
                    <div className="mt-2.5 rounded-lg border border-indigo-100 bg-indigo-50/70 p-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[10px] font-bold uppercase tracking-wide text-indigo-700">
                          Gợi ý hiệu chỉnh (rewrite_hint)
                        </span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            void handleCopy(`hint-${claim.claim_index}`, claim.rewrite_hint ?? '')
                          }}
                          className="inline-flex items-center gap-1 text-[10px] font-semibold text-indigo-700 hover:underline"
                        >
                          {copiedKey === `hint-${claim.claim_index}` ? (
                            <>
                              <Check className="h-3 w-3" /> Đã sao chép
                            </>
                          ) : (
                            <>
                              <Copy className="h-3 w-3" /> Sao chép
                            </>
                          )}
                        </button>
                      </div>
                      <p className="mt-1 text-xs leading-relaxed text-indigo-950">
                        {claim.rewrite_hint}
                      </p>
                    </div>
                  )}

                  {/* Form báo sai nội tuyến gọi POST /v1/feedback */}
                  {feedbackOpenIndex === claim.claim_index && (
                    <div
                      onClick={(e) => e.stopPropagation()}
                      className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-800">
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
                                  ? 'bg-indigo-600 text-white'
                                  : 'border border-slate-200 bg-white text-slate-700'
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
                          placeholder="Ghi chú ngắn cho đội kiểm định (tùy chọn)..."
                          className="flex-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs focus:border-indigo-500 focus:outline-none"
                        />
                        <button
                          type="button"
                          disabled={submittingFeedback}
                          onClick={() => void handleSendFeedback(claim)}
                          className="rounded-md bg-indigo-600 px-3 py-1 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
                        >
                          Gửi
                        </button>
                        <button
                          type="button"
                          onClick={() => setFeedbackOpenIndex(null)}
                          className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-600 hover:bg-slate-100"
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
    </div>
  )
}
