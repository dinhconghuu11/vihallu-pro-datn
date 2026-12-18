import type {
  ClaimResult,
  ClassProbabilities,
  GuardrailVerdict,
  HallucinationLabel,
  PolicyConfig,
  PolicyPreset,
} from '../types/contracts'
import { DEFAULT_POLICY_BY_PRESET } from '../types/contracts'

/**
 * Chuẩn hóa văn bản tạo context_hash theo đúng 5 bước khóa trong AGENTS.md:
 * 1) NFKC -> 2) lowercase (chỉ trên bản sao băm) -> 3) gộp khoảng trắng -> 4) strip -> 5) SHA-256
 */
export function normalizeForContextHash(rawContext: string): string {
  return rawContext
    .normalize('NFKC')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim()
}

export async function computeContextHash(rawContext: string): Promise<string> {
  const normalized = normalizeForContextHash(rawContext)
  if (typeof crypto !== 'undefined' && crypto.subtle) {
    const encoded = new TextEncoder().encode(normalized)
    const digest = await crypto.subtle.digest('SHA-256', encoded)
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('')
  }
  // Fallback deterministic 64-hex hash if Web Crypto is unavailable in insecure context
  let h1 = 0xdeadbeef
  let h2 = 0x41c6ce57
  for (let i = 0; i < normalized.length; i++) {
    const ch = normalized.charCodeAt(i)
    h1 = Math.imul(h1 ^ ch, 2654435761)
    h2 = Math.imul(h2 ^ ch, 1597334677)
  }
  const part = (n: number) => (n >>> 0).toString(16).padStart(8, '0')
  return (part(h1) + part(h2)).repeat(4).slice(0, 64)
}

export function resolvePolicyThresholds(policy: PolicyConfig): {
  tau_intrinsic: number
  tau_extrinsic: number
} {
  if (policy.preset === 'STRICT') {
    return {
      tau_intrinsic: DEFAULT_POLICY_BY_PRESET.STRICT.tau_intrinsic,
      tau_extrinsic: DEFAULT_POLICY_BY_PRESET.STRICT.tau_extrinsic,
    }
  }
  if (policy.preset === 'BALANCED') {
    return {
      tau_intrinsic: DEFAULT_POLICY_BY_PRESET.BALANCED.tau_intrinsic,
      tau_extrinsic: DEFAULT_POLICY_BY_PRESET.BALANCED.tau_extrinsic,
    }
  }
  return {
    tau_intrinsic: clampThreshold(policy.tau_intrinsic),
    tau_extrinsic: clampThreshold(policy.tau_extrinsic),
  }
}

export function clampThreshold(value: number): number {
  return Math.min(0.95, Math.max(0.05, Number(value.toFixed(2))))
}

export function createPolicyFromPreset(preset: PolicyPreset, current?: PolicyConfig): PolicyConfig {
  if (preset === 'STRICT') {
    return { ...DEFAULT_POLICY_BY_PRESET.STRICT }
  }
  if (preset === 'BALANCED') {
    return { ...DEFAULT_POLICY_BY_PRESET.BALANCED }
  }
  return {
    preset: 'CUSTOM',
    tau_intrinsic: current?.tau_intrinsic ?? 0.45,
    tau_extrinsic: current?.tau_extrinsic ?? 0.55,
  }
}

/**
 * Đánh giá nhãn cho từng mệnh đề theo ngưỡng tau_intrinsic và tau_extrinsic.
 * Ưu tiên kiểm tra INTRINSIC (mâu thuẫn nội tại nguy hiểm hơn), sau đó EXTRINSIC.
 */
export function evaluateClaimLabel(
  probs: ClassProbabilities,
  policy: PolicyConfig,
): HallucinationLabel {
  const { tau_intrinsic, tau_extrinsic } = resolvePolicyThresholds(policy)
  if (probs.intrinsic >= tau_intrinsic) {
    return 'INTRINSIC'
  }
  if (probs.extrinsic >= tau_extrinsic) {
    return 'EXTRINSIC'
  }
  return 'NO'
}

export interface SimulatedEvaluation {
  verdict: GuardrailVerdict
  overall_label: HallucinationLabel
  confidence: number
  claims: ClaimResult[]
  counts: {
    no: number
    intrinsic: number
    extrinsic: number
  }
}

/**
 * Threshold Simulator chạy tức thì trên trình duyệt:
 * Cập nhật nhãn từng mệnh đề & phán quyết tổng (PASS / WARN_EXTRINSIC / BLOCK_INTRINSIC)
 * từ xác suất mệnh đề mà không cần gọi lại máy chủ.
 */
export function simulatePolicyOnClaims(
  claims: ClaimResult[],
  fallbackProbs: ClassProbabilities,
  policy: PolicyConfig,
): SimulatedEvaluation {
  const simulatedClaims: ClaimResult[] = claims.map((claim) => ({
    ...claim,
    label: evaluateClaimLabel(claim.probabilities, policy),
  }))

  let no = 0
  let intrinsic = 0
  let extrinsic = 0
  let maxIntrinsic = 0
  let maxExtrinsic = 0
  let minNo = 1

  for (const c of simulatedClaims) {
    if (c.label === 'INTRINSIC') intrinsic++
    else if (c.label === 'EXTRINSIC') extrinsic++
    else no++

    if (c.probabilities.intrinsic > maxIntrinsic) maxIntrinsic = c.probabilities.intrinsic
    if (c.probabilities.extrinsic > maxExtrinsic) maxExtrinsic = c.probabilities.extrinsic
    if (c.probabilities.no < minNo) minNo = c.probabilities.no
  }

  if (simulatedClaims.length === 0) {
    const overallLabel = evaluateClaimLabel(fallbackProbs, policy)
    const verdict: GuardrailVerdict =
      overallLabel === 'INTRINSIC'
        ? 'BLOCK_INTRINSIC'
        : overallLabel === 'EXTRINSIC'
          ? 'WARN_EXTRINSIC'
          : 'PASS'
    const confidence =
      overallLabel === 'INTRINSIC'
        ? fallbackProbs.intrinsic
        : overallLabel === 'EXTRINSIC'
          ? fallbackProbs.extrinsic
          : fallbackProbs.no
    return {
      verdict,
      overall_label: overallLabel,
      confidence,
      claims: [],
      counts: { no: 0, intrinsic: 0, extrinsic: 0 },
    }
  }

  let verdict: GuardrailVerdict = 'PASS'
  let overall_label: HallucinationLabel = 'NO'
  let confidence = minNo

  if (intrinsic > 0) {
    verdict = 'BLOCK_INTRINSIC'
    overall_label = 'INTRINSIC'
    confidence = maxIntrinsic
  } else if (extrinsic > 0) {
    verdict = 'WARN_EXTRINSIC'
    overall_label = 'EXTRINSIC'
    confidence = maxExtrinsic
  } else {
    verdict = 'PASS'
    overall_label = 'NO'
    const avgNo =
      simulatedClaims.reduce((acc, item) => acc + item.probabilities.no, 0) /
      simulatedClaims.length
    confidence = Number(avgNo.toFixed(4))
  }

  return {
    verdict,
    overall_label,
    confidence: Number(confidence.toFixed(4)),
    claims: simulatedClaims,
    counts: { no, intrinsic, extrinsic },
  }
}

export function verdictMeta(verdict: GuardrailVerdict) {
  switch (verdict) {
    case 'BLOCK_INTRINSIC':
      return {
        label: 'CHẶN — Mâu thuẫn nội tại',
        shortLabel: 'BLOCK_INTRINSIC',
        badgeClass: 'bg-rose-100 text-rose-800 border-rose-300',
        bannerClass: 'bg-rose-50 border-rose-200 text-rose-900',
        dotClass: 'bg-rose-600',
      }
    case 'WARN_EXTRINSIC':
      return {
        label: 'CẢNH BÁO — Suy diễn ngoài ngữ cảnh',
        shortLabel: 'WARN_EXTRINSIC',
        badgeClass: 'bg-amber-100 text-amber-800 border-amber-300',
        bannerClass: 'bg-amber-50 border-amber-200 text-amber-900',
        dotClass: 'bg-amber-500',
      }
    default:
      return {
        label: 'HỢP LỆ — Trung thực với ngữ cảnh',
        shortLabel: 'PASS',
        badgeClass: 'bg-emerald-100 text-emerald-800 border-emerald-300',
        bannerClass: 'bg-emerald-50 border-emerald-200 text-emerald-900',
        dotClass: 'bg-emerald-600',
      }
  }
}

export function labelMeta(label: HallucinationLabel) {
  switch (label) {
    case 'INTRINSIC':
      return {
        vi: 'Mâu thuẫn (INTRINSIC)',
        shortVi: 'INTRINSIC',
        chipClass: 'bg-rose-100 text-rose-800 border-rose-300',
        highlightClass: 'bg-rose-100/90 text-rose-950 border-b-2 border-rose-500 hover:bg-rose-200/90',
        activeClass: 'bg-rose-200 text-rose-950 ring-2 ring-rose-500',
        barClass: 'bg-rose-500',
      }
    case 'EXTRINSIC':
      return {
        vi: 'Ngoại suy (EXTRINSIC)',
        shortVi: 'EXTRINSIC',
        chipClass: 'bg-amber-100 text-amber-800 border-amber-300',
        highlightClass: 'bg-amber-100/90 text-amber-950 border-b-2 border-amber-500 hover:bg-amber-200/90',
        activeClass: 'bg-amber-200 text-amber-950 ring-2 ring-amber-500',
        barClass: 'bg-amber-500',
      }
    default:
      return {
        vi: 'Trung thực (NO)',
        shortVi: 'NO',
        chipClass: 'bg-emerald-100 text-emerald-800 border-emerald-300',
        highlightClass: 'bg-emerald-100/80 text-emerald-950 border-b-2 border-emerald-500 hover:bg-emerald-200/80',
        activeClass: 'bg-emerald-200 text-emerald-950 ring-2 ring-emerald-500',
        barClass: 'bg-emerald-500',
      }
  }
}
