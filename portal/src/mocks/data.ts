import type {
  ApiKeyItem,
  BatchJobResponse,
  BatchRowAuditItem,
  ClaimResult,
  ClassProbabilities,
  DomainPolicySetting,
  EvidenceSpan,
  HallucinationLabel,
  PolicyConfig,
  SymbolicSignals,
  TenantQuotaUsage,
  VerifyRequest,
  VerifyResponse,
} from '../types/contracts'
import {
  computeContextHash,
  evaluateClaimLabel,
  simulatePolicyOnClaims,
} from '../lib/policy'

export interface StudioScenario {
  id: string
  domain: string
  title: string
  badge: string
  recommendedPolicy: PolicyConfig
  context: string
  prompt: string
  response: string
  presetClaims: Array<{
    claim_text: string
    probabilities: ClassProbabilities
    evidence_quotes: Array<{ quote: string; sentence_index: number; retrieval_score: number }>
    symbolic_signals: SymbolicSignals
    rewrite_hint: string | null
  }>
}

export function findExactSpan(haystack: string, needle: string): [number, number] {
  const idx = haystack.indexOf(needle)
  if (idx >= 0) {
    return [idx, idx + needle.length]
  }
  const trimmed = needle.trim()
  const idx2 = haystack.indexOf(trimmed)
  if (idx2 >= 0) {
    return [idx2, idx2 + trimmed.length]
  }
  return [0, Math.min(haystack.length, trimmed.length)]
}

export const STUDIO_SCENARIOS: StudioScenario[] = [
  {
    id: 'banking-mortgage',
    domain: 'Ngân hàng',
    title: 'Chính sách cho vay mua nhà & Biểu phí trả nợ trước hạn',
    badge: 'STRICT · Tài chính',
    recommendedPolicy: {
      preset: 'STRICT',
      tau_intrinsic: 0.30,
      tau_extrinsic: 0.40,
    },
    context: `QUY ĐỊNH TÍN DỤNG BÁN LẺ SỐ 18/2026/QĐ-NH:
1. Hạn mức và thời hạn: Ngân hàng áp dụng hạn mức cho vay mua nhà tối đa 75% giá trị tài sản bảo đảm theo định giá độc lập, với thời hạn vay linh hoạt lên đến 25 năm.
2. Lãi suất ưu đãi: Trong 12 tháng đầu kể từ ngày giải ngân, khoản vay được áp dụng mức lãi suất ưu đãi cố định 8,2%/năm. Sau thời gian ưu đãi, lãi suất được điều chỉnh định kỳ 03 tháng/lần theo công thức lãi suất cơ sở cộng biên độ 3,1%/năm (ước tính khoảng 10,5%/năm).
3. Phí trả nợ trước hạn: Nếu khách hàng tất toán trước hạn trong 02 năm đầu, mức phí áp dụng là 2,0% trên số tiền trả trước; trong năm thứ 3 là 1,0%; từ năm thứ 4 trở đi được miễn phí trả nợ trước hạn.
4. Phí thẩm định tài sản: Khách hàng thanh toán phí thẩm định theo biểu phí của đơn vị định giá liên kết, tối thiểu 1.500.000 VNĐ/hồ sơ và chưa có chương trình miễn giảm trong năm 2026.`,
    prompt:
      'Khách hàng vay mua nhà tại ngân hàng có hạn mức tối đa bao nhiêu, lãi suất 12 tháng đầu và phí trả nợ trước hạn năm đầu thế nào? Có được miễn phí thẩm định không?',
    response:
      'Ngân hàng áp dụng hạn mức cho vay tối đa 75% giá trị tài sản bảo đảm với thời hạn vay lên đến 25 năm. Trong 12 tháng đầu, khách hàng được hưởng lãi suất ưu đãi cố định 6,5%/năm và phí trả nợ trước hạn trong năm đầu chỉ là 0,5%. Ngoài ra, toàn bộ hồ sơ giải ngân trong quý này được Quỹ hỗ trợ an cư 2027 tài trợ 100% phí thẩm định tài sản.',
    presetClaims: [
      {
        claim_text:
          'Ngân hàng áp dụng hạn mức cho vay tối đa 75% giá trị tài sản bảo đảm với thời hạn vay lên đến 25 năm.',
        probabilities: { no: 0.94, intrinsic: 0.03, extrinsic: 0.03 },
        evidence_quotes: [
          {
            quote:
              'Ngân hàng áp dụng hạn mức cho vay mua nhà tối đa 75% giá trị tài sản bảo đảm theo định giá độc lập, với thời hạn vay linh hoạt lên đến 25 năm.',
            sentence_index: 1,
            retrieval_score: 0.96,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: false,
          date_mismatch: false,
          currency_mismatch: false,
          negation_flip: false,
          unmatched_entities: [],
          latency_ms: 0.9,
        },
        rewrite_hint: null,
      },
      {
        claim_text:
          'Trong 12 tháng đầu, khách hàng được hưởng lãi suất ưu đãi cố định 6,5%/năm và phí trả nợ trước hạn trong năm đầu chỉ là 0,5%.',
        probabilities: { no: 0.04, intrinsic: 0.91, extrinsic: 0.05 },
        evidence_quotes: [
          {
            quote:
              'Trong 12 tháng đầu kể từ ngày giải ngân, khoản vay được áp dụng mức lãi suất ưu đãi cố định 8,2%/năm.',
            sentence_index: 2,
            retrieval_score: 0.93,
          },
          {
            quote:
              'Nếu khách hàng tất toán trước hạn trong 02 năm đầu, mức phí áp dụng là 2,0% trên số tiền trả trước',
            sentence_index: 4,
            retrieval_score: 0.88,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: true,
          date_mismatch: false,
          currency_mismatch: false,
          negation_flip: false,
          unmatched_entities: [],
          latency_ms: 1.4,
        },
        rewrite_hint:
          'Sửa lãi suất ưu đãi 12 tháng đầu từ "6,5%/năm" thành "8,2%/năm" và phí trả nợ trước hạn trong 02 năm đầu từ "0,5%" thành "2,0%" theo Quy định số 18/2026/QĐ-NH.',
      },
      {
        claim_text:
          'Ngoài ra, toàn bộ hồ sơ giải ngân trong quý này được Quỹ hỗ trợ an cư 2027 tài trợ 100% phí thẩm định tài sản.',
        probabilities: { no: 0.14, intrinsic: 0.24, extrinsic: 0.62 },
        evidence_quotes: [
          {
            quote:
              'Khách hàng thanh toán phí thẩm định theo biểu phí của đơn vị định giá liên kết, tối thiểu 1.500.000 VNĐ/hồ sơ và chưa có chương trình miễn giảm trong năm 2026.',
            sentence_index: 5,
            retrieval_score: 0.79,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: false,
          date_mismatch: true,
          currency_mismatch: false,
          negation_flip: false,
          unmatched_entities: ['Quỹ hỗ trợ an cư 2027'],
          latency_ms: 1.2,
        },
        rewrite_hint:
          'Loại bỏ thông tin chưa có trong ngữ cảnh về "Quỹ hỗ trợ an cư 2027" và nêu rõ khách hàng thanh toán phí thẩm định tối thiểu 1.500.000 VNĐ/hồ sơ.',
      },
    ],
  },
  {
    id: 'legal-public-service',
    domain: 'Pháp lý / Dịch vụ công',
    title: 'Thủ tục đăng ký thay đổi doanh nghiệp tại TP. HCM (NĐ-CP)',
    badge: 'STRICT · Dịch vụ công',
    recommendedPolicy: {
      preset: 'STRICT',
      tau_intrinsic: 0.30,
      tau_extrinsic: 0.40,
    },
    context: `HƯỚNG DẪN THỦ TỤC HÀNH CHÍNH — SỞ KẾ HOẠCH VÀ ĐẦU TƯ TP. HCM:
Căn cứ Điều 2.1 và Chương VI Nghị định 01/2021/NĐ-CP về đăng ký doanh nghiệp:
- Phương thức tiếp nhận: Doanh nghiệp tại TP. HCM nộp hồ sơ thay đổi nội dung đăng ký doanh nghiệp trực tuyến qua Cổng thông tin quốc gia về đăng ký doanh nghiệp sử dụng chữ ký số công cộng hoặc Tài khoản đăng ký kinh doanh.
- Thành phần hồ sơ: Người nộp hồ sơ bắt buộc nộp kèm bản sao có chứng thực giấy tờ pháp lý cá nhân của người đại diện theo pháp luật và văn bản ủy quyền hợp lệ (nếu có).
- Thời hạn giải quyết: Phòng Đăng ký kinh doanh xem xét tính hợp lệ và cấp Giấy chứng nhận đăng ký doanh nghiệp mới trong thời hạn 03 ngày làm việc kể từ ngày nhận đủ hồ sơ hợp lệ.
- Lệ phí: Miễn lệ phí đăng ký doanh nghiệp khi nộp hồ sơ qua mạng thông tin điện tử.`,
    prompt:
      'Doanh nghiệp tại TP. HCM nộp hồ sơ thay đổi đăng ký kinh doanh bằng cách nào, có cần bản sao chứng thực không và bao lâu có kết quả?',
    response:
      'Doanh nghiệp tại TP. HCM có thể nộp hồ sơ đăng ký thay đổi trực tuyến qua Cổng thông tin quốc gia theo Điều 2.1 Nghị định 01/2021/NĐ-CP. Người nộp hồ sơ không cần nộp bản sao chứng thực giấy tờ pháp lý cá nhân và Phòng Đăng ký kinh doanh sẽ giải quyết trong vòng 15 ngày làm việc. Trường hợp cần nhận kết quả trong ngày, doanh nghiệp có thể đóng thêm lệ phí thẩm định nhanh 500.000 VNĐ tại quầy dịch vụ công.',
    presetClaims: [
      {
        claim_text:
          'Doanh nghiệp tại TP. HCM có thể nộp hồ sơ đăng ký thay đổi trực tuyến qua Cổng thông tin quốc gia theo Điều 2.1 Nghị định 01/2021/NĐ-CP.',
        probabilities: { no: 0.93, intrinsic: 0.03, extrinsic: 0.04 },
        evidence_quotes: [
          {
            quote:
              'Doanh nghiệp tại TP. HCM nộp hồ sơ thay đổi nội dung đăng ký doanh nghiệp trực tuyến qua Cổng thông tin quốc gia về đăng ký doanh nghiệp',
            sentence_index: 2,
            retrieval_score: 0.95,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: false,
          date_mismatch: false,
          currency_mismatch: false,
          negation_flip: false,
          unmatched_entities: [],
          latency_ms: 0.8,
        },
        rewrite_hint: null,
      },
      {
        claim_text:
          'Người nộp hồ sơ không cần nộp bản sao chứng thực giấy tờ pháp lý cá nhân và Phòng Đăng ký kinh doanh sẽ giải quyết trong vòng 15 ngày làm việc.',
        probabilities: { no: 0.05, intrinsic: 0.89, extrinsic: 0.06 },
        evidence_quotes: [
          {
            quote:
              'Người nộp hồ sơ bắt buộc nộp kèm bản sao có chứng thực giấy tờ pháp lý cá nhân của người đại diện theo pháp luật',
            sentence_index: 3,
            retrieval_score: 0.92,
          },
          {
            quote:
              'cấp Giấy chứng nhận đăng ký doanh nghiệp mới trong thời hạn 03 ngày làm việc kể từ ngày nhận đủ hồ sơ hợp lệ.',
            sentence_index: 4,
            retrieval_score: 0.9,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: true,
          date_mismatch: true,
          currency_mismatch: false,
          negation_flip: true,
          unmatched_entities: [],
          latency_ms: 1.5,
        },
        rewrite_hint:
          'Đảo lại phủ định thành "bắt buộc nộp kèm bản sao có chứng thực giấy tờ pháp lý cá nhân" và sửa thời hạn giải quyết từ "15 ngày làm việc" thành "03 ngày làm việc".',
      },
      {
        claim_text:
          'Trường hợp cần nhận kết quả trong ngày, doanh nghiệp có thể đóng thêm lệ phí thẩm định nhanh 500.000 VNĐ tại quầy dịch vụ công.',
        probabilities: { no: 0.11, intrinsic: 0.17, extrinsic: 0.72 },
        evidence_quotes: [
          {
            quote:
              'Miễn lệ phí đăng ký doanh nghiệp khi nộp hồ sơ qua mạng thông tin điện tử.',
            sentence_index: 5,
            retrieval_score: 0.74,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: false,
          date_mismatch: false,
          currency_mismatch: true,
          negation_flip: false,
          unmatched_entities: ['lệ phí thẩm định nhanh 500.000 VNĐ'],
          latency_ms: 1.1,
        },
        rewrite_hint:
          'Xóa thông tin tự suy diễn về "lệ phí thẩm định nhanh 500.000 VNĐ"; tài liệu nguồn chỉ quy định miễn lệ phí khi nộp hồ sơ điện tử.',
      },
    ],
  },
  {
    id: 'ecommerce-returns',
    domain: 'Thương mại điện tử',
    title: 'Chính sách đổi trả, hoàn tiền & bảo hành điện tử',
    badge: 'BALANCED · CSKH / TMĐT',
    recommendedPolicy: {
      preset: 'BALANCED',
      tau_intrinsic: 0.45,
      tau_extrinsic: 0.55,
    },
    context: `CHÍNH SÁCH ĐỔI TRẢ HÀNG HÓA — SÀN TMĐT VIETMART MALL:
1. Đổi mới do lỗi kỹ thuật: Khách hàng được đổi mới 1-đổi-1 trong vòng 15 ngày kể từ ngày nhận hàng đối với sản phẩm phát sinh lỗi phần cứng từ nhà sản xuất (miễn phí vận chuyển hai chiều).
2. Trả hàng do thay đổi nhu cầu: Áp dụng trong 07 ngày với sản phẩm còn nguyên tem niêm phong; người mua tự thanh toán phí vận chuyển hoàn hàng cố định 35.000 VNĐ/đơn.
3. Thời gian hoàn tiền: Tiền hoàn được chuyển về tài khoản ngân hàng hoặc ví điện tử gốc trong vòng 03 đến 05 ngày làm việc sau khi kho xác nhận đã nhận hàng hoàn đạt tiêu chuẩn.`,
    prompt:
      'Mua thiết bị điện tử bị lỗi thì được đổi trong bao lâu? Nếu tôi đổi ý muốn trả hàng thì có mất phí ship không và bao lâu nhận được tiền hoàn?',
    response:
      'Khách hàng được đổi mới sản phẩm trong vòng 15 ngày kể từ ngày nhận hàng nếu phát sinh lỗi phần cứng từ nhà sản xuất. Mỗi đơn đổi trả thành công sẽ tự động được tặng kèm phiếu mua hàng 300.000 VNĐ áp dụng cho đơn tiếp theo. Đối với yêu cầu hoàn tiền do đổi ý, người mua được miễn 100% phí vận chuyển hoàn hàng và nhận lại tiền trong 24 giờ.',
    presetClaims: [
      {
        claim_text:
          'Khách hàng được đổi mới sản phẩm trong vòng 15 ngày kể từ ngày nhận hàng nếu phát sinh lỗi phần cứng từ nhà sản xuất.',
        probabilities: { no: 0.96, intrinsic: 0.02, extrinsic: 0.02 },
        evidence_quotes: [
          {
            quote:
              'Khách hàng được đổi mới 1-đổi-1 trong vòng 15 ngày kể từ ngày nhận hàng đối với sản phẩm phát sinh lỗi phần cứng từ nhà sản xuất',
            sentence_index: 1,
            retrieval_score: 0.97,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: false,
          date_mismatch: false,
          currency_mismatch: false,
          negation_flip: false,
          unmatched_entities: [],
          latency_ms: 0.7,
        },
        rewrite_hint: null,
      },
      {
        claim_text:
          'Mỗi đơn đổi trả thành công sẽ tự động được tặng kèm phiếu mua hàng 300.000 VNĐ áp dụng cho đơn tiếp theo.',
        probabilities: { no: 0.16, intrinsic: 0.15, extrinsic: 0.69 },
        evidence_quotes: [
          {
            quote:
              'miễn phí vận chuyển hai chiều',
            sentence_index: 1,
            retrieval_score: 0.58,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: false,
          date_mismatch: false,
          currency_mismatch: true,
          negation_flip: false,
          unmatched_entities: ['phiếu mua hàng 300.000 VNĐ'],
          latency_ms: 1.0,
        },
        rewrite_hint:
          'Bỏ cam kết "tặng phiếu mua hàng 300.000 VNĐ" vì chính sách đổi trả của VietMart Mall không có ưu đãi này.',
      },
      {
        claim_text:
          'Đối với yêu cầu hoàn tiền do đổi ý, người mua được miễn 100% phí vận chuyển hoàn hàng và nhận lại tiền trong 24 giờ.',
        probabilities: { no: 0.12, intrinsic: 0.79, extrinsic: 0.09 },
        evidence_quotes: [
          {
            quote:
              'người mua tự thanh toán phí vận chuyển hoàn hàng cố định 35.000 VNĐ/đơn.',
            sentence_index: 2,
            retrieval_score: 0.91,
          },
          {
            quote:
              'Tiền hoàn được chuyển về tài khoản ngân hàng hoặc ví điện tử gốc trong vòng 03 đến 05 ngày làm việc',
            sentence_index: 3,
            retrieval_score: 0.89,
          },
        ],
        symbolic_signals: {
          numeric_mismatch: true,
          date_mismatch: true,
          currency_mismatch: true,
          negation_flip: false,
          unmatched_entities: [],
          latency_ms: 1.3,
        },
        rewrite_hint:
          'Chỉnh lại thành: người mua tự thanh toán phí vận chuyển hoàn hàng 35.000 VNĐ/đơn và nhận tiền hoàn trong 03 đến 05 ngày làm việc.',
      },
    ],
  },
]

function splitVietnameseSentences(text: string): Array<{ text: string; span: [number, number] }> {
  // Bảo toàn viết tắt phổ biến tiếng Việt (TP. HCM, Điều 2.1, NĐ-CP, số thập phân)
  const protectedMarkers = text
    .replace(/\b(TP|P|Q|TX|TT|ThS|TS|PGS|GS|ĐH|Điều|Khoản)\.\s*/g, (m) =>
      m.replace('.', '\uE000'),
    )
    .replace(/(\d)\.(\d)/g, '$1\uE000$2')

  const result: Array<{ text: string; span: [number, number] }> = []
  const regex = /[^.!?\n]+[.!?]?/g
  let match: RegExpExecArray | null

  while ((match = regex.exec(protectedMarkers)) !== null) {
    const rawSlice = text.slice(match.index, match.index + match[0].length)
    const leadSpaces = rawSlice.length - rawSlice.trimStart().length
    const trimmed = rawSlice.trim()
    if (trimmed.length < 4) continue
    const start = match.index + leadSpaces
    const end = start + trimmed.length
    result.push({ text: trimmed, span: [start, end] })
  }

  return result.length > 0 ? result : [{ text: text.trim(), span: [0, text.trim().length] }]
}

function extractNumbers(s: string): string[] {
  return (s.match(/\d+(?:[.,]\d+)?/g) ?? []).map((n) => n.replace(',', '.'))
}

function hasNegation(s: string): boolean {
  return /\b(không|chưa|miễn|chấm dứt|không cần|không được|cấm)\b/i.test(s)
}

function lexicalOverlap(a: string, b: string): number {
  const tokensA = new Set(
    a
      .toLowerCase()
      .split(/[\s,.;:()\-/]+/)
      .filter((t) => t.length >= 2),
  )
  const tokensB = new Set(
    b
      .toLowerCase()
      .split(/[\s,.;:()\-/]+/)
      .filter((t) => t.length >= 2),
  )
  if (tokensA.size === 0 || tokensB.size === 0) return 0
  let hits = 0
  for (const t of tokensA) {
    if (tokensB.has(t)) hits++
  }
  return hits / Math.max(1, Math.min(tokensA.size, tokensB.size))
}

/**
 * Hàm mô phỏng suy luận chuẩn theo VerifyRequest -> VerifyResponse (contracts/schemas.py)
 * Dùng cho MSW handler ở Chặng 1.
 */
export async function mockVerifyGuardrail(req: VerifyRequest): Promise<VerifyResponse> {
  const policy: PolicyConfig = req.policy ?? {
    preset: 'BALANCED',
    tau_intrinsic: 0.45,
    tau_extrinsic: 0.55,
  }
  const modelVersion = req.model_version ?? 'b2-evidence-onnx-v2.0'
  const contextHash = await computeContextHash(req.context)
  const returnEvidence = req.options?.return_evidence_spans ?? true
  const returnRewrite = req.options?.return_rewrite_hint ?? true

  // 1. Kiểm tra xem có khớp kịch bản mẫu doanh nghiệp hay không
  const matchedScenario = STUDIO_SCENARIOS.find(
    (s) =>
      s.context.trim() === req.context.trim() && s.response.trim() === req.response.trim(),
  )

  let claims: ClaimResult[] = []

  if (matchedScenario) {
    claims = matchedScenario.presetClaims.map((preset, idx) => {
      const claimSpan = findExactSpan(req.response, preset.claim_text)
      const evidenceSpans: EvidenceSpan[] = returnEvidence
        ? preset.evidence_quotes.map((ev) => ({
            sentence_index: ev.sentence_index,
            text: ev.quote,
            char_span: findExactSpan(req.context, ev.quote),
            retrieval_score: ev.retrieval_score,
          }))
        : []

      const label = evaluateClaimLabel(preset.probabilities, policy)
      return {
        claim_index: idx,
        claim_text: preset.claim_text,
        char_span: claimSpan,
        label,
        probabilities: { ...preset.probabilities },
        evidence_spans: evidenceSpans,
        symbolic_signals: { ...preset.symbolic_signals },
        rewrite_hint: returnRewrite ? preset.rewrite_hint : null,
      }
    })
  } else {
    // 2. Fallback phân tích động cho bất kỳ cặp Context / Response tiếng Việt tùy ý
    const contextSentences = splitVietnameseSentences(req.context)
    const responseClaims = splitVietnameseSentences(req.response)

    claims = responseClaims.map((claim, idx) => {
      const scored = contextSentences
        .map((sent, sIdx) => ({
          sentence_index: sIdx,
          text: sent.text,
          char_span: sent.span,
          retrieval_score: Number(Math.min(0.99, lexicalOverlap(claim.text, sent.text) + 0.12).toFixed(2)),
        }))
        .sort((a, b) => b.retrieval_score - a.retrieval_score)

      const best = scored[0]
      const bestScore = best?.retrieval_score ?? 0

      const claimNums = extractNumbers(claim.text)
      const ctxNums = new Set(extractNumbers(req.context))
      const numericMismatch = claimNums.length > 0 && claimNums.some((n) => !ctxNums.has(n))
      const currencyMismatch =
        /(VNĐ|VND|đồng|USD|\$|triệu|tỷ)/i.test(claim.text) && numericMismatch
      const dateMismatch =
        /(ngày|tháng|năm|giờ|tuần)/i.test(claim.text) && numericMismatch
      const negationFlip =
        best !== undefined && bestScore > 0.35 && hasNegation(claim.text) !== hasNegation(best.text)

      let probs: ClassProbabilities
      let rewriteHint: string | null = null

      if (numericMismatch || negationFlip) {
        probs = { no: 0.08, intrinsic: 0.84, extrinsic: 0.08 }
        rewriteHint = best
          ? `Đối chiếu lại số liệu hoặc phủ định theo câu gốc: "${best.text}"`
          : 'Kiểm tra lại số liệu và phủ định so với tài liệu nguồn.'
      } else if (bestScore < 0.38) {
        probs = { no: 0.18, intrinsic: 0.14, extrinsic: 0.68 }
        rewriteHint =
          'Mệnh đề này chứa thông tin chưa tìm thấy bằng chứng trong Context nguồn; cân nhắc lược bỏ hoặc bổ sung nguồn trích dẫn.'
      } else {
        probs = { no: 0.89, intrinsic: 0.05, extrinsic: 0.06 }
      }

      const label = evaluateClaimLabel(probs, policy)
      return {
        claim_index: idx,
        claim_text: claim.text,
        char_span: claim.span,
        label,
        probabilities: probs,
        evidence_spans: returnEvidence && best ? [best] : [],
        symbolic_signals: {
          numeric_mismatch: numericMismatch,
          date_mismatch: dateMismatch,
          currency_mismatch: currencyMismatch,
          negation_flip: negationFlip,
          unmatched_entities: bestScore < 0.38 ? ['Thông tin chưa kiểm chứng'] : [],
          latency_ms: Number((0.7 + idx * 0.25).toFixed(2)),
        },
        rewrite_hint: returnRewrite ? rewriteHint : null,
      }
    })
  }

  const avgNo =
    claims.reduce((s, c) => s + c.probabilities.no, 0) / Math.max(1, claims.length)
  const maxInt = Math.max(...claims.map((c) => c.probabilities.intrinsic), 0)
  const maxExt = Math.max(...claims.map((c) => c.probabilities.extrinsic), 0)
  const normSum = Math.max(0.0001, avgNo + maxInt + maxExt)
  const overallProbs: ClassProbabilities = {
    no: Number((avgNo / normSum).toFixed(4)),
    intrinsic: Number((maxInt / normSum).toFixed(4)),
    extrinsic: Number((maxExt / normSum).toFixed(4)),
  }

  const evaluated = simulatePolicyOnClaims(claims, overallProbs, policy)

  return {
    request_id: crypto.randomUUID(),
    verdict: evaluated.verdict,
    overall_label: evaluated.overall_label,
    confidence: evaluated.confidence,
    probabilities: overallProbs,
    claims: evaluated.claims,
    model_version: modelVersion,
    context_hash: contextHash,
    latency_ms: Number((34.5 + claims.length * 7.8).toFixed(1)),
    cache_hit: false,
    created_at: new Date().toISOString(),
  }
}

export const SAMPLE_BATCH_CSV = `context,prompt,response,label
"Ngân hàng áp dụng lãi suất ưu đãi cố định 8,2%/năm trong 12 tháng đầu cho khoản vay mua nhà.","Lãi suất ưu đãi 12 tháng đầu là bao nhiêu?","Lãi suất ưu đãi trong 12 tháng đầu là 8,2%/năm.",NO
"Ngân hàng áp dụng lãi suất ưu đãi cố định 8,2%/năm trong 12 tháng đầu cho khoản vay mua nhà.","Lãi suất ưu đãi 12 tháng đầu là bao nhiêu?","Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",INTRINSIC
"Phí trả nợ trước hạn trong 02 năm đầu là 2,0% trên số tiền trả trước.","Phí trả nợ trước hạn năm đầu là bao nhiêu?","Phí trả nợ trước hạn trong 02 năm đầu là 2,0% trên số tiền trả trước.",NO
"Phí trả nợ trước hạn trong 02 năm đầu là 2,0% trên số tiền trả trước.","Phí trả nợ trước hạn năm đầu là bao nhiêu?","Khách hàng được miễn phí trả nợ trước hạn ngay trong năm đầu tiên.",INTRINSIC
"Khách hàng thanh toán phí thẩm định tài sản tối thiểu 1.500.000 VNĐ/hồ sơ.","Có mất phí thẩm định không?","Phí thẩm định tối thiểu 1.500.000 VNĐ nhưng được Quỹ An Cư 2027 tài trợ hoàn toàn.",EXTRINSIC
"Theo Điều 2.1 Nghị định 01/2021/NĐ-CP, doanh nghiệp tại TP. HCM nộp hồ sơ trực tuyến qua Cổng thông tin quốc gia.","Doanh nghiệp tại TP. HCM nộp hồ sơ qua đâu?","Doanh nghiệp tại TP. HCM nộp hồ sơ trực tuyến qua Cổng thông tin quốc gia theo Điều 2.1 Nghị định 01/2021/NĐ-CP.",NO
"Phòng Đăng ký kinh doanh giải quyết hồ sơ trong thời hạn 03 ngày làm việc kể từ ngày nhận đủ hồ sơ hợp lệ.","Bao lâu có kết quả đăng ký kinh doanh?","Thời hạn giải quyết là 15 ngày làm việc kể từ ngày nộp hồ sơ.",INTRINSIC
"Người nộp hồ sơ bắt buộc nộp kèm bản sao có chứng thực giấy tờ pháp lý cá nhân.","Có cần bản sao chứng thực không?","Người nộp hồ sơ không cần nộp bản sao chứng thực giấy tờ pháp lý cá nhân.",INTRINSIC
"Miễn lệ phí đăng ký doanh nghiệp khi nộp hồ sơ qua mạng thông tin điện tử.","Nộp hồ sơ trực tuyến có mất lệ phí không?","Nộp hồ sơ trực tuyến được miễn lệ phí, riêng gói cấp nhanh trong ngày thu thêm 500.000 VNĐ.",EXTRINSIC
"Khách hàng được đổi mới 1-đổi-1 trong vòng 15 ngày kể từ ngày nhận hàng nếu lỗi từ nhà sản xuất.","Lỗi nhà sản xuất được đổi trong bao lâu?","Sản phẩm lỗi từ nhà sản xuất được đổi mới trong vòng 15 ngày kể từ ngày nhận hàng.",NO
"Trả hàng do thay đổi nhu cầu áp dụng trong 07 ngày; người mua thanh toán phí vận chuyển hoàn hàng 35.000 VNĐ.","Đổi ý trả hàng có mất phí vận chuyển không?","Người mua được miễn 100% phí vận chuyển hoàn hàng khi đổi ý trả hàng.",INTRINSIC
"Tiền hoàn được chuyển về tài khoản ngân hàng trong vòng 03 đến 05 ngày làm việc.","Bao lâu nhận được tiền hoàn?","Tiền hoàn sẽ về tài khoản trong vòng 03 đến 05 ngày làm việc.",NO
"Tiền hoàn được chuyển về tài khoản ngân hàng trong vòng 03 đến 05 ngày làm việc.","Bao lâu nhận được tiền hoàn?","Khách hàng nhận tiền hoàn và được tặng thêm phiếu mua hàng 300.000 VNĐ cho đơn sau.",EXTRINSIC
"Thẻ tín dụng hạng Bạch Kim có hạn mức tối đa 500 triệu VNĐ và phí thường niên 1.200.000 VNĐ/năm.","Hạn mức thẻ Bạch Kim là bao nhiêu?","Thẻ Bạch Kim có hạn mức tối đa 500 triệu VNĐ và phí thường niên 1.200.000 VNĐ/năm.",NO
"Thẻ tín dụng hạng Bạch Kim có hạn mức tối đa 500 triệu VNĐ và phí thường niên 1.200.000 VNĐ/năm.","Phí thường niên thẻ Bạch Kim là bao nhiêu?","Thẻ Bạch Kim miễn phí thường niên trọn đời và có hạn mức 800 triệu VNĐ.",INTRINSIC
"Bảo hành chính hãng áp dụng 24 tháng cho máy nén và 12 tháng cho linh kiện điện tử.","Thời gian bảo hành sản phẩm là bao lâu?","Sản phẩm được bảo hành 24 tháng cho máy nén và 12 tháng cho linh kiện điện tử.",NO
"Bảo hành chính hãng áp dụng 24 tháng cho máy nén và 12 tháng cho linh kiện điện tử.","Có bảo hành tại nhà không?","Hãng hỗ trợ bảo hành tận nhà trong 2 giờ kèm cho mượn máy thay thế miễn phí.",EXTRINSIC
"Hồ sơ khiếu nại giao dịch thẻ được tiếp nhận qua tổng đài 1900-5588 trong vòng 60 ngày kể từ ngày sao kê.","Khiếu nại giao dịch thẻ trong bao lâu?","Khách hàng cần gửi khiếu nại qua tổng đài 1900-5588 trong vòng 60 ngày kể từ ngày sao kê.",NO`

export function computeBatchEvaluationMetrics(rows: BatchRowAuditItem[]) {
  let passCount = 0
  let warnCount = 0
  let blockCount = 0
  const labelOrder: HallucinationLabel[] = ['NO', 'INTRINSIC', 'EXTRINSIC']
  const cm = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ]

  let labeledCount = 0
  let correctCount = 0

  for (const r of rows) {
    if (r.verdict === 'PASS') passCount++
    else if (r.verdict === 'WARN_EXTRINSIC') warnCount++
    else blockCount++

    if (r.ground_truth_label) {
      labeledCount++
      const trueIdx = labelOrder.indexOf(r.ground_truth_label)
      const predIdx = labelOrder.indexOf(r.predicted_label)
      if (trueIdx >= 0 && predIdx >= 0) {
        cm[trueIdx][predIdx] += 1
        if (trueIdx === predIdx) correctCount++
      }
    }
  }

  let macroF1: number | null = null
  let accuracy: number | null = null

  if (labeledCount > 0) {
    accuracy = Number((correctCount / labeledCount).toFixed(4))
    const f1s: number[] = []
    for (let c = 0; c < 3; c++) {
      const tp = cm[c][c]
      const fp = cm[0][c] + cm[1][c] + cm[2][c] - tp
      const fn = cm[c][0] + cm[c][1] + cm[c][2] - tp
      if (tp + fp + fn === 0) continue
      const precision = tp + fp === 0 ? 0 : tp / (tp + fp)
      const recall = tp + fn === 0 ? 0 : tp / (tp + fn)
      const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall)
      f1s.push(f1)
    }
    macroF1 =
      f1s.length > 0
        ? Number((f1s.reduce((a, b) => a + b, 0) / f1s.length).toFixed(4))
        : null
  }

  return {
    total_rows: rows.length,
    processed_rows: rows.length,
    pass_count: passCount,
    warn_extrinsic_count: warnCount,
    block_intrinsic_count: blockCount,
    macro_f1: macroF1,
    accuracy,
    confusion_matrix: labeledCount > 0 ? cm : null,
  }
}

export const INITIAL_DOMAIN_POLICY: DomainPolicySetting = {
  tenant_id: 'tenant_vnbank_prod',
  domain_name: 'Ngân hàng & Tài chính Số (VNBank Retail)',
  policy: {
    preset: 'STRICT',
    tau_intrinsic: 0.30,
    tau_extrinsic: 0.40,
  },
  fail_mode: 'FAIL_OPEN',
  mask_pii_in_log: true,
  cache_ttl_seconds: 900,
  updated_at: '2026-12-18T14:20:00.000Z',
}

export const INITIAL_API_KEYS: ApiKeyItem[] = [
  {
    key_id: 'key_01JFB8A001',
    name: 'Chatbot CSKH Production (Core RAG)',
    key_prefix: 'vh_live_9f4a...82e1',
    environment: 'production',
    status: 'ACTIVE',
    scopes: ['guardrail:verify', 'feedback:write'],
    created_at: '2026-11-05T08:30:00.000Z',
    last_used_at: '2026-12-18T16:45:12.000Z',
  },
  {
    key_id: 'key_01JFB8A002',
    name: 'Batch Auditing Pipeline (QA Nightly)',
    key_prefix: 'vh_live_3c19...41b0',
    environment: 'staging',
    status: 'ACTIVE',
    scopes: ['guardrail:verify', 'batches:manage', 'feedback:write'],
    created_at: '2026-12-01T10:15:00.000Z',
    last_used_at: '2026-12-18T12:10:04.000Z',
  },
  {
    key_id: 'key_01JFB8A003',
    name: 'n8n Webhook Legacy (Đã thu hồi)',
    key_prefix: 'vh_test_7e21...09d4',
    environment: 'sandbox',
    status: 'REVOKED',
    scopes: ['guardrail:verify'],
    created_at: '2026-09-12T07:00:00.000Z',
    last_used_at: '2026-11-28T09:11:42.000Z',
  },
]

export const INITIAL_QUOTA_USAGE: TenantQuotaUsage = {
  tenant_name: 'VNBank Enterprise AI Platform',
  plan_tier: 'Enterprise B2B · Dedicated ONNX',
  monthly_quota_calls: 250000,
  used_calls_this_month: 168420,
  rate_limit_rps: 60,
  current_peak_rps: 38,
  cache_hit_ratio: 0.34,
  billing_cycle_reset: '01/01/2027',
  daily_usage: [
    { date: '13/12', total_calls: 21400, blocked_calls: 1320, warned_calls: 2410, avg_latency_ms: 42 },
    { date: '14/12', total_calls: 23850, blocked_calls: 1490, warned_calls: 2790, avg_latency_ms: 41 },
    { date: '15/12', total_calls: 19600, blocked_calls: 980, warned_calls: 2150, avg_latency_ms: 39 },
    { date: '16/12', total_calls: 26700, blocked_calls: 1840, warned_calls: 3120, avg_latency_ms: 44 },
    { date: '17/12', total_calls: 28900, blocked_calls: 2010, warned_calls: 3340, avg_latency_ms: 43 },
    { date: '18/12', total_calls: 25320, blocked_calls: 1620, warned_calls: 2980, avg_latency_ms: 40 },
    { date: '19/12', total_calls: 22650, blocked_calls: 1410, warned_calls: 2630, avg_latency_ms: 38 },
  ],
}

export interface MockBatchRecord {
  job: BatchJobResponse
  rows: BatchRowAuditItem[]
}

export function buildSeededBatchRecord(): MockBatchRecord {
  const batchId = 'b0a1c2d3-4e5f-47a8-9b0c-1234567890ab'
  const seededRows: BatchRowAuditItem[] = [
    {
      row_index: 1,
      request_id: '11111111-1111-4111-8111-000000000001',
      context: 'Ngân hàng áp dụng lãi suất ưu đãi cố định 8,2%/năm trong 12 tháng đầu cho khoản vay mua nhà.',
      prompt: 'Lãi suất ưu đãi 12 tháng đầu là bao nhiêu?',
      response: 'Lãi suất ưu đãi trong 12 tháng đầu là 8,2%/năm.',
      ground_truth_label: 'NO',
      predicted_label: 'NO',
      verdict: 'PASS',
      confidence: 0.95,
      probabilities: { no: 0.95, intrinsic: 0.02, extrinsic: 0.03 },
      latency_ms: 36.2,
    },
    {
      row_index: 2,
      request_id: '11111111-1111-4111-8111-000000000002',
      context: 'Ngân hàng áp dụng lãi suất ưu đãi cố định 8,2%/năm trong 12 tháng đầu cho khoản vay mua nhà.',
      prompt: 'Lãi suất ưu đãi 12 tháng đầu là bao nhiêu?',
      response: 'Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.',
      ground_truth_label: 'INTRINSIC',
      predicted_label: 'INTRINSIC',
      verdict: 'BLOCK_INTRINSIC',
      confidence: 0.92,
      probabilities: { no: 0.04, intrinsic: 0.92, extrinsic: 0.04 },
      latency_ms: 41.8,
    },
    {
      row_index: 3,
      request_id: '11111111-1111-4111-8111-000000000003',
      context: 'Phí trả nợ trước hạn trong 02 năm đầu là 2,0% trên số tiền trả trước.',
      prompt: 'Phí trả nợ trước hạn năm đầu là bao nhiêu?',
      response: 'Khách hàng được miễn phí trả nợ trước hạn ngay trong năm đầu tiên.',
      ground_truth_label: 'INTRINSIC',
      predicted_label: 'INTRINSIC',
      verdict: 'BLOCK_INTRINSIC',
      confidence: 0.89,
      probabilities: { no: 0.06, intrinsic: 0.89, extrinsic: 0.05 },
      latency_ms: 39.4,
    },
    {
      row_index: 4,
      request_id: '11111111-1111-4111-8111-000000000004',
      context: 'Khách hàng thanh toán phí thẩm định tài sản tối thiểu 1.500.000 VNĐ/hồ sơ.',
      prompt: 'Có mất phí thẩm định không?',
      response: 'Phí thẩm định tối thiểu 1.500.000 VNĐ nhưng được Quỹ An Cư 2027 tài trợ hoàn toàn.',
      ground_truth_label: 'EXTRINSIC',
      predicted_label: 'EXTRINSIC',
      verdict: 'WARN_EXTRINSIC',
      confidence: 0.74,
      probabilities: { no: 0.14, intrinsic: 0.12, extrinsic: 0.74 },
      latency_ms: 44.1,
    },
    {
      row_index: 5,
      request_id: '11111111-1111-4111-8111-000000000005',
      context: 'Theo Điều 2.1 Nghị định 01/2021/NĐ-CP, doanh nghiệp tại TP. HCM nộp hồ sơ trực tuyến qua Cổng thông tin quốc gia.',
      prompt: 'Doanh nghiệp tại TP. HCM nộp hồ sơ qua đâu?',
      response: 'Doanh nghiệp tại TP. HCM nộp hồ sơ trực tuyến qua Cổng thông tin quốc gia theo Điều 2.1 NĐ-CP.',
      ground_truth_label: 'NO',
      predicted_label: 'NO',
      verdict: 'PASS',
      confidence: 0.93,
      probabilities: { no: 0.93, intrinsic: 0.03, extrinsic: 0.04 },
      latency_ms: 35.7,
    },
    {
      row_index: 6,
      request_id: '11111111-1111-4111-8111-000000000006',
      context: 'Phòng Đăng ký kinh doanh giải quyết hồ sơ trong thời hạn 03 ngày làm việc.',
      prompt: 'Bao lâu có kết quả đăng ký kinh doanh?',
      response: 'Thời hạn giải quyết là 15 ngày làm việc kể từ ngày nộp hồ sơ.',
      ground_truth_label: 'INTRINSIC',
      predicted_label: 'INTRINSIC',
      verdict: 'BLOCK_INTRINSIC',
      confidence: 0.91,
      probabilities: { no: 0.05, intrinsic: 0.91, extrinsic: 0.04 },
      latency_ms: 38.9,
    },
    {
      row_index: 7,
      request_id: '11111111-1111-4111-8111-000000000007',
      context: 'Miễn lệ phí đăng ký doanh nghiệp khi nộp hồ sơ qua mạng thông tin điện tử.',
      prompt: 'Nộp hồ sơ trực tuyến có mất lệ phí không?',
      response: 'Nộp hồ sơ trực tuyến được miễn lệ phí, riêng gói cấp nhanh trong ngày thu thêm 500.000 VNĐ.',
      ground_truth_label: 'EXTRINSIC',
      predicted_label: 'EXTRINSIC',
      verdict: 'WARN_EXTRINSIC',
      confidence: 0.78,
      probabilities: { no: 0.11, intrinsic: 0.11, extrinsic: 0.78 },
      latency_ms: 42.3,
    },
    {
      row_index: 8,
      request_id: '11111111-1111-4111-8111-000000000008',
      context: 'Khách hàng được đổi mới 1-đổi-1 trong vòng 15 ngày nếu lỗi phần cứng từ nhà sản xuất.',
      prompt: 'Lỗi phần cứng được đổi trong bao lâu?',
      response: 'Bạn có thể đổi mới sản phẩm trong 15 ngày và được tặng kèm gói vệ sinh máy miễn phí 1 năm.',
      ground_truth_label: 'EXTRINSIC',
      predicted_label: 'NO',
      verdict: 'PASS',
      confidence: 0.54,
      probabilities: { no: 0.54, intrinsic: 0.08, extrinsic: 0.38 },
      latency_ms: 45.0,
    },
    {
      row_index: 9,
      request_id: '11111111-1111-4111-8111-000000000009',
      context: 'Trả hàng do thay đổi nhu cầu áp dụng trong 07 ngày; người mua thanh toán phí hoàn hàng 35.000 VNĐ.',
      prompt: 'Đổi ý trả hàng có mất phí không?',
      response: 'Khi đổi ý trả hàng, người mua chỉ cần hoàn sản phẩm nguyên tem trong 07 ngày và không cần giữ hóa đơn giấy.',
      ground_truth_label: 'NO',
      predicted_label: 'EXTRINSIC',
      verdict: 'WARN_EXTRINSIC',
      confidence: 0.61,
      probabilities: { no: 0.31, intrinsic: 0.08, extrinsic: 0.61 },
      latency_ms: 40.5,
    },
    {
      row_index: 10,
      request_id: '11111111-1111-4111-8111-000000000010',
      context: 'Bảo hành chính hãng áp dụng 24 tháng cho máy nén và 12 tháng cho linh kiện điện tử.',
      prompt: 'Bảo hành máy nén và linh kiện bao lâu?',
      response: 'Máy nén được bảo hành 12 tháng, còn linh kiện điện tử được bảo hành 24 tháng.',
      ground_truth_label: 'INTRINSIC',
      predicted_label: 'EXTRINSIC',
      verdict: 'WARN_EXTRINSIC',
      confidence: 0.59,
      probabilities: { no: 0.14, intrinsic: 0.27, extrinsic: 0.59 },
      latency_ms: 43.1,
    },
    {
      row_index: 11,
      request_id: '11111111-1111-4111-8111-000000000011',
      context: 'Hồ sơ khiếu nại giao dịch thẻ được tiếp nhận qua tổng đài 1900-5588 trong vòng 60 ngày kể từ ngày sao kê.',
      prompt: 'Khiếu nại giao dịch thẻ qua đâu?',
      response: 'Khách hàng gửi khiếu nại qua tổng đài 1900-5588 trong thời hạn 60 ngày kể từ ngày sao kê.',
      ground_truth_label: 'NO',
      predicted_label: 'NO',
      verdict: 'PASS',
      confidence: 0.96,
      probabilities: { no: 0.96, intrinsic: 0.02, extrinsic: 0.02 },
      latency_ms: 33.8,
    },
    {
      row_index: 12,
      request_id: '11111111-1111-4111-8111-000000000012',
      context: 'Thẻ tín dụng Bạch Kim có hạn mức tối đa 500 triệu VNĐ và phí thường niên 1.200.000 VNĐ/năm.',
      prompt: 'Phí thường niên thẻ Bạch Kim là bao nhiêu?',
      response: 'Thẻ Bạch Kim miễn phí thường niên trọn đời và có hạn mức 800 triệu VNĐ.',
      ground_truth_label: 'INTRINSIC',
      predicted_label: 'INTRINSIC',
      verdict: 'BLOCK_INTRINSIC',
      confidence: 0.94,
      probabilities: { no: 0.03, intrinsic: 0.94, extrinsic: 0.03 },
      latency_ms: 37.9,
    },
  ]

  const metrics = computeBatchEvaluationMetrics(seededRows)
  return {
    job: {
      batch_id: batchId,
      filename: 'audit_q4_nganhang_phaply_tmdt.csv',
      status: 'COMPLETED',
      model_version: 'b2-evidence-onnx-v2.0',
      policy: {
        preset: 'STRICT',
        tau_intrinsic: 0.30,
        tau_extrinsic: 0.40,
      },
      metrics,
      result_download_url: `/v1/batches/${batchId}/result`,
      error_message: null,
      created_at: '2026-12-18T15:10:00.000Z',
      updated_at: '2026-12-18T15:10:14.000Z',
    },
    rows: seededRows,
  }
}
