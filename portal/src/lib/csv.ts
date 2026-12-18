import type { BatchRowAuditItem, HallucinationLabel } from '../types/contracts'

export interface ParsedCsvRow {
  rowIndex: number
  context: string
  prompt: string
  response: string
  label: HallucinationLabel | null
}

export interface CsvValidationResult {
  valid: boolean
  hasGroundTruthLabel: boolean
  headers: string[]
  rows: ParsedCsvRow[]
  errors: string[]
  warnings: string[]
}

const VALID_LABELS = new Set<string>(['NO', 'INTRINSIC', 'EXTRINSIC'])

/**
 * RFC-4180 CSV parser nhẹ chạy thuần trình duyệt (hỗ trợ dấu phẩy trong ngoặc kép & xuống dòng)
 */
export function parseCsvMatrix(csvText: string): string[][] {
  const clean = csvText.replace(/^\uFEFF/, '')
  const rows: string[][] = []
  let row: string[] = []
  let field = ''
  let inQuotes = false

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i]
    const next = clean[i + 1]

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"'
        i++
      } else if (ch === '"') {
        inQuotes = false
      } else {
        field += ch
      }
    } else {
      if (ch === '"') {
        inQuotes = true
      } else if (ch === ',') {
        row.push(field)
        field = ''
      } else if (ch === '\r' && next === '\n') {
        row.push(field)
        rows.push(row)
        row = []
        field = ''
        i++
      } else if (ch === '\n' || ch === '\r') {
        row.push(field)
        rows.push(row)
        row = []
        field = ''
      } else {
        field += ch
      }
    }
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field)
    rows.push(row)
  }

  return rows.filter((r) => r.some((cell) => cell.trim() !== ''))
}

/**
 * Kiểm tra schema CSV trước khi upload:
 * Bắt buộc: context, prompt, response
 * Tùy chọn: label (chỉ nhận NO | INTRINSIC | EXTRINSIC)
 */
export function validateAuditCsv(csvText: string): CsvValidationResult {
  const errors: string[] = []
  const warnings: string[] = []
  const matrix = parseCsvMatrix(csvText)

  if (matrix.length < 2) {
    return {
      valid: false,
      hasGroundTruthLabel: false,
      headers: matrix[0] ?? [],
      rows: [],
      errors: ['Tệp CSV cần tối thiểu 1 dòng tiêu đề và 1 dòng dữ liệu.'],
      warnings: [],
    }
  }

  const rawHeaders = matrix[0].map((h) => h.trim())
  const normalizedHeaders = rawHeaders.map((h) => h.toLowerCase())

  const idxContext = normalizedHeaders.indexOf('context')
  const idxPrompt = normalizedHeaders.indexOf('prompt')
  const idxResponse = normalizedHeaders.indexOf('response')
  const idxLabel = normalizedHeaders.indexOf('label')

  const missing: string[] = []
  if (idxContext === -1) missing.push('context')
  if (idxPrompt === -1) missing.push('prompt')
  if (idxResponse === -1) missing.push('response')

  if (missing.length > 0) {
    errors.push(`Thiếu cột bắt buộc theo hợp đồng dữ liệu: ${missing.join(', ')}.`)
  }

  if (errors.length > 0) {
    return {
      valid: false,
      hasGroundTruthLabel: idxLabel !== -1,
      headers: rawHeaders,
      rows: [],
      errors,
      warnings,
    }
  }

  const rows: ParsedCsvRow[] = []
  let hasLabelValues = false

  for (let i = 1; i < matrix.length; i++) {
    const cells = matrix[i]
    const context = (cells[idxContext] ?? '').trim()
    const prompt = (cells[idxPrompt] ?? '').trim()
    const response = (cells[idxResponse] ?? '').trim()
    const rawLabel = idxLabel !== -1 ? (cells[idxLabel] ?? '').trim().toUpperCase() : ''

    if (!context || !prompt || !response) {
      errors.push(`Dòng ${i + 1}: Thiếu nội dung ở cột context, prompt hoặc response.`)
      continue
    }

    let label: HallucinationLabel | null = null
    if (rawLabel) {
      if (!VALID_LABELS.has(rawLabel)) {
        errors.push(
          `Dòng ${i + 1}: Giá trị cột label "${rawLabel}" không hợp lệ (chỉ chấp nhận NO, INTRINSIC, EXTRINSIC).`,
        )
        continue
      }
      label = rawLabel as HallucinationLabel
      hasLabelValues = true
    }

    rows.push({
      rowIndex: i,
      context,
      prompt,
      response,
      label,
    })
  }

  if (idxLabel !== -1 && !hasLabelValues) {
    warnings.push('Có cột label nhưng toàn bộ giá trị đang trống — sẽ bỏ qua tính Macro-F1 và Ma trận nhầm lẫn.')
  } else if (idxLabel === -1) {
    warnings.push('Không có cột label — hệ thống vẫn kiểm chứng toàn bộ lô nhưng không tính Macro-F1 / Accuracy.')
  }

  return {
    valid: errors.length === 0 && rows.length > 0,
    hasGroundTruthLabel: hasLabelValues,
    headers: rawHeaders,
    rows,
    errors: errors.slice(0, 8),
    warnings,
  }
}

function escapeCsvCell(value: string | number | null | undefined): string {
  const s = value === null || value === undefined ? '' : String(value)
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`
  }
  return s
}

export function exportBatchResultsToCsv(rows: BatchRowAuditItem[]): string {
  const headers = [
    'row_index',
    'request_id',
    'context',
    'prompt',
    'response',
    'ground_truth_label',
    'predicted_label',
    'verdict',
    'confidence',
    'prob_no',
    'prob_intrinsic',
    'prob_extrinsic',
    'latency_ms',
  ]

  const lines = [
    headers.join(','),
    ...rows.map((r) =>
      [
        r.row_index,
        r.request_id,
        r.context,
        r.prompt,
        r.response,
        r.ground_truth_label ?? '',
        r.predicted_label,
        r.verdict,
        r.confidence.toFixed(4),
        r.probabilities.no.toFixed(4),
        r.probabilities.intrinsic.toFixed(4),
        r.probabilities.extrinsic.toFixed(4),
        r.latency_ms.toFixed(1),
      ]
        .map(escapeCsvCell)
        .join(','),
    ),
  ]

  // UTF-8 BOM để mở trực tiếp trên Microsoft Excel không bị lỗi phông tiếng Việt
  return '\uFEFF' + lines.join('\r\n')
}
