import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Download,
  Filter,
  Flag,
  Play,
  RefreshCw,
  Upload,
  X,
} from 'lucide-react'
import type {
  HallucinationLabel,
  PolicyConfig,
  PolicyPreset,
} from '../types/contracts'
import { HALLUCINATION_LABELS } from '../types/contracts'
import {
  evaluateBatchCsv,
  getModelsCatalog,
  submitFeedback,
  type BatchEvaluateResponse,
  type ModelCatalogItem,
} from '../lib/api'
import { validateAuditCsv, type CsvValidationResult } from '../lib/csv'
import { createPolicyFromPreset, labelMeta, verdictMeta } from '../lib/policy'

interface MatrixFilter {
  actual: HallucinationLabel
  predicted: HallucinationLabel
}

export function BatchAuditingPage() {
  const [models, setModels] = useState<ModelCatalogItem[]>([])
  const [selectedModelId, setSelectedModelId] = useState<string>('b0_tfidf_svm')
  const [batchPolicy, setBatchPolicy] = useState<PolicyConfig>(createPolicyFromPreset('BALANCED'))

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [validation, setValidation] = useState<CsvValidationResult | null>(null)
  const [isRunning, setIsRunning] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const [batchResult, setBatchResult] = useState<BatchEvaluateResponse | null>(null)
  const [matrixFilter, setMatrixFilter] = useState<MatrixFilter | null>(null)
  const [onlyMismatches, setOnlyMismatches] = useState<boolean>(false)
  const [flaggingRowId, setFlaggingRowId] = useState<string | null>(null)
  const [flaggedMap, setFlaggedMap] = useState<Record<string, string>>({})
  const [feedbackBanner, setFeedbackBanner] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    void (async () => {
      try {
        const cat = await getModelsCatalog()
        setModels(cat.models)
        if (cat.active_default_model) {
          setSelectedModelId(cat.active_default_model)
        }
      } catch {
        // fallback to default model
      }
    })()
  }, [])

  const handleFileSelected = async (file: File | null) => {
    if (!file) return
    setSelectedFile(file)
    setError(null)
    const text = await file.text()
    setValidation(validateAuditCsv(text))
  }

  const handleRunEvaluation = async () => {
    if (!selectedFile || !validation?.valid) return
    setIsRunning(true)
    setError(null)
    setMatrixFilter(null)
    setOnlyMismatches(false)
    setFlaggedMap({})
    setFeedbackBanner(null)
    try {
      const res = await evaluateBatchCsv({
        file: selectedFile,
        modelId: selectedModelId,
        policy: batchPolicy,
      })
      setBatchResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể chạy đánh giá hàng loạt.')
    } finally {
      setIsRunning(false)
    }
  }

  const handleOneClickFlag = async (row: BatchEvaluateResponse['rows'][number]) => {
    setFlaggingRowId(row.request_id)
    setFeedbackBanner(null)
    try {
      const corrected: HallucinationLabel =
        row.ground_truth_label && row.ground_truth_label !== row.predicted_label
          ? row.ground_truth_label
          : row.predicted_label === 'NO'
            ? 'INTRINSIC'
            : 'NO'

      const fb = await submitFeedback({
        request_id: row.request_id,
        context: row.context,
        prompt: row.prompt,
        response: row.response,
        predicted_label: row.predicted_label,
        corrected_label: corrected,
        notes: `Báo sai từ Batch #${batchResult?.batch_id.slice(0, 8)} (dòng #${row.row_index})`,
      })
      setFlaggedMap((prev) => ({ ...prev, [row.request_id]: fb.feedback_id }))
      setFeedbackBanner(
        `Đã lưu phản hồi dòng #${row.row_index} (${row.predicted_label} → ${corrected}) vào feedback_pool [${fb.feedback_id.slice(0, 8)}].`,
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lỗi gửi báo sai.')
    } finally {
      setFlaggingRowId(null)
    }
  }

  const rows = batchResult?.rows ?? []
  const filteredRows = useMemo(() => {
    return rows.filter((r) => {
      if (matrixFilter) {
        return (
          r.ground_truth_label === matrixFilter.actual &&
          r.predicted_label === matrixFilter.predicted
        )
      }
      if (onlyMismatches) {
        return r.ground_truth_label !== null && r.ground_truth_label !== r.predicted_label
      }
      return true
    })
  }, [rows, matrixFilter, onlyMismatches])

  const metrics = batchResult?.metrics ?? null
  const confusionMatrix = metrics?.confusion_matrix ?? null

  return (
    <div className="space-y-5">
      {/* Khối 1: Upload CSV thật + chọn model & policy */}
      <section className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-[#09090B]">
              Đánh giá hàng loạt từ tệp CSV thực tế (/api/evaluate)
            </h2>
            <p className="text-xs text-[#52525B]">
              Tải lên tệp CSV có các cột <code className="font-mono text-sky-600">context</code>,{' '}
              <code className="font-mono text-sky-600">prompt</code>,{' '}
              <code className="font-mono text-sky-600">response</code> (khuyến nghị thêm cột{' '}
              <code className="font-mono text-sky-600">label</code> từ <code className="font-mono">data/splits/p1_test.csv</code> để tính Macro-F1 & Ma trận 3×3).
            </p>
          </div>

          <select
            aria-label="Chọn mô hình đánh giá"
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
        </div>

        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault()
            void handleFileSelected(e.dataTransfer.files?.[0] ?? null)
          }}
          onClick={() => fileInputRef.current?.click()}
          className="mt-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-zinc-300 bg-[#F8FAFC] px-4 py-6 text-center transition hover:border-sky-500 hover:bg-sky-50/60"
        >
          <Upload className="h-6 w-6 text-sky-500" />
          <p className="mt-1.5 text-xs font-semibold text-[#09090B]">
            {selectedFile
              ? `Đã chọn: ${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KB)`
              : 'Kéo thả tệp .csv vào đây hoặc bấm để chọn tệp từ máy (VD: data/splits/p1_test.csv)'}
          </p>
          <p className="mt-0.5 text-[11px] text-[#52525B]">
            Tự động kiểm tra schema UTF-8 trước khi chạy suy luận thật và che PII trước khi xuất CSV kết quả.
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => void handleFileSelected(e.target.files?.[0] ?? null)}
          />
        </div>

        {validation && (
          <div
            className={`mt-3 rounded-lg border p-3 text-xs ${
              validation.valid
                ? 'border-emerald-200 bg-emerald-50/70 text-emerald-900'
                : 'border-rose-200 bg-rose-50 text-rose-900'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-semibold">
                {validation.valid ? (
                  <>
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    Schema hợp lệ — {validation.rows.length} dòng sẵn sàng đánh giá
                  </>
                ) : (
                  <>
                    <AlertCircle className="h-4 w-4 text-rose-600" />
                    Schema không đạt yêu cầu
                  </>
                )}
              </div>
              {validation.hasGroundTruthLabel && (
                <span className="rounded bg-white/85 px-2 py-0.5 text-[10px] font-bold text-emerald-700">
                  Có cột ground-truth label
                </span>
              )}
            </div>
            {validation.errors.length > 0 && (
              <ul className="mt-1.5 list-disc pl-4 text-[11px]">
                {validation.errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-zinc-100 pt-3">
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-[#52525B]">Chính sách ngưỡng:</span>
            <div className="flex rounded-lg border border-[#E4E4E7] bg-[#F8FAFC] p-0.5">
              {(['STRICT', 'BALANCED'] as Exclude<PolicyPreset, 'CUSTOM'>[]).map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => setBatchPolicy(createPolicyFromPreset(p))}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition ${
                    batchPolicy.preset === p
                      ? 'bg-sky-500 text-white'
                      : 'text-[#52525B] hover:text-[#09090B]'
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
            <span className="font-mono text-[11px] text-[#52525B]">
              (τ_int={batchPolicy.tau_intrinsic.toFixed(2)}, τ_ext={batchPolicy.tau_extrinsic.toFixed(2)})
            </span>
          </div>

          <button
            type="button"
            disabled={!validation?.valid || isRunning}
            onClick={() => void handleRunEvaluation()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-sky-600 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isRunning ? (
              <RefreshCw className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {isRunning ? 'Đang suy luận...' : 'Chạy đánh giá CSV thật'}
          </button>
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
            {error}
          </div>
        )}
      </section>

      {/* Khối 2: KPI Macro-F1 / Accuracy / Per-class F1 + Ma trận nhầm lẫn 3×3 tương tác */}
      {batchResult && metrics && (
        <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="grid grid-cols-2 gap-3 xl:col-span-5">
            <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
                Macro-F1
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-sky-600">
                {metrics.macro_f1 !== null ? `${(metrics.macro_f1 * 100).toFixed(2)}%` : 'N/A'}
              </div>
              {metrics.per_class_f1 && (
                <div className="mt-1 font-mono text-[10px] text-[#52525B]">
                  NO {(metrics.per_class_f1.no * 100).toFixed(1)}% · INT {(metrics.per_class_f1.intrinsic * 100).toFixed(1)}% · EXT {(metrics.per_class_f1.extrinsic * 100).toFixed(1)}%
                </div>
              )}
            </div>

            <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
                Accuracy
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-[#09090B]">
                {metrics.accuracy !== null ? `${(metrics.accuracy * 100).toFixed(2)}%` : 'N/A'}
              </div>
              <div className="mt-1 font-mono text-[10.5px] text-[#52525B]">
                {metrics.total_rows} mẫu · {batchResult.latency_ms} ms tổng
              </div>
            </div>

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5">
              <div className="text-[11px] font-semibold text-emerald-800">PASS</div>
              <div className="mt-1 font-mono text-xl font-bold text-emerald-700">
                {metrics.pass_count}
              </div>
            </div>

            <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5">
              <div className="text-[11px] font-semibold text-amber-800">WARN_EXTRINSIC</div>
              <div className="mt-1 font-mono text-xl font-bold text-amber-700">
                {metrics.warn_extrinsic_count}
              </div>
            </div>

            <div className="col-span-2 rounded-xl border border-rose-200 bg-rose-50/70 p-3.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-rose-800">
                  BLOCK_INTRINSIC (Mâu thuẫn nội tại)
                </span>
                <span className="font-mono text-xl font-bold text-rose-700">
                  {metrics.block_intrinsic_count}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs xl:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-[#09090B]">
                  Ma trận nhầm lẫn 3×3 tương tác (Confusion Matrix)
                </h3>
                <p className="text-xs text-[#52525B]">
                  Bấm vào từng ô (Thực tế × Dự đoán) để lọc danh sách mẫu đoán sai bên dưới.
                </p>
              </div>
              {matrixFilter && (
                <button
                  type="button"
                  onClick={() => setMatrixFilter(null)}
                  className="inline-flex items-center gap-1 rounded-lg bg-sky-100 px-2.5 py-1 text-xs font-semibold text-sky-800 hover:bg-sky-200/80"
                >
                  <X className="h-3.5 w-3.5" />
                  Lọc: {matrixFilter.actual} → {matrixFilter.predicted}
                </button>
              )}
            </div>

            {confusionMatrix ? (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-separate border-spacing-1.5 text-center text-xs">
                  <thead>
                    <tr>
                      <th className="w-32 px-2 py-1 text-left text-[11px] font-semibold text-[#52525B]">
                        Thực tế \ Dự đoán
                      </th>
                      {HALLUCINATION_LABELS.map((pred) => (
                        <th
                          key={pred}
                          className="rounded bg-[#F8FAFC] px-2 py-1.5 font-mono text-[11px] font-bold text-[#09090B] ring-1 ring-[#E4E4E7]"
                        >
                          {pred}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {HALLUCINATION_LABELS.map((actual, rIdx) => (
                      <tr key={actual}>
                        <td className="rounded bg-[#F8FAFC] px-2.5 py-2 text-left font-mono text-[11px] font-bold text-[#09090B] ring-1 ring-[#E4E4E7]">
                          {actual}
                        </td>
                        {HALLUCINATION_LABELS.map((pred, cIdx) => {
                          const count = confusionMatrix[rIdx]?.[cIdx] ?? 0
                          const isDiag = rIdx === cIdx
                          const isSelected =
                            matrixFilter?.actual === actual &&
                            matrixFilter?.predicted === pred
                          const cellStyle = isSelected
                            ? 'bg-sky-500 text-white ring-2 ring-sky-300'
                            : count === 0
                              ? 'bg-[#F8FAFC] text-zinc-300'
                              : isDiag
                                ? 'bg-emerald-50 text-emerald-900 hover:bg-emerald-100 border border-emerald-200'
                                : 'bg-rose-50 text-rose-900 hover:bg-rose-100 border border-rose-200'

                          return (
                            <td key={pred} className="p-0">
                              <button
                                type="button"
                                disabled={count === 0}
                                onClick={() =>
                                  setMatrixFilter((prev) =>
                                    prev?.actual === actual && prev?.predicted === pred
                                      ? null
                                      : { actual, predicted: pred },
                                  )
                                }
                                className={`flex h-12 w-full flex-col items-center justify-center rounded-lg font-mono transition disabled:cursor-default ${cellStyle}`}
                              >
                                <span className="text-base font-bold">{count}</span>
                                <span className="text-[9.5px] opacity-75">
                                  {isDiag ? 'Đúng' : count > 0 ? 'Nhầm lẫn' : '—'}
                                </span>
                              </button>
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="mt-4 rounded-lg border border-dashed border-[#E4E4E7] bg-[#F8FAFC] p-6 text-center text-xs text-[#52525B]">
                Tệp CSV này không có cột <code className="font-mono text-[#09090B]">label</code> nên chỉ trả về kết quả dự đoán (không có Ma trận 3×3).
              </div>
            )}
          </div>
        </section>
      )}

      {/* Khối 3: Bảng chi tiết từng mẫu + lọc lỗi + Báo sai + Tải CSV */}
      {batchResult && (
        <section className="rounded-xl border border-[#E4E4E7] bg-white shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 px-4 py-3">
            <div className="flex items-center gap-2">
              <Filter className="h-4 w-4 text-sky-500" />
              <h3 className="text-sm font-bold text-[#09090B]">
                Danh sách mẫu đánh giá ({filteredRows.length}/{rows.length})
              </h3>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setMatrixFilter(null)
                  setOnlyMismatches((v) => !v)
                }}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  onlyMismatches
                    ? 'border-rose-300 bg-rose-50 text-rose-800'
                    : 'border-[#E4E4E7] bg-white text-[#09090B] hover:border-sky-300 hover:bg-sky-50'
                }`}
              >
                {onlyMismatches ? 'Đang lọc: Chỉ mẫu đoán sai' : 'Lọc mẫu đoán sai'}
              </button>

              {(matrixFilter || onlyMismatches) && (
                <button
                  type="button"
                  onClick={() => {
                    setMatrixFilter(null)
                    setOnlyMismatches(false)
                  }}
                  className="rounded-lg border border-[#E4E4E7] px-2.5 py-1.5 text-xs text-[#52525B] hover:bg-[#F8FAFC]"
                >
                  Hiện tất cả
                </button>
              )}

              <a
                href={batchResult.download_url}
                download
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#09090B] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-zinc-800"
              >
                <Download className="h-3.5 w-3.5" /> Tải CSV kết quả (đã che PII)
              </a>
            </div>
          </div>

          {feedbackBanner && (
            <div className="mx-4 mt-3 flex items-center justify-between rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
              <span>{feedbackBanner}</span>
              <button type="button" onClick={() => setFeedbackBanner(null)}>
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E4E4E7] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
                <tr>
                  <th className="px-4 py-2.5">#</th>
                  <th className="px-4 py-2.5">Ngữ cảnh & Phản hồi LLM</th>
                  <th className="px-4 py-2.5">Thực tế</th>
                  <th className="px-4 py-2.5">Dự đoán</th>
                  <th className="px-4 py-2.5">Phán quyết</th>
                  <th className="px-4 py-2.5 text-right">Phản hồi</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {filteredRows.slice(0, 200).map((row) => {
                  const predMeta = labelMeta(row.predicted_label)
                  const gtMeta = row.ground_truth_label ? labelMeta(row.ground_truth_label) : null
                  const vMeta = verdictMeta(row.verdict)
                  const isMismatch =
                    row.ground_truth_label !== null &&
                    row.ground_truth_label !== row.predicted_label

                  return (
                    <tr
                      key={row.request_id}
                      className={`align-top transition hover:bg-[#F8FAFC] ${
                        isMismatch ? 'bg-rose-50/30' : ''
                      }`}
                    >
                      <td className="px-4 py-3 font-mono font-semibold text-[#52525B]">
                        {row.row_index}
                      </td>
                      <td className="max-w-xl px-4 py-3">
                        <div className="line-clamp-2 text-[11px] text-[#52525B]">
                          <strong className="text-[#09090B]">Context:</strong> {row.context}
                        </div>
                        <div className="mt-1 line-clamp-2 text-xs font-medium text-[#09090B]">
                          <strong>Response:</strong> {row.response}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        {gtMeta ? (
                          <span
                            className={`inline-block rounded border px-2 py-0.5 font-mono text-[10.5px] font-bold ${gtMeta.chipClass}`}
                          >
                            {row.ground_truth_label}
                          </span>
                        ) : (
                          <span className="text-zinc-400">—</span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-block rounded border px-2 py-0.5 font-mono text-[10.5px] font-bold ${predMeta.chipClass}`}
                        >
                          {row.predicted_label}
                        </span>
                        <div className="mt-1 font-mono text-[10px] text-[#52525B]">
                          {(row.confidence * 100).toFixed(0)}%
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-block rounded border px-2 py-0.5 font-mono text-[10.5px] font-bold ${vMeta.badgeClass}`}
                        >
                          {row.verdict}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right">
                        {flaggedMap[row.request_id] ? (
                          <span className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Đã gửi
                          </span>
                        ) : (
                          <button
                            type="button"
                            disabled={flaggingRowId === row.request_id}
                            onClick={() => void handleOneClickFlag(row)}
                            className="inline-flex items-center gap-1 rounded-md border border-[#E4E4E7] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#09090B] transition hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700 disabled:opacity-50"
                          >
                            <Flag className="h-3 w-3" /> Báo sai
                          </button>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {filteredRows.length > 200 && (
            <div className="border-t border-zinc-100 bg-[#F8FAFC] px-4 py-2 text-center text-[11px] text-[#52525B]">
              Đang hiển thị 200/{filteredRows.length} dòng đầu tiên. Tải tệp CSV kết quả để xem toàn bộ.
            </div>
          )}
        </section>
      )}
    </div>
  )
}
