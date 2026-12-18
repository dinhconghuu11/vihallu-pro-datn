import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Filter,
  Flag,
  Play,
  RefreshCw,
  Upload,
  X,
} from 'lucide-react'
import type {
  BatchJobResponse,
  BatchProgressEvent,
  BatchRowAuditItem,
  HallucinationLabel,
  PolicyConfig,
  PolicyPreset,
} from '../types/contracts'
import { HALLUCINATION_LABELS } from '../types/contracts'
import {
  createBatchJob,
  getBatchDetail,
  getBatchRows,
  listBatches,
  submitFeedback,
  subscribeBatchEvents,
} from '../lib/api'
import {
  exportBatchResultsToCsv,
  validateAuditCsv,
  type CsvValidationResult,
} from '../lib/csv'
import { createPolicyFromPreset, labelMeta, verdictMeta } from '../lib/policy'
import { SAMPLE_BATCH_CSV } from '../mocks/data'

interface MatrixFilter {
  actual: HallucinationLabel
  predicted: HallucinationLabel
}

export function BatchAuditingPage() {
  const [batches, setBatches] = useState<BatchJobResponse[]>([])
  const [selectedBatchId, setSelectedBatchId] = useState<string | null>(null)
  const [activeBatch, setActiveBatch] = useState<BatchJobResponse | null>(null)
  const [rows, setRows] = useState<BatchRowAuditItem[]>([])

  // Upload & client-side CSV schema check state
  const [csvFilename, setCsvFilename] = useState<string>('')
  const [csvRawText, setCsvRawText] = useState<string>('')
  const [validation, setValidation] = useState<CsvValidationResult | null>(null)
  const [batchPolicy, setBatchPolicy] = useState<PolicyConfig>(
    createPolicyFromPreset('STRICT'),
  )
  const [isLaunching, setIsLaunching] = useState<boolean>(false)
  const [launchError, setLaunchError] = useState<string | null>(null)

  // Real-time SSE state
  const [sseProgress, setSseProgress] = useState<BatchProgressEvent | null>(null)
  const [sseLogs, setSseLogs] = useState<BatchProgressEvent[]>([])
  const unsubscribeRef = useRef<(() => void) | null>(null)

  // Interactive 3x3 Confusion Matrix filter & row flags
  const [matrixFilter, setMatrixFilter] = useState<MatrixFilter | null>(null)
  const [onlyMismatches, setOnlyMismatches] = useState<boolean>(false)
  const [flaggingRowId, setFlaggingRowId] = useState<string | null>(null)
  const [feedbackBanner, setFeedbackBanner] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const loadBatchDetails = async (batchId: string) => {
    const [job, jobRows] = await Promise.all([
      getBatchDetail(batchId),
      getBatchRows(batchId),
    ])
    setActiveBatch(job)
    setRows(jobRows)
    setBatches((prev) => {
      const exists = prev.some((b) => b.batch_id === job.batch_id)
      return exists
        ? prev.map((b) => (b.batch_id === job.batch_id ? job : b))
        : [job, ...prev]
    })
  }

  useEffect(() => {
    void (async () => {
      try {
        const list = await listBatches()
        setBatches(list)
        if (list.length > 0) {
          setSelectedBatchId(list[0].batch_id)
          await loadBatchDetails(list[0].batch_id)
        }
      } catch (err) {
        setLaunchError(err instanceof Error ? err.message : 'Không thể tải danh sách batch.')
      }
    })()

    return () => {
      unsubscribeRef.current?.()
    }
  }, [])

  const handleCsvInput = (filename: string, text: string) => {
    setCsvFilename(filename)
    setCsvRawText(text)
    setValidation(validateAuditCsv(text))
    setLaunchError(null)
  }

  const handleFileSelected = async (file: File | null) => {
    if (!file) return
    const text = await file.text()
    handleCsvInput(file.name, text)
  }

  const handleLoadSampleCsv = () => {
    handleCsvInput('mau_kiem_toan_doanh_nghiep_18dong.csv', SAMPLE_BATCH_CSV)
  }

  const handleDownloadSampleCsv = () => {
    const blob = new Blob(['\uFEFF' + SAMPLE_BATCH_CSV], {
      type: 'text/csv;charset=utf-8',
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'vihallu_sample_audit_template.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const handleStartBatch = async () => {
    if (!validation?.valid || !csvRawText) return
    setIsLaunching(true)
    setLaunchError(null)
    setMatrixFilter(null)
    setOnlyMismatches(false)
    setSseLogs([])
    unsubscribeRef.current?.()

    try {
      const created = await createBatchJob({
        filename: csvFilename || 'audit_upload.csv',
        csvContent: csvRawText,
        policy: batchPolicy,
      })
      setSelectedBatchId(created.batch_id)
      setActiveBatch(created)
      setBatches((prev) => [created, ...prev])
      setRows([])
      setSseProgress({
        batch_id: created.batch_id,
        status: created.status,
        processed_rows: 0,
        total_rows: created.metrics.total_rows,
        progress_percent: 0,
        event_type: 'progress',
        timestamp: created.created_at,
      })

      // Đăng ký luồng SSE /v1/batches/{id}/events
      unsubscribeRef.current = subscribeBatchEvents(created.batch_id, {
        onEvent: (evt) => {
          setSseProgress(evt)
          setSseLogs((prev) => [...prev.slice(-7), evt])
          if (evt.event_type === 'completed' || evt.event_type === 'failed') {
            void loadBatchDetails(created.batch_id)
          }
        },
        onError: (err) => {
          setLaunchError(`Lỗi kết nối SSE: ${err.message}`)
        },
      })
    } catch (err) {
      setLaunchError(err instanceof Error ? err.message : 'Không thể tạo lô kiểm toán.')
    } finally {
      setIsLaunching(false)
    }
  }

  const handleSelectExistingBatch = async (batchId: string) => {
    unsubscribeRef.current?.()
    setSelectedBatchId(batchId)
    setMatrixFilter(null)
    setOnlyMismatches(false)
    setSseProgress(null)
    setSseLogs([])
    await loadBatchDetails(batchId)
  }

  const handleExportResults = () => {
    if (rows.length === 0 || !activeBatch) return
    const csv = exportBatchResultsToCsv(rows)
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `ket_qua_${activeBatch.filename.replace(/\.csv$/i, '')}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  const handleOneClickFlag = async (row: BatchRowAuditItem) => {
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
        notes: `Báo sai 1 chạm từ Batch #${activeBatch?.batch_id.slice(0, 8)} (dòng #${row.row_index})`,
      })

      setRows((prev) =>
        prev.map((item) =>
          item.request_id === row.request_id
            ? { ...item, flagged_feedback_id: fb.feedback_id }
            : item,
        ),
      )
      setFeedbackBanner(
        `Đã ghi nhận báo sai dòng #${row.row_index} (${row.predicted_label} → ${corrected}) vào feedback_pool [ID: ${fb.feedback_id.slice(0, 8)}].`,
      )
    } catch (err) {
      setLaunchError(err instanceof Error ? err.message : 'Lỗi gửi báo sai.')
    } finally {
      setFlaggingRowId(null)
    }
  }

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

  const metrics = activeBatch?.metrics
  const confusionMatrix = metrics?.confusion_matrix ?? null
  const isStreaming =
    activeBatch?.status === 'QUEUED' ||
    activeBatch?.status === 'RUNNING' ||
    (sseProgress !== null && sseProgress.status === 'RUNNING')

  const progressPct =
    sseProgress && sseProgress.batch_id === activeBatch?.batch_id
      ? sseProgress.progress_percent
      : activeBatch?.status === 'COMPLETED'
        ? 100
        : 0

  return (
    <div className="space-y-5">
      {/* Khối 1: Tải lên CSV + Kiểm tra Schema tại trình duyệt + Tiến độ SSE */}
      <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                Nạp tệp kiểm toán CSV & Kiểm định Schema tại trình duyệt
              </h2>
              <p className="text-xs text-slate-500">
                Bắt buộc có cột <code className="font-mono text-indigo-700">context</code>,{' '}
                <code className="font-mono text-indigo-700">prompt</code>,{' '}
                <code className="font-mono text-indigo-700">response</code>; tùy chọn cột{' '}
                <code className="font-mono text-indigo-700">label</code> để tính Macro-F1 & Ma trận 3×3.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleDownloadSampleCsv}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                <Download className="h-3.5 w-3.5" /> Tải file mẫu
              </button>
              <button
                type="button"
                onClick={handleLoadSampleCsv}
                className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
              >
                <FileSpreadsheet className="h-3.5 w-3.5" /> Nạp CSV mẫu (18 dòng)
              </button>
            </div>
          </div>

          {/* Dropzone */}
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              const file = e.dataTransfer.files?.[0] ?? null
              void handleFileSelected(file)
            }}
            onClick={() => fileInputRef.current?.click()}
            className="mt-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/70 px-4 py-5 text-center transition hover:border-indigo-400 hover:bg-indigo-50/40"
          >
            <Upload className="h-6 w-6 text-indigo-500" />
            <p className="mt-1.5 text-xs font-semibold text-slate-800">
              {csvFilename
                ? `Đã chọn: ${csvFilename}`
                : 'Kéo thả tệp .csv vào đây hoặc bấm để chọn tệp từ máy'}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Kiểm tra schema tức thì trước khi đẩy lên ARQ Worker (chunk 256 dòng + SSE heartbeat 15s)
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => void handleFileSelected(e.target.files?.[0] ?? null)}
            />
          </div>

          {/* Kết quả kiểm tra schema */}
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
                      Schema hợp lệ — {validation.rows.length} dòng sẵn sàng kiểm toán
                    </>
                  ) : (
                    <>
                      <AlertCircle className="h-4 w-4 text-rose-600" />
                      Schema không đạt yêu cầu — chặn gửi lên máy chủ
                    </>
                  )}
                </div>
                {validation.hasGroundTruthLabel && (
                  <span className="rounded bg-white/80 px-2 py-0.5 text-[10px] font-bold text-emerald-700">
                    Có cột ground-truth label
                  </span>
                )}
              </div>

              <div className="mt-2 flex flex-wrap gap-1.5">
                {validation.headers.map((h) => (
                  <span
                    key={h}
                    className="rounded border border-black/10 bg-white/80 px-2 py-0.5 font-mono text-[10px]"
                  >
                    {h}
                  </span>
                ))}
              </div>

              {validation.errors.length > 0 && (
                <ul className="mt-2 list-disc space-y-0.5 pl-4 text-[11px]">
                  {validation.errors.map((err, i) => (
                    <li key={i}>{err}</li>
                  ))}
                </ul>
              )}
              {validation.warnings.length > 0 && (
                <ul className="mt-1.5 space-y-0.5 text-[11px] text-amber-800">
                  {validation.warnings.map((w, i) => (
                    <li key={i}>• {w}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {/* Policy & nút khởi chạy */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3">
            <div className="flex items-center gap-2">
              <span className="text-xs font-medium text-slate-600">Chính sách kiểm toán:</span>
              <div className="flex rounded-lg bg-slate-100 p-0.5">
                {(['STRICT', 'BALANCED'] as Exclude<PolicyPreset, 'CUSTOM'>[]).map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => setBatchPolicy(createPolicyFromPreset(p))}
                    className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition ${
                      batchPolicy.preset === p
                        ? 'bg-indigo-600 text-white'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {p}
                  </button>
                ))}
              </div>
              <span className="font-mono text-[11px] text-slate-500">
                (τ_int={batchPolicy.tau_intrinsic.toFixed(2)}, τ_ext=
                {batchPolicy.tau_extrinsic.toFixed(2)})
              </span>
            </div>

            <button
              type="button"
              disabled={!validation?.valid || isLaunching || isStreaming}
              onClick={() => void handleStartBatch()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isLaunching || isStreaming ? (
                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Khởi chạy kiểm toán lô (SSE)
            </button>
          </div>

          {launchError && (
            <div className="mt-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {launchError}
            </div>
          )}
        </div>

        {/* Cột phải: Theo dõi SSE thời gian thực & Lịch sử các lô */}
        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-5">
          <div>
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <Activity className="h-4 w-4 text-indigo-600" />
                <h3 className="text-sm font-bold text-slate-900">
                  Tiến độ SSE thời gian thực
                </h3>
              </div>
              {activeBatch && (
                <span
                  className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-bold ${
                    activeBatch.status === 'COMPLETED'
                      ? 'bg-emerald-100 text-emerald-800'
                      : activeBatch.status === 'FAILED'
                        ? 'bg-rose-100 text-rose-800'
                        : 'bg-indigo-100 text-indigo-800'
                  }`}
                >
                  {activeBatch.status}
                </span>
              )}
            </div>

            {activeBatch ? (
              <div className="mt-3">
                <div className="flex items-center justify-between text-xs text-slate-600">
                  <span className="truncate font-medium text-slate-900">
                    {activeBatch.filename}
                  </span>
                  <span className="font-mono font-bold text-indigo-700">
                    {sseProgress && sseProgress.batch_id === activeBatch.batch_id
                      ? `${sseProgress.processed_rows}/${sseProgress.total_rows} (${progressPct.toFixed(0)}%)`
                      : `${activeBatch.metrics.processed_rows}/${activeBatch.metrics.total_rows} (${progressPct.toFixed(0)}%)`}
                  </span>
                </div>
                <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      activeBatch.status === 'COMPLETED'
                        ? 'bg-emerald-500'
                        : 'bg-indigo-600'
                    }`}
                    style={{ width: `${Math.min(100, progressPct)}%` }}
                  />
                </div>

                {/* SSE Event Log */}
                {sseLogs.length > 0 && (
                  <div className="mt-3 rounded-lg bg-slate-900 p-2.5 font-mono text-[10.5px] text-slate-200">
                    {sseLogs.map((evt, idx) => (
                      <div key={idx} className="flex items-center justify-between gap-2 py-0.5">
                        <span>
                          <span
                            className={
                              evt.event_type === 'completed'
                                ? 'text-emerald-400'
                                : evt.event_type === 'heartbeat'
                                  ? 'text-sky-400'
                                  : 'text-indigo-300'
                            }
                          >
                            [{evt.event_type}]
                          </span>{' '}
                          {evt.processed_rows}/{evt.total_rows} dòng ({evt.progress_percent}%)
                        </span>
                        <span className="text-slate-500">
                          {new Date(evt.timestamp).toLocaleTimeString('vi-VN')}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <p className="mt-3 text-xs text-slate-500">Chưa có lô kiểm toán nào được chọn.</p>
            )}
          </div>

          {/* Danh sách lô đã chạy */}
          <div className="mt-4 border-t border-slate-100 pt-3">
            <div className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
              Lịch sử các lô kiểm toán ({batches.length})
            </div>
            <div className="custom-scrollbar max-h-32 space-y-1.5 overflow-y-auto">
              {batches.map((b) => {
                const selected = b.batch_id === selectedBatchId
                return (
                  <button
                    key={b.batch_id}
                    type="button"
                    onClick={() => void handleSelectExistingBatch(b.batch_id)}
                    className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
                      selected
                        ? 'border-indigo-400 bg-indigo-50/70 text-indigo-950'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <span className="truncate font-medium">{b.filename}</span>
                    <span className="ml-2 shrink-0 font-mono text-[10px] text-slate-500">
                      {b.metrics.total_rows} dòng · {b.status}
                    </span>
                  </button>
                )
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Khối 2: Thẻ chỉ số Macro-F1 / Accuracy + Ma trận nhầm lẫn 3x3 tương tác */}
      {activeBatch && metrics && (
        <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          {/* KPI cards */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:col-span-5 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Macro-F1
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-indigo-700">
                {metrics.macro_f1 !== null ? `${(metrics.macro_f1 * 100).toFixed(1)}%` : 'N/A'}
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                Trung bình 3 lớp (NO / INT / EXT)
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Accuracy
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-slate-900">
                {metrics.accuracy !== null ? `${(metrics.accuracy * 100).toFixed(1)}%` : 'N/A'}
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                Độ chính xác tổng trên {metrics.processed_rows} mẫu
              </div>
            </div>

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-3.5">
              <div className="text-[11px] font-semibold text-emerald-800">PASS (Hợp lệ)</div>
              <div className="mt-1 font-mono text-xl font-bold text-emerald-700">
                {metrics.pass_count}
              </div>
            </div>

            <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-3.5">
              <div className="text-[11px] font-semibold text-amber-800">WARN_EXTRINSIC</div>
              <div className="mt-1 font-mono text-xl font-bold text-amber-700">
                {metrics.warn_extrinsic_count}
              </div>
            </div>

            <div className="col-span-2 rounded-xl border border-rose-200 bg-rose-50/60 p-3.5 sm:col-span-1 xl:col-span-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-rose-800">
                  BLOCK_INTRINSIC (Mâu thuẫn nghiêm trọng)
                </span>
                <span className="font-mono text-xl font-bold text-rose-700">
                  {metrics.block_intrinsic_count}
                </span>
              </div>
            </div>
          </div>

          {/* Interactive 3x3 Confusion Matrix */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Ma trận nhầm lẫn 3×3 tương tác (Confusion Matrix)
                </h3>
                <p className="text-xs text-slate-500">
                  Bấm trực tiếp vào từng ô <span className="font-medium">(Nhãn thực tế × Dự đoán)</span>{' '}
                  để lọc danh sách mẫu bên dưới.
                </p>
              </div>
              {matrixFilter && (
                <button
                  type="button"
                  onClick={() => setMatrixFilter(null)}
                  className="inline-flex items-center gap-1 rounded-lg bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                >
                  <X className="h-3.5 w-3.5" />
                  Đang lọc: Thực tế {matrixFilter.actual} → Dự đoán {matrixFilter.predicted}
                </button>
              )}
            </div>

            {confusionMatrix ? (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-separate border-spacing-1.5 text-center text-xs">
                  <thead>
                    <tr>
                      <th className="w-32 px-2 py-1 text-left text-[11px] font-semibold text-slate-500">
                        Thực tế \ Dự đoán
                      </th>
                      {HALLUCINATION_LABELS.map((pred) => (
                        <th
                          key={pred}
                          className="rounded bg-slate-100 px-2 py-1.5 font-mono text-[11px] font-bold text-slate-700"
                        >
                          {pred}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {HALLUCINATION_LABELS.map((actual, rIdx) => (
                      <tr key={actual}>
                        <td className="rounded bg-slate-100 px-2.5 py-2 text-left font-mono text-[11px] font-bold text-slate-700">
                          {actual}
                        </td>
                        {HALLUCINATION_LABELS.map((pred, cIdx) => {
                          const count = confusionMatrix[rIdx]?.[cIdx] ?? 0
                          const isDiag = rIdx === cIdx
                          const isSelected =
                            matrixFilter?.actual === actual &&
                            matrixFilter?.predicted === pred

                          const cellStyle = isSelected
                            ? 'bg-indigo-600 text-white ring-2 ring-indigo-300'
                            : count === 0
                              ? 'bg-slate-50 text-slate-300'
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
              <div className="mt-4 rounded-lg border border-dashed border-slate-200 bg-slate-50 p-6 text-center text-xs text-slate-500">
                Lô dữ liệu này không có cột <code className="font-mono">label</code> hoặc đang xử lý SSE — chưa có Ma trận nhầm lẫn 3×3.
              </div>
            )}
          </div>
        </section>
      )}

      {/* Khối 3: Bảng chi tiết từng mẫu + Nút Báo sai 1 chạm & Xuất CSV */}
      <section className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-4 py-3">
          <div className="flex items-center gap-2">
            <Filter className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-bold text-slate-900">
              Danh sách mẫu kiểm toán ({filteredRows.length}/{rows.length})
            </h3>
            {matrixFilter && (
              <span className="rounded-full bg-indigo-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-indigo-800">
                {matrixFilter.actual} → {matrixFilter.predicted}
              </span>
            )}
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
                  : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              {onlyMismatches ? 'Đang lọc: Chỉ mẫu dự đoán lệch' : 'Lọc mẫu dự đoán lệch'}
            </button>

            {(matrixFilter || onlyMismatches) && (
              <button
                type="button"
                onClick={() => {
                  setMatrixFilter(null)
                  setOnlyMismatches(false)
                }}
                className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:bg-slate-50"
              >
                Hiện tất cả
              </button>
            )}

            <button
              type="button"
              disabled={rows.length === 0}
              onClick={handleExportResults}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" /> Xuất CSV kết quả
            </button>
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
            <thead className="border-b border-slate-100 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              <tr>
                <th className="px-4 py-2.5">#</th>
                <th className="px-4 py-2.5">Ngữ cảnh & Phản hồi LLM</th>
                <th className="px-4 py-2.5">Thực tế</th>
                <th className="px-4 py-2.5">Dự đoán</th>
                <th className="px-4 py-2.5">Phán quyết</th>
                <th className="px-4 py-2.5 text-right">Hành động</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredRows.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                    {isStreaming
                      ? 'Đang tiếp nhận kết quả kiểm toán qua luồng SSE...'
                      : 'Không có mẫu nào khớp bộ lọc hiện tại.'}
                  </td>
                </tr>
              ) : (
                filteredRows.map((row) => {
                  const predMeta = labelMeta(row.predicted_label)
                  const gtMeta = row.ground_truth_label
                    ? labelMeta(row.ground_truth_label)
                    : null
                  const vMeta = verdictMeta(row.verdict)
                  const isMismatch =
                    row.ground_truth_label !== null &&
                    row.ground_truth_label !== row.predicted_label

                  return (
                    <tr
                      key={row.request_id}
                      className={`align-top transition hover:bg-slate-50/70 ${
                        isMismatch ? 'bg-rose-50/25' : ''
                      }`}
                    >
                      <td className="px-4 py-3 font-mono font-semibold text-slate-500">
                        {row.row_index}
                      </td>
                      <td className="max-w-xl px-4 py-3">
                        <div className="text-[11px] font-semibold text-slate-500">
                          Context: <span className="font-normal text-slate-600">{row.context}</span>
                        </div>
                        <div className="mt-1 text-xs font-medium text-slate-900">
                          Response: {row.response}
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
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-block rounded border px-2 py-0.5 font-mono text-[10.5px] font-bold ${predMeta.chipClass}`}
                        >
                          {row.predicted_label}
                        </span>
                        <div className="mt-1 font-mono text-[10px] text-slate-400">
                          {(row.confidence * 100).toFixed(0)}% · {row.latency_ms}ms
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
                        {row.flagged_feedback_id ? (
                          <span className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Đã báo sai
                          </span>
                        ) : (
                          <button
                            type="button"
                            disabled={flaggingRowId === row.request_id}
                            onClick={() => void handleOneClickFlag(row)}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 transition hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700 disabled:opacity-50"
                          >
                            <Flag className="h-3 w-3" />
                            {flaggingRowId === row.request_id ? 'Đang gửi...' : 'Báo sai'}
                          </button>
                        )}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
