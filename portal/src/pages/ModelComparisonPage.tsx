import { useEffect, useState } from 'react'
import { BarChart3, CheckCircle2, Clock, Cpu, HardDrive, RefreshCw, Zap } from 'lucide-react'
import { getModelsCatalog, type ModelCatalogItem, type ModelCatalogResponse } from '../lib/api'

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined) return '—'
  return `${(v * 100).toFixed(2)}%`
}

export function ModelComparisonPage() {
  const [catalog, setCatalog] = useState<ModelCatalogResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  const loadCatalog = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await getModelsCatalog()
      setCatalog(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể tải bảng so sánh mô hình.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void loadCatalog()
  }, [])

  const models: ModelCatalogItem[] = catalog?.models ?? []

  return (
    <div className="space-y-5">
      {/* Header card */}
      <section className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-sky-500" />
              <h2 className="text-sm font-bold text-[#09090B]">
                Đối chiếu mô hình B0 / B1 / B2 (Nguồn: experiments/model_comparison.json & ModelRegistry)
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-[#52525B]">
              Hiển thị kết quả đo thực tế trên giao thức P0 (Random 85/15) và P1 (Passage-Disjoint 70/15/15, overlap = 0). Các mô hình chưa huấn luyện GPU ghi rõ trạng thái chờ.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void loadCatalog()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-600 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Làm mới từ Registry
          </button>
        </div>

        {error && (
          <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
            {error}
          </div>
        )}
      </section>

      {/* Visual Macro-F1 & Latency Comparison Bars */}
      <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs xl:col-span-7">
          <h3 className="text-sm font-bold text-[#09090B]">
            Biểu đồ Macro-F1 thực đo (P0 Val vs P1 Test)
          </h3>
          <p className="mt-0.5 text-xs text-[#52525B]">
            Thanh màu xanh da trời thể hiện P1 Test (không rò rỉ đoạn văn), thanh đen thể hiện P0 Val.
          </p>

          <div className="mt-4 space-y-4">
            {models.map((m) => {
              const p0F1 = m.p0_val?.macro_f1 ?? null
              const p1F1 = m.p1_test?.macro_f1 ?? null
              const ready = m.status === 'ready'
              return (
                <div
                  key={m.model_id}
                  className="rounded-lg border border-[#E4E4E7] bg-[#F8FAFC] p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-[#09090B] px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                        {m.stage}
                      </span>
                      <span className="text-xs font-bold text-[#09090B]">{m.display_name}</span>
                    </div>
                    {ready ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800">
                        <CheckCircle2 className="h-3 w-3" /> Đang nạp ({m.model_id})
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-zinc-200 px-2 py-0.5 text-[10px] font-semibold text-[#52525B]">
                        <Clock className="h-3 w-3" /> Chờ huấn luyện Colab GPU
                      </span>
                    )}
                  </div>

                  {ready ? (
                    <div className="mt-2.5 space-y-2">
                      <div>
                        <div className="mb-1 flex justify-between text-[11px]">
                          <span className="text-[#52525B]">P1 Test Macro-F1 (Overlap = 0)</span>
                          <span className="font-mono font-bold text-sky-600">{fmtPct(p1F1)}</span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-sky-100">
                          <div
                            className="h-full rounded-full bg-sky-500"
                            style={{ width: `${Math.round((p1F1 ?? 0) * 100)}%` }}
                          />
                        </div>
                      </div>
                      {p0F1 !== null && (
                        <div>
                          <div className="mb-1 flex justify-between text-[11px]">
                            <span className="text-[#52525B]">P0 Val Macro-F1 (Random 85/15)</span>
                            <span className="font-mono font-bold text-[#09090B]">{fmtPct(p0F1)}</span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200">
                            <div
                              className="h-full rounded-full bg-[#09090B]"
                              style={{ width: `${Math.round(p0F1 * 100)}%` }}
                            />
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    <p className="mt-2 text-[11px] text-[#52525B]">
                      {m.notes ?? 'Chưa có checkpoint trong outputs/models/.'}
                    </p>
                  )}
                </div>
              )
            })}
          </div>
        </div>

        {/* Efficiency summary cards */}
        <div className="space-y-4 rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs xl:col-span-5">
          <h3 className="text-sm font-bold text-[#09090B]">
            Hiệu năng triển khai (Latency & Kích thước)
          </h3>
          <p className="text-xs text-[#52525B]">
            Độ trễ suy luận thực đo trên CPU và dung lượng checkpoint lưu trữ trong <code className="font-mono text-sky-600">outputs/models/</code>.
          </p>

          <div className="space-y-3">
            {models.map((m) => (
              <div
                key={m.model_id}
                className="flex items-center justify-between gap-3 rounded-lg border border-[#E4E4E7] bg-[#F8FAFC] p-3"
              >
                <div className="min-w-0">
                  <div className="truncate text-xs font-bold text-[#09090B]">{m.model_id}</div>
                  <div className="mt-0.5 flex items-center gap-2 text-[11px] text-[#52525B]">
                    <span className="inline-flex items-center gap-1">
                      <Cpu className="h-3 w-3 text-sky-500" />
                      {m.device ?? 'cpu'}
                    </span>
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-3 font-mono text-xs">
                  <span className="inline-flex items-center gap-1 rounded-md border border-sky-200 bg-sky-50 px-2 py-1 font-bold text-sky-700">
                    <Zap className="h-3 w-3" />
                    {m.latency_ms !== null ? `${m.latency_ms} ms` : 'pending'}
                  </span>
                  <span className="inline-flex items-center gap-1 rounded-md border border-[#E4E4E7] bg-white px-2 py-1 font-bold text-[#09090B]">
                    <HardDrive className="h-3 w-3 text-[#52525B]" />
                    {m.model_size_mb !== null ? `${m.model_size_mb} MB` : 'pending'}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Detailed Comparison Table */}
      <section className="rounded-xl border border-[#E4E4E7] bg-white shadow-xs">
        <div className="border-b border-zinc-100 px-4 py-3">
          <h3 className="text-sm font-bold text-[#09090B]">
            Bảng đối chiếu chi tiết các chỉ số đánh giá
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#E4E4E7] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
              <tr>
                <th className="px-4 py-2.5">Mô hình</th>
                <th className="px-4 py-2.5">Trạng thái</th>
                <th className="px-4 py-2.5">P0 Val Macro-F1</th>
                <th className="px-4 py-2.5">P1 Dev Macro-F1</th>
                <th className="px-4 py-2.5">P1 Test Macro-F1</th>
                <th className="px-4 py-2.5">P1 Test Acc</th>
                <th className="px-4 py-2.5">F1 (NO / INT / EXT)</th>
                <th className="px-4 py-2.5 text-right">Latency / Size</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100">
              {models.map((m) => (
                <tr key={m.model_id} className="hover:bg-[#F8FAFC]">
                  <td className="px-4 py-3">
                    <div className="font-bold text-[#09090B]">{m.model_id}</div>
                    <div className="text-[11px] text-[#52525B]">{m.display_name}</div>
                  </td>
                  <td className="px-4 py-3">
                    {m.status === 'ready' ? (
                      <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800">
                        ready
                      </span>
                    ) : (
                      <span className="rounded-full bg-zinc-200 px-2 py-0.5 text-[10px] font-semibold text-[#52525B]">
                        pending_training
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3 font-mono font-semibold text-[#09090B]">
                    {fmtPct(m.p0_val?.macro_f1)}
                  </td>
                  <td className="px-4 py-3 font-mono font-semibold text-[#09090B]">
                    {fmtPct(m.p1_dev?.macro_f1)}
                  </td>
                  <td className="px-4 py-3 font-mono font-bold text-sky-600">
                    {fmtPct(m.p1_test?.macro_f1)}
                  </td>
                  <td className="px-4 py-3 font-mono text-[#09090B]">
                    {fmtPct(m.p1_test?.accuracy)}
                  </td>
                  <td className="px-4 py-3 font-mono text-[11px] text-[#52525B]">
                    {m.p1_test?.per_class_f1
                      ? `${fmtPct(m.p1_test.per_class_f1.no)} / ${fmtPct(m.p1_test.per_class_f1.intrinsic)} / ${fmtPct(m.p1_test.per_class_f1.extrinsic)}`
                      : '—'}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-[11px] text-[#09090B]">
                    {m.latency_ms !== null ? `${m.latency_ms} ms` : '—'} ·{' '}
                    {m.model_size_mb !== null ? `${m.model_size_mb} MB` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Ablation Study & Temperature Scaling (B2 Evidence-Aware) */}
      {catalog?.ablation_report?.stages && catalog.ablation_report.stages.length > 0 && (
        <section className="rounded-xl border border-[#E4E4E7] bg-white shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 px-4 py-3">
            <div>
              <h3 className="text-sm font-bold text-[#09090B]">
                Nghiên cứu lược bỏ (Ablation Study — B2 Evidence-Aware trên P1)
              </h3>
              <p className="text-xs text-[#52525B]">
                Đóng góp cộng dồn từng nhóm đặc trưng từ B1 XLM-R đến Full B2 và hiệu chỉnh xác suất Temperature Scaling.
              </p>
            </div>
            {catalog.temperature_scaling && (
              <span className="rounded-full border border-sky-200 bg-sky-50 px-3 py-1 font-mono text-[11px] font-semibold text-sky-700">
                T = {catalog.temperature_scaling.temperature.toFixed(4)} · ECE Test:{' '}
                {catalog.temperature_scaling.test_ece_before.toFixed(4)} →{' '}
                {catalog.temperature_scaling.test_ece_after.toFixed(4)}
              </span>
            )}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E4E4E7] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
                <tr>
                  <th className="px-4 py-2.5">Giai đoạn Ablation</th>
                  <th className="px-4 py-2.5">Số đặc trưng</th>
                  <th className="px-4 py-2.5">P1 Dev Macro-F1</th>
                  <th className="px-4 py-2.5">P1 Test Macro-F1</th>
                  <th className="px-4 py-2.5">P1 Test Accuracy</th>
                  <th className="px-4 py-2.5 text-right">ECE (P1 Test)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {catalog.ablation_report.stages.map((st) => (
                  <tr key={st.stage} className="hover:bg-[#F8FAFC]">
                    <td className="px-4 py-2.5 font-mono font-bold text-[#09090B]">{st.stage}</td>
                    <td className="px-4 py-2.5 font-mono text-[#52525B]">{st.num_features}</td>
                    <td className="px-4 py-2.5 font-mono text-[#09090B]">
                      {fmtPct(st.p1_dev.macro_f1)}
                    </td>
                    <td className="px-4 py-2.5 font-mono font-bold text-sky-600">
                      {fmtPct(st.p1_test.macro_f1)}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[#09090B]">
                      {fmtPct(st.p1_test.accuracy)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-[#52525B]">
                      {st.p1_test.ece !== undefined ? st.p1_test.ece.toFixed(4) : '—'}
                    </td>
                  </tr>
                ))}
                {catalog.ablation_report.calibrated_p1_test && (
                  <tr className="bg-sky-50/70">
                    <td className="px-4 py-2.5 font-mono font-bold text-sky-700">
                      Full_B2 + Temperature Scaling
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[#52525B]">29</td>
                    <td className="px-4 py-2.5 font-mono text-[#52525B]">—</td>
                    <td className="px-4 py-2.5 font-mono font-bold text-sky-700">
                      {fmtPct(catalog.ablation_report.calibrated_p1_test.macro_f1)}
                    </td>
                    <td className="px-4 py-2.5 font-mono font-bold text-[#09090B]">
                      {fmtPct(catalog.ablation_report.calibrated_p1_test.accuracy)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-bold text-emerald-700">
                      {catalog.ablation_report.calibrated_p1_test.ece !== undefined
                        ? catalog.ablation_report.calibrated_p1_test.ece.toFixed(4)
                        : '—'}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
