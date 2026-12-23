import { useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  Check,
  Code2,
  Copy,
  Gauge,
  KeyRound,
  Plus,
  Save,
  Shield,
  Trash2,
} from 'lucide-react'
import type {
  ApiKeyItem,
  DomainPolicySetting,
  FailMode,
  PolicyPreset,
} from '../types/contracts'
import {
  createApiKey,
  getApiKeysAndUsage,
  getDomainPolicy,
  revokeApiKey,
  updateDomainPolicy,
  type WorkspaceUsageSummary,
} from '../lib/api'
import { clampThreshold, createPolicyFromPreset } from '../lib/policy'

type SnippetTab = 'curl' | 'python' | 'typescript'

export function DeveloperConsolePage() {
  const [keys, setKeys] = useState<ApiKeyItem[]>([])
  const [usage, setUsage] = useState<WorkspaceUsageSummary | null>(null)
  const [policySetting, setPolicySetting] = useState<DomainPolicySetting | null>(null)

  const [newKeyName, setNewKeyName] = useState<string>('')
  const [creatingKey, setCreatingKey] = useState<boolean>(false)
  const [revealedSecret, setRevealedSecret] = useState<{
    name: string
    plaintext_key: string
  } | null>(null)

  const [savingPolicy, setSavingPolicy] = useState<boolean>(false)
  const [savedNotice, setSavedNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const [snippetTab, setSnippetTab] = useState<SnippetTab>('python')
  const [copiedId, setCopiedId] = useState<string | null>(null)

  useEffect(() => {
    void (async () => {
      try {
        const [keysRes, polRes] = await Promise.all([
          getApiKeysAndUsage(),
          getDomainPolicy(),
        ])
        setKeys(keysRes.items)
        setUsage(keysRes.usage)
        setPolicySetting(polRes)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Không thể tải cấu hình Quản trị API.')
      }
    })()
  }, [])

  const handleCreateKey = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newKeyName.trim()) return
    setCreatingKey(true)
    setError(null)
    try {
      const created = await createApiKey({
        name: newKeyName.trim(),
        environment: 'production',
      })
      setKeys((prev) => [created.key, ...prev])
      setRevealedSecret({
        name: created.key.name,
        plaintext_key: created.plaintext_key,
      })
      setNewKeyName('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể tạo khóa API.')
    } finally {
      setCreatingKey(false)
    }
  }

  const handleRevokeKey = async (keyId: string) => {
    try {
      await revokeApiKey(keyId)
      setKeys((prev) =>
        prev.map((k) => (k.key_id === keyId ? { ...k, status: 'REVOKED' as const } : k)),
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể thu hồi khóa API.')
    }
  }

  const handleSavePolicy = async () => {
    if (!policySetting) return
    setSavingPolicy(true)
    setSavedNotice(null)
    setError(null)
    try {
      const updated = await updateDomainPolicy(policySetting)
      setPolicySetting(updated)
      setSavedNotice('Đã lưu chính sách ngưỡng mặc định vào cơ sở dữ liệu.')
      setTimeout(() => setSavedNotice(null), 3000)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể lưu chính sách.')
    } finally {
      setSavingPolicy(false)
    }
  }

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      setCopiedId(id)
      setTimeout(() => setCopiedId(null), 1600)
    } catch {
      // ignore clipboard errors
    }
  }

  const activePreset = policySetting?.policy.preset ?? 'BALANCED'
  const activeTauInt = policySetting?.policy.tau_intrinsic ?? 0.45
  const activeTauExt = policySetting?.policy.tau_extrinsic ?? 0.55
  const activeFailMode = policySetting?.fail_mode ?? 'FAIL_CLOSED'

  const snippets = useMemo<Record<SnippetTab, string>>(() => {
    const apiBase =
      typeof window !== 'undefined' && window.location.origin
        ? window.location.origin
        : 'http://127.0.0.1:8010'
    const keyPlaceholder = revealedSecret?.plaintext_key ?? 'vh_live_YOUR_API_KEY'

    return {
      curl: `curl -X POST "${apiBase}/api/predict" \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: ${keyPlaceholder}" \\
  -d '{
    "context": "Đoạn văn bản gốc cần đối chiếu.",
    "prompt": "Câu hỏi người dùng?",
    "response": "Câu trả lời do LLM sinh ra.",
    "model_id": "b0_tfidf_svm",
    "policy": {
      "preset": "${activePreset}",
      "tau_intrinsic": ${activeTauInt.toFixed(2)},
      "tau_extrinsic": ${activeTauExt.toFixed(2)}
    }
  }'`,
      python: `from vihallu_sdk import ViHalluClient, FailMode, PolicyConfig, PolicyPreset

client = ViHalluClient(
    base_url="${apiBase}",
    api_key="${keyPlaceholder}",
    fail_mode=FailMode.${activeFailMode},
    timeout=5.0,
)

res = client.verify(
    context="Đoạn văn bản gốc cần đối chiếu.",
    prompt="Câu hỏi người dùng?",
    response="Câu trả lời do LLM sinh ra.",
    policy=PolicyConfig(
        preset=PolicyPreset.${activePreset},
        tau_intrinsic=${activeTauInt.toFixed(2)},
        tau_extrinsic=${activeTauExt.toFixed(2)},
    ),
)
print(res.verdict, res.overall_label, res.probabilities)`,
      typescript: `import { ViHalluClient } from "@vihallu/sdk";

const client = new ViHalluClient({
  baseUrl: "${apiBase}",
  apiKey: "${keyPlaceholder}",
  failMode: "${activeFailMode}",
  timeoutMs: 5000,
});

const res = await client.verify({
  context: "Đoạn văn bản gốc cần đối chiếu.",
  prompt: "Câu hỏi người dùng?",
  response: "Câu trả lời do LLM sinh ra.",
  policy: {
    preset: "${activePreset}",
    tau_intrinsic: ${activeTauInt.toFixed(2)},
    tau_extrinsic: ${activeTauExt.toFixed(2)},
  },
});
console.log(res.verdict, res.overall_label);`,
    }
  }, [activePreset, activeTauInt, activeTauExt, activeFailMode, revealedSecret])

  const totalCalls = usage ? usage.verify_calls + usage.batch_rows_processed : 0
  const quotaPct = usage
    ? Math.min(100, (totalCalls / Math.max(1, usage.monthly_quota_calls)) * 100)
    : 0

  return (
    <div className="space-y-5">
      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Khối 1: Số liệu sử dụng thực tế từ SQLite/PostgreSQL usage_meters */}
      {usage && (
        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
              <span>Lượt kiểm chứng ({usage.period_month})</span>
              <Gauge className="h-4 w-4 text-sky-500" />
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-[#09090B]">
              {totalCalls.toLocaleString('vi-VN')}
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-zinc-200">
              <div className="h-full rounded-full bg-sky-500" style={{ width: `${quotaPct}%` }} />
            </div>
            <div className="mt-1 text-[10.5px] text-[#52525B]">
              Hạn mức: {usage.monthly_quota_calls.toLocaleString('vi-VN')} · {usage.rate_limit_rps} req/s
            </div>
          </div>

          <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
              Đơn lẻ / Hàng loạt
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-sky-600">
              {usage.verify_calls} / {usage.batch_rows_processed}
            </div>
            <div className="mt-1 text-[11px] text-[#52525B]">
              Ghi nhận thực từ bảng <code className="font-mono">usage_meters</code>
            </div>
          </div>

          <div className="rounded-xl border border-rose-200 bg-rose-50/70 p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-rose-800">
              Chặn / Cảnh báo
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-rose-700">
              {usage.blocked_calls} / {usage.warned_calls}
            </div>
            <div className="mt-1 text-[11px] text-rose-800/80">
              BLOCK_INTRINSIC / WARN_EXTRINSIC
            </div>
          </div>

          <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-[#52525B]">
              Độ trễ trung bình
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-[#09090B]">
              {usage.avg_latency_ms} ms
            </div>
            <div className="mt-1 text-[11px] text-[#52525B]">
              {usage.tenant_name} ({usage.plan_tier})
            </div>
          </div>
        </section>
      )}

      {/* Khối 2: Quản lý khóa X-API-Key & Cấu hình Chính sách ngưỡng */}
      <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs xl:col-span-7">
          <div className="flex items-center gap-1.5">
            <KeyRound className="h-4 w-4 text-sky-500" />
            <h3 className="text-sm font-bold text-[#09090B]">
              Quản lý khóa xác thực <code className="font-mono text-sky-600">X-API-Key</code>
            </h3>
          </div>
          <p className="mt-0.5 text-xs text-[#52525B]">
            Khóa được băm SHA-256 trên máy chủ; giá trị gốc chỉ hiển thị duy nhất 1 lần ngay khi tạo.
          </p>

          <form onSubmit={(e) => void handleCreateKey(e)} className="mt-3 flex flex-wrap gap-2">
            <input
              type="text"
              value={newKeyName}
              onChange={(e) => setNewKeyName(e.target.value)}
              placeholder="Tên dịch vụ tích hợp (VD: Production RAG Service)..."
              className="min-w-[220px] flex-1 rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs text-[#09090B] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/25"
            />
            <button
              type="submit"
              disabled={!newKeyName.trim() || creatingKey}
              className="inline-flex items-center gap-1 rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-600 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" /> Tạo khóa mới
            </button>
          </form>

          {revealedSecret && (
            <div className="mt-3 rounded-xl border border-amber-300 bg-amber-50 p-3.5">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-bold text-amber-900">
                  <AlertTriangle className="h-4 w-4 text-amber-600" />
                  Sao chép ngay khóa bí mật cho “{revealedSecret.name}” — chỉ hiển thị 1 lần!
                </div>
                <button
                  type="button"
                  onClick={() => setRevealedSecret(null)}
                  className="text-[11px] font-semibold text-amber-800 hover:underline"
                >
                  Ẩn
                </button>
              </div>
              <div className="mt-2 flex items-center gap-2 rounded-lg border border-amber-200 bg-white px-3 py-2">
                <code className="flex-1 break-all font-mono text-xs font-semibold text-[#09090B]">
                  {revealedSecret.plaintext_key}
                </code>
                <button
                  type="button"
                  onClick={() => void handleCopy('new-secret', revealedSecret.plaintext_key)}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md bg-sky-500 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-sky-600"
                >
                  {copiedId === 'new-secret' ? (
                    <>
                      <Check className="h-3.5 w-3.5" /> Đã sao chép
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" /> Sao chép
                    </>
                  )}
                </button>
              </div>
            </div>
          )}

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E4E4E7] text-[10.5px] font-semibold uppercase tracking-wide text-[#52525B]">
                <tr>
                  <th className="py-2 pr-3">Tên khóa</th>
                  <th className="py-2 pr-3">Tiền tố</th>
                  <th className="py-2 pr-3">Trạng thái</th>
                  <th className="py-2 text-right">Thao tác</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {keys.map((item) => (
                  <tr key={item.key_id} className="hover:bg-[#F8FAFC]">
                    <td className="py-2.5 pr-3">
                      <div className="font-semibold text-[#09090B]">{item.name}</div>
                      <div className="text-[10.5px] text-[#52525B]">
                        {new Date(item.created_at).toLocaleDateString('vi-VN')}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[11px] text-[#09090B]">
                      {item.key_prefix}
                    </td>
                    <td className="py-2.5 pr-3">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          item.status === 'ACTIVE'
                            ? 'bg-emerald-100 text-emerald-800'
                            : 'bg-zinc-200 text-[#52525B]'
                        }`}
                      >
                        {item.status === 'ACTIVE' ? 'Đang hoạt động' : 'Đã thu hồi'}
                      </span>
                    </td>
                    <td className="py-2.5 text-right">
                      {item.status === 'ACTIVE' ? (
                        <button
                          type="button"
                          onClick={() => void handleRevokeKey(item.key_id)}
                          className="inline-flex items-center gap-1 rounded-md border border-rose-200 px-2 py-1 text-[11px] font-semibold text-rose-700 hover:bg-rose-50"
                        >
                          <Trash2 className="h-3 w-3" /> Thu hồi
                        </button>
                      ) : (
                        <span className="text-[11px] text-zinc-400">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Chính sách ngưỡng mặc định */}
        <div className="rounded-xl border border-[#E4E4E7] bg-white p-4 shadow-xs xl:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <Shield className="h-4 w-4 text-sky-500" />
              <h3 className="text-sm font-bold text-[#09090B]">Chính sách ngưỡng mặc định</h3>
            </div>
            <button
              type="button"
              disabled={!policySetting || savingPolicy}
              onClick={() => void handleSavePolicy()}
              className="inline-flex items-center gap-1 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-600 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              {savingPolicy ? 'Đang lưu...' : 'Lưu chính sách'}
            </button>
          </div>

          {savedNotice && (
            <div className="mt-2.5 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-medium text-emerald-800">
              {savedNotice}
            </div>
          )}

          {policySetting && (
            <div className="mt-4 space-y-4">
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-[#09090B]">
                  Mức độ nghiêm ngặt (PolicyPreset)
                </label>
                <div className="grid grid-cols-3 gap-2">
                  {(['STRICT', 'BALANCED', 'CUSTOM'] as PolicyPreset[]).map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() =>
                        setPolicySetting({
                          ...policySetting,
                          policy: createPolicyFromPreset(preset, policySetting.policy),
                        })
                      }
                      className={`rounded-lg border px-2.5 py-2 text-center text-xs font-bold transition ${
                        policySetting.policy.preset === preset
                          ? 'border-sky-500 bg-sky-500 text-white shadow-2xs'
                          : 'border-[#E4E4E7] bg-white text-[#52525B] hover:border-sky-300 hover:text-[#09090B]'
                      }`}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 rounded-lg border border-[#E4E4E7] bg-[#F8FAFC] p-3">
                <div>
                  <div className="flex justify-between text-[11px] font-medium text-[#09090B]">
                    <span>tau_intrinsic</span>
                    <span className="font-mono font-bold text-rose-700">
                      {policySetting.policy.tau_intrinsic.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={policySetting.policy.tau_intrinsic}
                    onChange={(e) =>
                      setPolicySetting({
                        ...policySetting,
                        policy: {
                          ...policySetting.policy,
                          preset: 'CUSTOM',
                          tau_intrinsic: clampThreshold(parseFloat(e.target.value)),
                        },
                      })
                    }
                    className="mt-1.5 h-1.5 w-full accent-rose-600"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-[11px] font-medium text-[#09090B]">
                    <span>tau_extrinsic</span>
                    <span className="font-mono font-bold text-amber-700">
                      {policySetting.policy.tau_extrinsic.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={policySetting.policy.tau_extrinsic}
                    onChange={(e) =>
                      setPolicySetting({
                        ...policySetting,
                        policy: {
                          ...policySetting.policy,
                          preset: 'CUSTOM',
                          tau_extrinsic: clampThreshold(parseFloat(e.target.value)),
                        },
                      })
                    }
                    className="mt-1.5 h-1.5 w-full accent-amber-500"
                  />
                </div>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-semibold text-[#09090B]">
                  Chế độ an toàn (<code className="font-mono">FailMode</code>)
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {(['FAIL_OPEN', 'FAIL_CLOSED'] as FailMode[]).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setPolicySetting({ ...policySetting, fail_mode: mode })}
                      className={`rounded-lg border p-2.5 text-left transition ${
                        policySetting.fail_mode === mode
                          ? 'border-sky-500 bg-sky-100/70 ring-1 ring-sky-500/40'
                          : 'border-[#E4E4E7] bg-white hover:border-sky-300'
                      }`}
                    >
                      <div className="font-mono text-xs font-bold text-[#09090B]">{mode}</div>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Khối 3: Mã mẫu tích hợp nhanh */}
      <section className="rounded-xl border border-zinc-800 bg-[#09090B] text-white shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <Code2 className="h-4 w-4 text-sky-400" />
            <h3 className="text-sm font-bold text-white">
              Mã mẫu tích hợp SDK (Python / TypeScript / cURL)
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <div className="flex rounded-lg bg-zinc-900 p-0.5">
              {(
                [
                  { id: 'curl', label: 'cURL' },
                  { id: 'python', label: 'Python SDK' },
                  { id: 'typescript', label: 'TypeScript SDK' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setSnippetTab(tab.id)}
                  className={`rounded-md px-3 py-1 text-xs font-semibold transition ${
                    snippetTab === tab.id
                      ? 'bg-sky-500 text-white'
                      : 'text-[#D4D4D8] hover:text-white'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => void handleCopy(`snippet-${snippetTab}`, snippets[snippetTab])}
              className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-semibold text-[#D4D4D8] hover:border-sky-500 hover:text-white"
            >
              {copiedId === `snippet-${snippetTab}` ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" /> Đã sao chép
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" /> Sao chép
                </>
              )}
            </button>
          </div>
        </div>
        <pre className="custom-scrollbar overflow-x-auto p-4 font-mono text-xs leading-6 text-sky-100">
          <code>{snippets[snippetTab]}</code>
        </pre>
      </section>
    </div>
  )
}
