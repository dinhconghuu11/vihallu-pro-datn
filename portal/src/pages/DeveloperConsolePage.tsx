import { useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  BarChart3,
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
  TenantQuotaUsage,
} from '../types/contracts'
import {
  createApiKey,
  getApiKeysAndQuota,
  getDomainPolicy,
  revokeApiKey,
  updateDomainPolicy,
} from '../lib/api'
import { clampThreshold, createPolicyFromPreset } from '../lib/policy'

type SnippetTab = 'curl' | 'python' | 'typescript'

export function DeveloperConsolePage() {
  const [keys, setKeys] = useState<ApiKeyItem[]>([])
  const [quota, setQuota] = useState<TenantQuotaUsage | null>(null)
  const [policySetting, setPolicySetting] = useState<DomainPolicySetting | null>(null)

  const [newKeyName, setNewKeyName] = useState<string>('')
  const [newKeyEnv, setNewKeyEnv] = useState<'production' | 'staging' | 'sandbox'>('production')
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
          getApiKeysAndQuota(),
          getDomainPolicy(),
        ])
        setKeys(keysRes.items)
        setQuota(keysRes.quota)
        setPolicySetting(polRes)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Không thể tải cấu hình Developer Console.')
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
        environment: newKeyEnv,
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
      setSavedNotice('Đã cập nhật chính sách miền mặc định thành công.')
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

  const activePreset = policySetting?.policy.preset ?? 'STRICT'
  const activeTauInt = policySetting?.policy.tau_intrinsic ?? 0.30
  const activeTauExt = policySetting?.policy.tau_extrinsic ?? 0.40
  const activeFailMode = policySetting?.fail_mode ?? 'FAIL_OPEN'

  const snippets = useMemo<Record<SnippetTab, string>>(() => {
    const apiBase = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'
    const keyPlaceholder = revealedSecret?.plaintext_key ?? 'vh_live_YOUR_API_KEY'

    return {
      curl: `curl -X POST "${apiBase}/v1/guardrail/verify" \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: ${keyPlaceholder}" \\
  -d '{
    "context": "Lãi suất ưu đãi 12 tháng đầu cố định 8,2%/năm.",
    "prompt": "Lãi suất năm đầu là bao nhiêu?",
    "response": "Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",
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
    timeout=3.0,
)

res = client.verify(
    context="Lãi suất ưu đãi 12 tháng đầu cố định 8,2%/năm.",
    prompt="Lãi suất năm đầu là bao nhiêu?",
    response="Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",
    policy=PolicyConfig(
        preset=PolicyPreset.${activePreset},
        tau_intrinsic=${activeTauInt.toFixed(2)},
        tau_extrinsic=${activeTauExt.toFixed(2)},
    ),
)
print(res.verdict, res.overall_label, res.claims[0].rewrite_hint)`,
      typescript: `import { ViHalluClient } from "@vihallu/sdk";

const client = new ViHalluClient({
  baseUrl: "${apiBase}",
  apiKey: "${keyPlaceholder}",
  failMode: "${activeFailMode}",
  timeoutMs: 3000,
});

const res = await client.verify({
  context: "Lãi suất ưu đãi 12 tháng đầu cố định 8,2%/năm.",
  prompt: "Lãi suất năm đầu là bao nhiêu?",
  response: "Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",
  policy: {
    preset: "${activePreset}",
    tau_intrinsic: ${activeTauInt.toFixed(2)},
    tau_extrinsic: ${activeTauExt.toFixed(2)},
  },
});
console.log(res.verdict, res.overall_label);`,
    }
  }, [activePreset, activeTauInt, activeTauExt, activeFailMode, revealedSecret])

  const quotaPercent = quota
    ? Math.min(100, (quota.used_calls_this_month / Math.max(1, quota.monthly_quota_calls)) * 100)
    : 0
  const rpsPercent = quota
    ? Math.min(100, (quota.current_peak_rps / Math.max(1, quota.rate_limit_rps)) * 100)
    : 0
  const maxDailyCalls = quota
    ? Math.max(...quota.daily_usage.map((d) => d.total_calls), 1)
    : 1

  return (
    <div className="space-y-5">
      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {error}
        </div>
      )}

      {/* Khối 1: Hạn mức monthly_quota_calls & rate_limit_rps + Biểu đồ 7 ngày */}
      {quota && (
        <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-5">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-1.5">
                  <Gauge className="h-4 w-4 text-indigo-600" />
                  <h2 className="text-sm font-bold text-slate-900">
                    Hạn mức & Lưu lượng Doanh nghiệp
                  </h2>
                </div>
                <p className="mt-0.5 text-xs text-slate-500">
                  {quota.tenant_name} · {quota.plan_tier}
                </p>
              </div>
              <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700">
                Reset: {quota.billing_cycle_reset}
              </span>
            </div>

            {/* monthly_quota_calls */}
            <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-700">
                  Hạn mức tháng (<code className="font-mono text-indigo-700">monthly_quota_calls</code>)
                </span>
                <span className="font-mono font-bold text-slate-900">
                  {quota.used_calls_this_month.toLocaleString('vi-VN')} /{' '}
                  {quota.monthly_quota_calls.toLocaleString('vi-VN')}
                </span>
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className={`h-full rounded-full ${
                    quotaPercent > 85 ? 'bg-rose-500' : 'bg-indigo-600'
                  }`}
                  style={{ width: `${quotaPercent}%` }}
                />
              </div>
              <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500">
                <span>Đã sử dụng {quotaPercent.toFixed(1)}% hạn mức tháng</span>
                <span>Cache Hit Ratio: {(quota.cache_hit_ratio * 100).toFixed(0)}%</span>
              </div>
            </div>

            {/* rate_limit_rps */}
            <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-700">
                  Giới hạn tốc độ (<code className="font-mono text-emerald-700">rate_limit_rps</code>)
                </span>
                <span className="font-mono font-bold text-slate-900">
                  Đỉnh {quota.current_peak_rps} / {quota.rate_limit_rps} req/s
                </span>
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full rounded-full bg-emerald-500"
                  style={{ width: `${rpsPercent}%` }}
                />
              </div>
              <p className="mt-1.5 text-[11px] text-slate-500">
                Bảo vệ bởi Sliding-Window Rate Limiter (Redis Lua) theo từng tenant API Key.
              </p>
            </div>
          </div>

          {/* Biểu đồ lưu lượng 7 ngày */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <BarChart3 className="h-4 w-4 text-indigo-600" />
                <h3 className="text-sm font-bold text-slate-900">
                  Lưu lượng kiểm chứng 7 ngày gần nhất
                </h3>
              </div>
              <div className="flex items-center gap-3 text-[11px] text-slate-600">
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-xs bg-indigo-500" /> Hợp lệ (PASS)
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-xs bg-amber-400" /> Cảnh báo
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-2.5 rounded-xs bg-rose-500" /> Chặn (BLOCK)
                </span>
              </div>
            </div>

            <div className="mt-5 grid h-44 grid-cols-7 items-end gap-3 px-2">
              {quota.daily_usage.map((day) => {
                const totalHeightPct = Math.max(12, (day.total_calls / maxDailyCalls) * 100)
                const blockPct = (day.blocked_calls / Math.max(1, day.total_calls)) * 100
                const warnPct = (day.warned_calls / Math.max(1, day.total_calls)) * 100
                const passPct = Math.max(0, 100 - blockPct - warnPct)

                return (
                  <div key={day.date} className="flex h-full flex-col items-center justify-end gap-1.5">
                    <span className="font-mono text-[10px] font-semibold text-slate-500">
                      {(day.total_calls / 1000).toFixed(1)}k
                    </span>
                    <div
                      title={`${day.date}: ${day.total_calls.toLocaleString('vi-VN')} calls | Block: ${day.blocked_calls} | Warn: ${day.warned_calls} | Avg: ${day.avg_latency_ms}ms`}
                      className="flex w-full max-w-[44px] flex-col overflow-hidden rounded-t-md bg-slate-100"
                      style={{ height: `${totalHeightPct}%` }}
                    >
                      <div className="bg-rose-500" style={{ height: `${blockPct}%` }} />
                      <div className="bg-amber-400" style={{ height: `${warnPct}%` }} />
                      <div className="bg-indigo-500" style={{ height: `${passPct}%` }} />
                    </div>
                    <div className="text-center">
                      <div className="text-[11px] font-semibold text-slate-700">{day.date}</div>
                      <div className="font-mono text-[9.5px] text-slate-400">
                        {day.avg_latency_ms}ms
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </section>
      )}

      {/* Khối 2: Quản lý khóa X-API-Key & Cấu hình Chính sách Miền mặc định */}
      <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Quản lý API Keys */}
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-7">
          <div className="flex items-center gap-1.5">
            <KeyRound className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-bold text-slate-900">
              Quản lý khóa xác thực <code className="font-mono text-indigo-700">X-API-Key</code>
            </h3>
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            Khóa được băm SHA-256 trên máy chủ; giá trị gốc chỉ hiển thị duy nhất 1 lần ngay khi khởi tạo.
          </p>

          {/* Form tạo khóa mới */}
          <form onSubmit={(e) => void handleCreateKey(e)} className="mt-3 flex flex-wrap gap-2">
            <input
              type="text"
              value={newKeyName}
              onChange={(e) => setNewKeyName(e.target.value)}
              placeholder="Tên ứng dụng / dịch vụ (VD: Chatbot Mobile App Prod)..."
              className="min-w-[220px] flex-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
            <select
              value={newKeyEnv}
              onChange={(e) =>
                setNewKeyEnv(e.target.value as 'production' | 'staging' | 'sandbox')
              }
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 focus:border-indigo-500 focus:outline-none"
            >
              <option value="production">Production</option>
              <option value="staging">Staging</option>
              <option value="sandbox">Sandbox</option>
            </select>
            <button
              type="submit"
              disabled={!newKeyName.trim() || creatingKey}
              className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" /> Tạo khóa mới
            </button>
          </form>

          {/* Khung hiển thị khóa bí mật 1 lần duy nhất */}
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
                  Đã lưu, ẩn đi
                </button>
              </div>
              <div className="mt-2 flex items-center gap-2 rounded-lg border border-amber-200 bg-white px-3 py-2">
                <code className="flex-1 break-all font-mono text-xs font-semibold text-slate-900">
                  {revealedSecret.plaintext_key}
                </code>
                <button
                  type="button"
                  onClick={() => void handleCopy('new-secret', revealedSecret.plaintext_key)}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-700"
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

          {/* Bảng danh sách khóa */}
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-100 text-[10.5px] font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="py-2 pr-3">Tên khóa</th>
                  <th className="py-2 pr-3">Mã hiển thị</th>
                  <th className="py-2 pr-3">Môi trường</th>
                  <th className="py-2 pr-3">Trạng thái</th>
                  <th className="py-2 text-right">Thao tác</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {keys.map((item) => (
                  <tr key={item.key_id} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pr-3">
                      <div className="font-semibold text-slate-900">{item.name}</div>
                      <div className="text-[10.5px] text-slate-400">
                        Tạo: {new Date(item.created_at).toLocaleDateString('vi-VN')}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-700">
                      {item.key_prefix}
                    </td>
                    <td className="py-2.5 pr-3">
                      <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-slate-700">
                        {item.environment}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          item.status === 'ACTIVE'
                            ? 'bg-emerald-100 text-emerald-800'
                            : 'bg-slate-200 text-slate-600'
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
                        <span className="text-[11px] text-slate-400">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Chính sách miền mặc định & Chế độ FAIL_OPEN / FAIL_CLOSED */}
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs xl:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <Shield className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-bold text-slate-900">
                Chính sách miền mặc định
              </h3>
            </div>
            <button
              type="button"
              disabled={!policySetting || savingPolicy}
              onClick={() => void handleSavePolicy()}
              className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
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
              {/* Preset */}
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700">
                  Mức độ nghiêm ngặt mặc định (PolicyPreset)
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
                          ? 'border-indigo-500 bg-indigo-50 text-indigo-800 ring-1 ring-indigo-500/30'
                          : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
              </div>

              {/* Threshold Sliders */}
              <div className="grid grid-cols-2 gap-3 rounded-lg bg-slate-50 p-3">
                <div>
                  <div className="flex justify-between text-[11px] font-medium text-slate-700">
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
                  <div className="flex justify-between text-[11px] font-medium text-slate-700">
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

              {/* FailMode */}
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-slate-700">
                  Chế độ an toàn khi lỗi mạng / timeout (<code className="font-mono">FailMode</code>)
                </label>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {(
                    [
                      {
                        mode: 'FAIL_OPEN' as FailMode,
                        title: 'FAIL_OPEN',
                        desc: 'Trả PASS khi dịch vụ timeout để không gián đoạn chatbot CSKH.',
                      },
                      {
                        mode: 'FAIL_CLOSED' as FailMode,
                        title: 'FAIL_CLOSED',
                        desc: 'Chặn phản hồi / ném ngoại lệ khi mất kết nối (Ngân hàng, Pháp lý).',
                      },
                    ] as const
                  ).map((item) => (
                    <button
                      key={item.mode}
                      type="button"
                      onClick={() =>
                        setPolicySetting({
                          ...policySetting,
                          fail_mode: item.mode,
                        })
                      }
                      className={`rounded-lg border p-2.5 text-left transition ${
                        policySetting.fail_mode === item.mode
                          ? 'border-indigo-500 bg-indigo-50/70 ring-1 ring-indigo-500/30'
                          : 'border-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      <div className="font-mono text-xs font-bold text-slate-900">
                        {item.title}
                      </div>
                      <p className="mt-1 text-[11px] leading-snug text-slate-600">{item.desc}</p>
                    </button>
                  ))}
                </div>
              </div>

              {/* PII Scrubbing toggle */}
              <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-slate-200 p-3">
                <input
                  type="checkbox"
                  checked={policySetting.mask_pii_in_log}
                  onChange={(e) =>
                    setPolicySetting({
                      ...policySetting,
                      mask_pii_in_log: e.target.checked,
                    })
                  }
                  className="mt-0.5 h-4 w-4 rounded accent-indigo-600"
                />
                <div className="text-xs">
                  <div className="font-semibold text-slate-800">
                    Che dữ liệu nhạy cảm trước khi lưu Log & Feedback Pool (<code className="font-mono">PIIScrubber</code>)
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Chỉ chạy trước bước ghi Database/Log, không làm biến dạng văn bản trước suy luận AI.
                  </p>
                </div>
              </label>
            </div>
          )}
        </div>
      </section>

      {/* Khối 3: Khung mã mẫu tích hợp nhanh (cURL / Python / TypeScript) */}
      <section className="rounded-xl border border-slate-200 bg-slate-950 text-slate-100 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <Code2 className="h-4 w-4 text-indigo-400" />
            <h3 className="text-sm font-bold text-white">
              Mã mẫu tích hợp nhanh (Đồng bộ theo chính sách hiện tại)
            </h3>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex rounded-lg bg-slate-900 p-0.5">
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
                      ? 'bg-indigo-600 text-white'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => void handleCopy(`snippet-${snippetTab}`, snippets[snippetTab])}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:bg-slate-800"
            >
              {copiedId === `snippet-${snippetTab}` ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" /> Đã sao chép
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" /> Sao chép mã
                </>
              )}
            </button>
          </div>
        </div>

        <pre className="custom-scrollbar overflow-x-auto p-4 font-mono text-xs leading-6 text-indigo-100">
          <code>{snippets[snippetTab]}</code>
        </pre>
      </section>
    </div>
  )
}
