import { useState } from 'react'
import {
  FileSpreadsheet,
  KeyRound,
  Radio,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { API_BASE_URL, USE_MOCK } from './lib/api'
import { GuardrailStudioPage } from './pages/GuardrailStudioPage'
import { BatchAuditingPage } from './pages/BatchAuditingPage'
import { DeveloperConsolePage } from './pages/DeveloperConsolePage'

type PageId = 'studio' | 'batch' | 'console'

const NAV_ITEMS: Array<{
  id: PageId
  label: string
  subtitle: string
  icon: typeof Sparkles
}> = [
  {
    id: 'studio',
    label: 'Guardrail Studio',
    subtitle: 'Kiểm chứng mệnh đề & char_span',
    icon: Sparkles,
  },
  {
    id: 'batch',
    label: 'Batch Auditing Center',
    subtitle: 'Kiểm toán CSV, SSE & Ma trận 3×3',
    icon: FileSpreadsheet,
  },
  {
    id: 'console',
    label: 'Developer & Billing',
    subtitle: 'API Keys, Chính sách & Hạn mức',
    icon: KeyRound,
  },
]

export function App() {
  const [activePage, setActivePage] = useState<PageId>('studio')
  const currentMeta = NAV_ITEMS.find((n) => n.id === activePage) ?? NAV_ITEMS[0]

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Sidebar điều hướng doanh nghiệp */}
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col border-r border-slate-200 bg-slate-950 text-slate-100 lg:flex">
        <div className="border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-white">
                ViHallu Enterprise
              </div>
              <div className="font-mono text-[10.5px] text-indigo-300">
                v2.0 · Claim-Level Guardrail
              </div>
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1.5 px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = item.id === activePage
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActivePage(item.id)}
                className={`flex w-full items-start gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                  active
                    ? 'bg-indigo-600 text-white shadow-xs'
                    : 'text-slate-300 hover:bg-slate-900 hover:text-white'
                }`}
              >
                <Icon className="mt-0.5 h-4 w-4 shrink-0" />
                <div>
                  <div className="text-xs font-semibold">{item.label}</div>
                  <div
                    className={`mt-0.5 text-[10.5px] ${
                      active ? 'text-indigo-100' : 'text-slate-400'
                    }`}
                  >
                    {item.subtitle}
                  </div>
                </div>
              </button>
            )
          })}
        </nav>

        {/* Trạng thái nguồn dữ liệu MSW Mock vs API thật */}
        <div className="border-t border-slate-800 p-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                <Radio
                  className={`h-3.5 w-3.5 ${
                    USE_MOCK ? 'text-amber-400' : 'text-emerald-400'
                  }`}
                />
                {USE_MOCK ? 'MSW Mock Mode' : 'Live FastAPI'}
              </span>
              <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[9.5px] text-slate-300">
                {USE_MOCK ? 'Chặng 1' : 'Mốc 2'}
              </span>
            </div>
            <p className="mt-1.5 break-all font-mono text-[10px] text-slate-400">
              {USE_MOCK
                ? 'VITE_USE_MOCK=true (Service Worker)'
                : API_BASE_URL}
            </p>
          </div>
        </div>
      </aside>

      {/* Khu vực nội dung chính */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3">
            <div>
              <h1 className="text-base font-bold text-slate-900">{currentMeta.label}</h1>
              <p className="text-xs text-slate-500">{currentMeta.subtitle}</p>
            </div>

            {/* Mobile/Tablet switcher */}
            <div className="flex items-center gap-1.5 lg:hidden">
              {NAV_ITEMS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActivePage(item.id)}
                  className={`rounded-lg px-2.5 py-1.5 text-xs font-semibold ${
                    item.id === activePage
                      ? 'bg-indigo-600 text-white'
                      : 'bg-slate-100 text-slate-700'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="hidden items-center gap-2 sm:flex">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-semibold ${
                  USE_MOCK
                    ? 'border-amber-200 bg-amber-50 text-amber-800'
                    : 'border-emerald-200 bg-emerald-50 text-emerald-800'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    USE_MOCK ? 'bg-amber-500' : 'bg-emerald-500'
                  }`}
                />
                {USE_MOCK
                  ? 'Giả lập MSW · Contract-First'
                  : `Kết nối API · ${API_BASE_URL}`}
              </span>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-5">
          {activePage === 'studio' && <GuardrailStudioPage />}
          {activePage === 'batch' && <BatchAuditingPage />}
          {activePage === 'console' && <DeveloperConsolePage />}
        </main>
      </div>
    </div>
  )
}

export default App
