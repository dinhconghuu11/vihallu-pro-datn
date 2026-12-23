import { useState } from 'react'
import {
  BarChart3,
  FileSpreadsheet,
  KeyRound,
  Radio,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { GuardrailStudioPage } from './pages/GuardrailStudioPage'
import { BatchAuditingPage } from './pages/BatchAuditingPage'
import { ModelComparisonPage } from './pages/ModelComparisonPage'
import { DeveloperConsolePage } from './pages/DeveloperConsolePage'

type PageId = 'studio' | 'batch' | 'models' | 'console'

const NAV_ITEMS: Array<{
  id: PageId
  label: string
  subtitle: string
  icon: typeof Sparkles
}> = [
  {
    id: 'studio',
    label: 'Kiểm tra đơn lẻ',
    subtitle: 'Mệnh đề, Evidence & char_span',
    icon: Sparkles,
  },
  {
    id: 'batch',
    label: 'Đánh giá hàng loạt',
    subtitle: 'Upload CSV, Macro-F1 & Ma trận 3×3',
    icon: FileSpreadsheet,
  },
  {
    id: 'models',
    label: 'So sánh mô hình',
    subtitle: 'Đối chiếu B0 / B1 / B2 & Độ trễ',
    icon: BarChart3,
  },
  {
    id: 'console',
    label: 'Quản trị API',
    subtitle: 'API Keys, Chính sách & SDK',
    icon: KeyRound,
  },
]

export function App() {
  const [activePage, setActivePage] = useState<PageId>('studio')
  const currentMeta = NAV_ITEMS.find((n) => n.id === activePage) ?? NAV_ITEMS[0]

  return (
    <div className="flex min-h-screen bg-[#F8FAFC] text-[#09090B]">
      {/* Sidebar điều hướng thương mại — Đen tuyền (#09090B) + nhấn Xanh da trời (#0EA5E9) */}
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col border-r border-zinc-800 bg-[#09090B] text-white lg:flex">
        <div className="border-b border-zinc-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-sky-500 text-white shadow-xs">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-white">
                ViHallu Enterprise
              </div>
              <div className="font-mono text-[10.5px] text-sky-400">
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
                    ? 'bg-sky-500 text-white shadow-xs'
                    : 'text-[#D4D4D8] hover:bg-zinc-900 hover:text-white'
                }`}
              >
                <Icon className="mt-0.5 h-4 w-4 shrink-0" />
                <div>
                  <div className="text-xs font-semibold">{item.label}</div>
                  <div
                    className={`mt-0.5 text-[10.5px] ${
                      active ? 'text-sky-50' : 'text-zinc-400'
                    }`}
                  >
                    {item.subtitle}
                  </div>
                </div>
              </button>
            )
          })}
        </nav>

        <div className="border-t border-zinc-800 p-4">
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/90 p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-white">
                <Radio className="h-3.5 w-3.5 text-emerald-400" />
                ModelRegistry Trực tiếp
              </span>
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[9.5px] text-sky-400">
                1 Cổng
              </span>
            </div>
            <p className="mt-1.5 font-mono text-[10px] text-zinc-400">
              API cùng gốc (/api/*) · Không Mock
            </p>
          </div>
        </div>
      </aside>

      {/* Khu vực nội dung chính */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 border-b border-[#E4E4E7] bg-white/95 backdrop-blur-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3">
            <div>
              <h1 className="text-base font-bold text-[#09090B]">{currentMeta.label}</h1>
              <p className="text-xs text-[#52525B]">{currentMeta.subtitle}</p>
            </div>

            {/* Mobile/Tablet switcher */}
            <div className="flex flex-wrap items-center gap-1.5 lg:hidden">
              {NAV_ITEMS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActivePage(item.id)}
                  className={`rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                    item.id === activePage
                      ? 'bg-sky-500 text-white'
                      : 'border border-[#E4E4E7] bg-[#F8FAFC] text-[#09090B] hover:bg-sky-50'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="hidden items-center gap-2 sm:flex">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-50 px-3 py-1 text-[11px] font-semibold text-sky-700">
                <span className="h-2 w-2 rounded-full bg-sky-500" />
                Single-Port FastAPI · Real Checkpoints
              </span>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-5">
          {activePage === 'studio' && <GuardrailStudioPage />}
          {activePage === 'batch' && <BatchAuditingPage />}
          {activePage === 'models' && <ModelComparisonPage />}
          {activePage === 'console' && <DeveloperConsolePage />}
        </main>
      </div>
    </div>
  )
}

export default App
