// Tích hợp ViHallu Guardrail vào LlamaIndex.TS (8 dòng)
import { ViHalluClient } from '@vihallu/sdk'

const guardrail = new ViHalluClient({ apiKey: process.env.VIHALLU_API_KEY!, failMode: 'FAIL_CLOSED', throwOnFailClosed: false })

export async function verifiedQuery(queryEngine: { query: (q: string) => Promise<{ response: string; sourceNodes?: Array<{ node: { getContent: () => string } }> }> }, question: string) {
  const out = await queryEngine.query(question)
  const context = (out.sourceNodes ?? []).map((n) => n.node.getContent()).join('\n')
  const check = await guardrail.verify({ context, prompt: question, response: out.response, policy: { preset: 'STRICT', tau_intrinsic: 0.3, tau_extrinsic: 0.4 } })
  return check.verdict === 'PASS' ? out.response : `[Đã chặn ảo giác] ${check.claims[0]?.rewrite_hint ?? ''}`
}
