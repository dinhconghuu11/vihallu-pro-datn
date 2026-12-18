// Tích hợp ViHallu Guardrail vào LangChain.js (7 dòng)
import { RunnableLambda } from '@langchain/core/runnables'
import { ViHalluClient } from '@vihallu/sdk'

const guardrail = new ViHalluClient({ apiKey: process.env.VIHALLU_API_KEY!, failMode: 'FAIL_OPEN', timeoutMs: 3000 })

export const verifyStep = RunnableLambda.from(async (s: { context: string; question: string; answer: string }) => {
  const res = await guardrail.verify({ context: s.context, prompt: s.question, response: s.answer })
  return res.verdict === 'BLOCK_INTRINSIC' ? 'Thông tin chưa được xác thực theo tài liệu nguồn.' : s.answer
})
