// Dify HTTP Webhook / Edge Middleware gọi ViHallu Guardrail (8 dòng)
import { ViHalluClient } from '@vihallu/sdk'

const client = new ViHalluClient({ baseUrl: 'http://127.0.0.1:8000', apiKey: process.env.VIHALLU_API_KEY!, failMode: 'FAIL_OPEN' })

export async function handleDifyHook(body: { context: string; query: string; llm_answer: string }) {
  const res = await client.verify({ context: body.context, prompt: body.query, response: body.llm_answer })
  return { verdict: res.verdict, final_answer: res.verdict === 'BLOCK_INTRINSIC' ? 'Nội dung chưa khớp tài liệu gốc.' : body.llm_answer }
}
