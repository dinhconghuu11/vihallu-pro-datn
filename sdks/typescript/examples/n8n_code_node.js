// n8n Code Node (JavaScript) gọi trực tiếp ViHallu Guardrail (9 dòng)
const res = await this.helpers.httpRequest({
  method: 'POST',
  url: 'http://127.0.0.1:8000/v1/guardrail/verify',
  headers: { 'X-API-Key': $env.VIHALLU_API_KEY },
  body: { context: $json.context, prompt: $json.prompt, response: $json.response, policy: { preset: 'BALANCED', tau_intrinsic: 0.45, tau_extrinsic: 0.55 } },
  timeout: 3000,
})
return [{ json: { ...$json, verdict: res.verdict, safe_response: res.verdict === 'BLOCK_INTRINSIC' ? 'Thông tin đang được xác minh.' : $json.response } }]
