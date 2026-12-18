# ViHallu Enterprise v2.0 — TypeScript B2B SDK (`@vihallu/sdk`)

SDK TypeScript không phụ thuộc runtime bên ngoài (dùng `fetch` & `crypto.subtle` chuẩn Web/Node), khớp 100% với `contracts/schemas.py`, hỗ trợ `timeoutMs`, retry backoff và chế độ an toàn `FAIL_OPEN` / `FAIL_CLOSED`.

## Sử dụng nhanh

```ts
import { ViHalluClient } from "@vihallu/sdk";

const client = new ViHalluClient({
  baseUrl: "http://127.0.0.1:8000",
  apiKey: process.env.VIHALLU_API_KEY!,
  failMode: "FAIL_OPEN",
  timeoutMs: 3000,
  maxRetries: 2,
});

const result = await client.verify({
  context: "Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.",
  prompt: "Lãi suất năm đầu là bao nhiêu?",
  response: "Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",
  policy: { preset: "STRICT", tau_intrinsic: 0.30, tau_extrinsic: 0.40 },
});
console.log(result.verdict, result.overall_label);
```

## Build & Kiểm thử

```bash
npm install
npm run build
npm test
```
