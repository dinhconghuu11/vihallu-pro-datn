# AGENTS.md — ViHallu Enterprise v2.0 (Workspace: C:\DATN CGIANG)

## 1. BỐI CẢNH & NGUYÊN TẮC CỨNG
- Đây là kho mã nguồn **Nhánh Thương mại ViHallu Enterprise v2.0**, xây dựng mới hoàn toàn theo kiến trúc Contract-First (5 tầng, kiểm chứng cấp độ mệnh đề Claim-level).
- **TUYỆT ĐỐI KHÔNG** đọc, chỉnh sửa, di chuyển hoặc xóa bất kỳ tệp nào nằm ngoài `C:\DATN CGIANG` (đặc biệt bảo vệ `C:\DATN*`, `C:\DO_AN_TOT_NGHIEP` và các thư mục hệ thống).
- **TUYỆT ĐỐI KHÔNG** chạy lệnh xóa đệ quy (`Remove-Item -Recurse -Force`, `rm -rf`) lên thư mục gốc hoặc thư mục cha.

## 2. BẢO VỆ TÀI NGUYÊN MÁY TRẠM (CHẶNG 1 — ĐANG CHẠY TRAIN DỰ ÁN KHÁC)
- Máy đang chạy phiên huấn luyện GPU khác (RTX 3050 4 GB VRAM, 16 GB RAM).
- **CẤM** tải trọng số Hugging Face lớn, **CẤM** cài/khởi chạy PyTorch CUDA hoặc ép ONNX chạy trên GPU trong Chặng 1.
- **CẤM** khởi chạy Docker Desktop / `docker compose up` trong Chặng 1 (chỉ viết file cấu hình trong `deploy/`).
- Mọi kiểm thử ở Chặng 1 phải chạy **thuần CPU**, dùng `MockB0Engine`, SQLite/In-memory mock hoặc MSW Mock.
- Không mở đồng thời nhiều phiên trình duyệt kiểm thử (chỉ Luồng 3 dùng trình duyệt khi cần verify UI).

## 3. NGUỒN CHÂN LÝ DUY NHẤT (CONTRACT-FIRST)
- Tệp `contracts/schemas.py` đã được khóa ở Bước 0. **KHÔNG tự ý sửa đổi tên trường, kiểu dữ liệu hoặc enum** trong `contracts/schemas.py` khi chưa có xác nhận của người dùng.
- Chuẩn hóa văn bản tạo `context_hash` bắt buộc dùng đúng 5 bước: NFKC -> lowercase (chỉ trên bản sao băm) -> gộp khoảng trắng -> strip -> SHA-256.
- Mọi `char_span` bắt buộc tính trên **chuỗi gốc chưa chuẩn hóa** để không lệch vị trí tô màu trên UI.
- `PIIScrubber` chỉ chạy **trước bước ghi Log / Database / `feedback_pool`**, không bao giờ chạy trước bước AI Inference.

## 4. PHÂN QUYỀN 3 LUỒNG SONG SONG (KHÔNG CHỒNG LẤN THƯ MỤC)
- **Luồng 1 (AI Engine):** CHỈ được sửa trong `engine/`.
  - Nhiệm vụ Chặng 1: `ClaimSplitter` tiếng Việt (bảo toàn viết tắt `TP. HCM`, `Điều 2.1`, `NĐ-CP`, số thập phân), `BM25s` Retriever (unigram + bigram, RRF), `FastSymbolicExtractor` (< 2 ms), `MockB0Engine` implement `InferenceEngineProtocol`, và `pytest` trong `engine/tests/`.
- **Luồng 2 (Backend & Infra):** CHỈ được sửa trong `backend/` và `deploy/` (được phép xuất `contracts/openapi.json` từ FastAPI).
  - Nhiệm vụ Chặng 1: FastAPI Gateway (`/v1/guardrail/verify`, `/v1/batches`, `/v1/batches/{id}/events`, `/v1/feedback`, `/health/ready`) gắn `MockB0Engine`, Auth kép (`JWT` + `X-API-Key` SHA-256), Sliding-Window Rate Limiter, Exact Hash Cache, `PIIScrubber`, ARQ Worker (chunk 256 dòng + SSE heartbeat 15s), Alembic migrations (`001_init.sql` 8 bảng PostgreSQL 16), và bộ file `deploy/`.
- **Luồng 3 (Web Portal & SDKs):** CHỈ được sửa trong `portal/` và `sdks/`.
  - Nhiệm vụ Chặng 1: Vite + React + TypeScript + TailwindCSS, sinh type từ `contracts/openapi.json`, chạy MSW Mock đủ 3 màn hình (`Guardrail Studio` tô màu mệnh đề + cuộn sáng `char_span` + Threshold Simulator; `Batch Auditing Center`; `Developer & Billing Console`), và khung `sdks/python`, `sdks/typescript` (`FAIL_OPEN` / `FAIL_CLOSED`).
