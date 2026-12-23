# AGENTS.md — ViHallu Enterprise v2.0 & ĐATN Gate 0→7 (Workspace: C:\DATN CGIANG)

## 1. BỐI CẢNH & NGUYÊN TẮC CỨNG
- Kho mã nguồn hợp nhất **Nghiên cứu ĐATN (Gate 0 → Gate 7)** và **Ứng dụng Thương mại 1 Cổng ViHallu Enterprise v2.0** (FastAPI phục vụ đồng thời `portal/dist` và API thật `/api/*` + `/v1/*`).
- **TUYỆT ĐỐI KHÔNG** đọc, chỉnh sửa, di chuyển hoặc xóa bất kỳ tệp nào nằm ngoài `C:\DATN CGIANG`.
- **TUYỆT ĐỐI KHÔNG** tắt hay đụng vào tiến trình đang chiếm cổng `8000` trên máy (ViHallu chạy mặc định trên cổng riêng `8010`).
- **TUYỆT ĐỐI KHÔNG** chạy lệnh xóa đệ quy lên thư mục gốc hoặc thư mục cha.

## 2. BẢO VỆ TÀI NGUYÊN MÁY TRẠM (THUẦN CPU CỤC BỘ)
- Máy trạm chạy GPU cho tác vụ khác (RTX 3050 4 GB VRAM, 16 GB RAM).
- **CẤM** cài PyTorch CUDA, **CẤM** tải trọng số Transformer/Hugging Face nặng về máy cục bộ, **CẤM** khởi chạy Docker Desktop.
- Huấn luyện B0 (`TF-IDF + Calibrated LinearSVC`) và toàn bộ kiểm thử chạy **thuần CPU**; huấn luyện B1 (`PhoBERT-base-v2`, `XLM-R-base`) và B2 (`Evidence-Aware`) chạy trên **Google Colab T4** qua `notebooks/train_b1_b2_colab.ipynb`, sau đó đặt checkpoint vào `outputs/models/`.

## 3. NGUỒN CHÂN LÝ DUY NHẤT & KHÔNG MOCK
- `contracts/schemas.py` giữ nguyên làm nguồn chân lý Pydantic v2 / OpenAPI 3.1.
- Chuẩn hóa tạo `context_hash` dùng đúng 5 bước: NFKC -> lowercase (chỉ trên bản sao băm) -> gộp khoảng trắng -> strip -> SHA-256.
- Mọi `char_span` tính trên **chuỗi gốc chưa chuẩn hóa**.
- `PIIScrubber` chỉ chạy **sau bước suy luận AI**, ngay trước khi ghi Log / DB / `feedback_pool` / CSV tải về.
- Không còn `MockB0Engine` hay MSW Mock: mọi suy luận đi qua `ModelRegistry` (`engine/src/model_registry.py`) nạp checkpoint thật từ `outputs/models/`.

## 4. CẤU TRÚC THƯ MỤC HỢP NHẤT
- `reference/DSC_2025/`: Bản sao nguyên gốc repo chuẩn DSC_2025 (không chỉnh sửa).
- `data/{raw,processed,splits,external_vietps}/`: Dữ liệu gốc, dữ liệu sạch, tập chia đóng băng `P0` (85/15) & `P1` (70/15/15, `overlap == 0`).
- `src/{data,features,models,evaluation}/`, `configs/`, `notebooks/`: Toàn bộ mã nguồn nghiên cứu Gate 0 → Gate 7 (B0, B1, B2, Ablation, Temperature Scaling, EDA, Error Analysis, VietPS-Hallu).
- `outputs/{gate0,models}/`, `experiments/`: Hiện vật Gate 0, checkpoint thật (`b0_tfidf_svm`, chờ `b1_*`, `b2_*`), `model_comparison.json`, `eda_report.json`.
- `engine/`, `backend/`, `deploy/`: `ModelRegistry`, FastAPI Single-Port (`backend/app/main.py` mount `portal/dist` tại `/`), SQLAlchemy 2.0 `Uuid`, PostgreSQL 16 RLS (`001_init.sql`).
- `portal/`, `sdks/`: Web Portal thương mại thật 4 màn hình (Đen – Trắng – Xanh da trời, gọi `/api/*` cùng gốc) và SDK Python/TypeScript.
