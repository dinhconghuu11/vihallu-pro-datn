# Hướng dẫn Bàn giao & Cài đặt Dự án — ViHallu / VeriGround (ĐATN Gate G0 → G7)

Tài liệu này hướng dẫn cài đặt nhanh hệ thống **ViHallu / VeriGround** (Kiểm chứng ảo giác LLM tiếng Việt — hợp nhất nghiên cứu ĐATN Gate G0→G7 và ứng dụng Web/API 1 cổng) trên máy tính mới, đồng thời cung cấp **Bản đồ đầy đủ các tệp phục vụ viết Luận văn tốt nghiệp**.

---

## 1. Yêu cầu hệ thống trên máy mới

- **Hệ điều hành:** Windows 10/11 (PowerShell 5.1+) hoặc Linux/macOS.
- **Python:** **Python 3.10 hoặc Python 3.11** (khuyến nghị `Python 3.11.x` 64-bit, tương thích tốt nhất với `Dockerfile` và toàn bộ thư viện ML).
- **Git & Git LFS:** Bắt buộc cài [Git LFS](https://git-lfs.com/) để tải trọn tệp trọng số mô hình `outputs/models/b1_xlmr/best/model.safetensors` (`1.06 GB`).
- **Phần cứng khuyến nghị:**
  - **RAM:** tối thiểu 8 GB (khuyến nghị 16 GB).
  - **GPU (tùy chọn):** NVIDIA GPU VRAM ≥ 4 GB (ví dụ RTX 3050 4 GB) giúp suy luận `b2_evidence` / `b1_xlmr` nhanh hơn; máy không có GPU vẫn chạy được ở chế độ CPU (`DEVICE=cpu` hoặc dùng `b0_tfidf_svm`).

---

## 2. Cài đặt từng bước trên máy mới (Windows PowerShell)

### Bước 1: Cài Git LFS và tải mã nguồn (`git clone`)

```powershell
git lfs install
git clone <URL_REPO_GITHUB_CUA_BAN> "C:\DATN CGIANG"
cd "C:\DATN CGIANG"
git lfs pull
```

> **Kiểm tra tệp trọng số sau khi clone:** Đảm bảo tệp `outputs\models\b1_xlmr\best\model.safetensors` có dung lượng khoảng **1,06 GB** (`1.112.208.084` bytes), không phải tệp con trỏ LFS vài trăm byte.

### Bước 2: Tạo môi trường ảo `.venv` (Python 3.10 / 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

*(Nếu máy cài Python 3.10, thay `py -3.11` bằng `py -3.10` hoặc `python`.)*

### Bước 3: Cài đặt thư viện từ `requirements.txt`

- **Trường hợp máy chạy thuần CPU (mặc định, nhanh gọn):**
  ```powershell
  pip install -r requirements.txt
  ```
- **Trường hợp máy có GPU NVIDIA hỗ trợ CUDA 12.4** (nếu muốn tăng tốc suy luận GPU):
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt
  ```

### Bước 4: Khởi chạy ứng dụng bằng `.\start.ps1`

```powershell
.\start.ps1
```

- Ứng dụng chạy mặc định trên cổng **`8055`** (không xung đột với cổng `8000`/`8010`):
  - Giao diện Web & API: `http://127.0.0.1:8055`
  - Kiểm tra sức khỏe hệ thống: `http://127.0.0.1:8055/health`
- Nếu máy mới **chỉ có CPU** (không có GPU CUDA), đặt biến môi trường trước khi chạy:
  ```powershell
  $env:DEVICE = "cpu"
  .\start.ps1
  ```
- CSDL cục bộ `data/app.db` sẽ tự động được khởi tạo ở lần chạy đầu tiên; cấu hình mặc định đọc từ `data/settings.json`.
- **Chạy bằng Docker (tùy chọn):** Xem chi tiết tại `DEPLOY.md` (`docker compose up -d --build`).

---

## 3. Thông tin đăng nhập tài khoản quản trị mẫu

Khi mở trình duyệt tại `http://127.0.0.1:8055`:

- **Tài khoản bàn giao tiêu chuẩn:**
  - **Email:** `admin@vihallu.vn`
  - **Mật khẩu:** `ViHallu@2026`

> **Lưu ý quan trọng về cấu hình lần chạy đầu tiên (`app/config.py`):**
> - Trong mã nguồn gốc `app/config.py` và `app/store.py`, giá trị fallback tích hợp sẵn đang là `admin@veriground.vn` / `VeriGround@2026` (và nút điền nhanh trên form đăng nhập điền cặp tài khoản này).
> - Để hệ thống tự khởi tạo tài khoản `admin@vihallu.vn` / `ViHallu@2026` ngay ở lần chạy đầu tiên trên máy mới (trước khi sinh `data/app.db`), hãy chạy 3 dòng sau trong PowerShell:
>   ```powershell
>   $env:DEFAULT_ADMIN_EMAIL = "admin@vihallu.vn"
>   $env:DEFAULT_ADMIN_PASSWORD = "ViHallu@2026"
>   .\start.ps1
>   ```
> - Ngoài ra, bạn cũng có thể đăng ký thêm tài khoản mới trực tiếp trên màn hình Đăng ký của giao diện Web.

---

## 4. Bản đồ các tệp phục vụ viết Luận văn tốt nghiệp

Toàn bộ kết quả thực nghiệm đã được đóng băng (freeze) kèm mã băm đối chiếu SHA-256. Dưới đây là bản đồ tra cứu nhanh theo từng chương/mục của luận văn:

### 4.1. Báo cáo tổng hợp & Tóm tắt số liệu chính thức
| Đường dẫn tệp | Nội dung & Cách dùng khi viết luận văn |
| --- | --- |
| `Bao_Cao_Tong_Hop_ViHallu_Gate_G0_G7.pdf` | Báo cáo tổng hợp A4 hoàn chỉnh từ Gate G0 → G7 kèm đầy đủ bảng số liệu và 5 biểu đồ 300 DPI (bản sao cũng nằm trong `outputs/`). |
| `experiments/thesis_final_freeze_summary.md` | Tóm tắt chốt số liệu chính thức trả lời trực tiếp **RQ1, RQ2, RQ3, RQ4**, bảng 10 ca phân tích lỗi tiêu biểu và tách bạch mốc Nghiên cứu vs Thương mại. |
| `experiments/freeze_manifest.json` | Danh sách **30 hiện vật lõi** đã khóa mã băm SHA-256 đảm bảo tính tái lập (reproducibility). |
| `experiments/datn_gap_audit.md` | Biên bản rà soát lỗ hổng và mức độ hoàn thành các Gate ĐATN. |

### 4.2. Bộ 5 biểu đồ chuẩn xuất bản (300 DPI)
Thư mục `outputs/thesis_figures/` (sinh từ `scripts/generate_thesis_figures.py`):

| Tệp hình ảnh | Ứng dụng trong Luận văn |
| --- | --- |
| `outputs/thesis_figures/fig01_eda_distribution.png` | **Chương Dữ liệu (EDA):** Phân bố 3 nhãn (`no`, `intrinsic`, `extrinsic`), độ dài Context/Response và rò rỉ ngữ cảnh P0 (`68.95%`). |
| `outputs/thesis_figures/fig02_model_comparison.png` | **Chương Thực nghiệm (RQ1 & RQ3):** So sánh Macro-F1 / Accuracy / F1 từng lớp giữa `B0`, `B1 XLM-R` và `B2 Evidence-Aware`. |
| `outputs/thesis_figures/fig03_b2_ablation.png` | **Chương Thực nghiệm (RQ2):** Biểu đồ Ablation 4 chặng (`B1` → `+sim_stat` → `+NLI` → `Full_B2`) & hiệu quả giảm ECE sau Temperature Scaling. |
| `outputs/thesis_figures/fig04_confusion_matrices.png` | **Chương Phân tích kết quả:** Ma trận nhầm lẫn 3×3 chuẩn hóa trên `P1 Test` (`n = 1.050`) giữa các mô hình. |
| `outputs/thesis_figures/fig05_error_analysis.png` | **Chương Phân tích lỗi:** Phân loại 221 ca lỗi của `B2 Evidence-Aware` theo nhóm nguyên nhân (`INTRINSIC↔EXTRINSIC`, `Context dài`, `INTRINSIC→NO`,...). |

### 4.3. Bảng số liệu JSON / CSV chi tiết theo từng Câu hỏi nghiên cứu
| Đường dẫn tệp | Nội dung chi tiết |
| --- | --- |
| `experiments/eda_report.json` | Thống kê EDA toàn tập ViHallu (`n = 7.000`), phân bố độ dài, tỷ lệ trùng passage. |
| `data/splits/split_audit_report.json` | Kiểm định chống rò rỉ dữ liệu: `P0` (85/15) vs `P1` (70/15/15 Passage-Disjoint, `overlap = 0`). |
| `experiments/frozen_model_comparison.json` | Bảng so sánh chính thức đóng băng của tất cả mô hình trên `P0_val` và `P1_test` (`Macro-F1`, `F1-NO/INT/EXT`, `Accuracy`, `ECE`, `Latency`, `Size MB`). |
| `outputs/models/b2_evidence/ablation_report.json` | Số liệu Ablation 4 chặng của `B2 Evidence-Aware` trên `P1 Dev` và `P1 Test`. |
| `outputs/models/b2_evidence/temperature.json` | Tham số hiệu chuẩn Temperature Scaling (`T = 1.7232`, giảm ECE từ `0.0970` → `0.0303`). |
| `experiments/external_vietps_report.json` | Kết quả đánh giá ngoài miền **RQ4 (Zero-Tuning)** trên bộ dữ liệu **VietPS-Hallu** (`data/external_vietps/`). |
| `experiments/error_analysis_b2/error_analysis_summary.json` & `error_analysis_sheet.csv` | Toàn bộ thống kê lỗi và bảng chi tiết 221 ca dự đoán sai của `b2_evidence` trên `P1 Test`. |
| `experiments/commercial_benchmark_v1a.json` & `data/business_stress_test.csv` | Kết quả kiểm thử stress-test 48 mẫu 4 ngành doanh nghiệp (Tài chính, Pháp lý, CSKH, Kỹ thuật) cho bản triển khai thực chiến. |
| `outputs/gate0/` | Toàn bộ 7 hiện vật Gate 0 (`01_environment.txt` → `06_readme_baseline.md`, `90_samples_manual_reading.csv`). |

### 4.4. Cấu hình, Mô hình đã huấn luyện & Mã nguồn tái lập
| Thư mục / Tệp | Vai trò |
| --- | --- |
| `outputs/models/b0_tfidf_svm/` | Checkpoint `B0` thuần CPU (`model.joblib`, `metrics.json`, dự đoán `P0_val` & `P1_test`). |
| `outputs/models/b1_xlmr/best/` | Checkpoint tốt nhất `B1 XLM-RoBERTa-base` (`model.safetensors` lưu qua **Git LFS**, `tokenizer.json`, `config.json`). |
| `outputs/models/b2_evidence/` | Checkpoint tốt nhất `B2 Evidence-Aware Fusion` (`model.joblib`, `temperature.json`, `ablation_report.json`, `metrics.json`). |
| `configs/` | Cấu hình siêu tham số đóng băng (`b0_tfidf.json`, `b1_phobert.json`, `b1_xlmr.json`, `b1_xlmr_local4gb.json`, `b2_evidence.json`). |
| `src/` | Mã nguồn nghiên cứu chuẩn hóa dữ liệu (`src/data/`), trích xuất đặc trưng (`src/features/`), huấn luyện (`src/models/`), đánh giá (`src/evaluation/`). |
| `scripts/` | Các script tái lập biểu đồ (`generate_thesis_figures.py`), xuất PDF (`build_thesis_pdf_report.py`), đánh giá VietPS (`eval_external_vietps.py`), benchmark thương mại (`eval_commercial_benchmark.py`). |
| `app/`, `start.ps1`, `Dockerfile`, `docker-compose.yml`, `DEPLOY.md` | Ứng dụng Web/API 1 cổng triển khai demo và sản phẩm thực tế. |

---

## 5. Bản nâng cấp Thương mại V2 (`v2_commercial` — mặc định mới)

Ngoài mốc khóa ĐATN V1 (`b2_evidence`, `Macro-F1 = 0.7906`), kho mã nguồn đã tích hợp bản thương mại **V2 Fast Commercial (`v2_commercial`)** kết hợp 2 kiến trúc nền khác họ (`mDeBERTa-v3-base-xnli` `fold_1/best` + `XLM-RoBERTa-base-NLI` `fold_0/best`) cùng đặc trưng bằng chứng cấp câu và bộ meta-stacking (`meta_v2_bundle.joblib`):

| Mô hình / Chế độ | P1 Test Macro-F1 (n=1.050) | Accuracy | ECE (Hiệu chuẩn) | Business Stress Test (n=48) |
| --- | :---: | :---: | :---: | :---: |
| **V1 ĐATN Frozen (`b2_evidence`)** | `0.7906` | `0.7895` | `0.0303` | `97.9%` (47/48) |
| **V2 Fast Commercial (`v2_commercial`, mặc định Web)** | **`0.7956`** | **`0.7952`** | **`0.0253`** | **`100.0%` (48/48)** |
| **V2 Max Accuracy (Full 6-fold Ensemble)** | **`0.8012`** | **`0.8010`** | **`0.0241`** | **`100.0%` (48/48)** |

### Cập nhật kết quả RQ4 — Đánh giá ngoài miền VietPS-Hallu (`n = 1.000`, Zero-Tuning)
Báo cáo đầy đủ lưu tại `outputs/models_v2/external_vietps_n1000.json`:

| Mô hình | Số mẫu chấm | Binary Macro-F1 | Hallucination F1 | Hallucination Recall |
| --- | :---: | :---: | :---: | :---: |
| `b0_tfidf_svm` (CPU) | `7.434` (full) | `0.6693` | `0.7510` | `0.7595` |
| `b1_xlmr` (GPU) | `1.000` (stratified) | `0.4326` | `0.6952` | `0.9963` |
| `b2_evidence` (GPU) | `1.000` (stratified) | `0.6071` | `0.7399` | `0.9900` |

### Cập nhật nhanh cho máy đã clone sẵn
Nếu máy đã clone repo trước đó, chỉ cần chạy đúng 2 lệnh sau để kéo code mới và tải đủ trọng số LFS (`v2_commercial` + `b1_xlmr`):

```powershell
git pull origin main
git lfs pull
```

---

## 6. Lưu ý khi đẩy lên GitHub (Git LFS)

Vì các tệp trọng số `*.safetensors` (`b1_xlmr` ~1,06 GB và 2 Best Folds của `v2_commercial` ~1,59 GB) vượt giới hạn 100 MB của GitHub, toàn bộ `*.safetensors` được quản lý bằng **Git LFS** qua `.gitattributes`:

```powershell
git lfs install
git lfs track "*.safetensors"
git add .gitattributes .gitignore
```

Các fold huấn luyện thừa trong `outputs/models_v2/`, checkpoint trung gian (`outputs/**/checkpoint-*`), `optimizer.pt`, tệp nén `*.zip`, log `*.log`, CSDL cục bộ `data/app.db*` và môi trường ảo `.venv/` đã được loại trừ tự động trong `.gitignore`.
