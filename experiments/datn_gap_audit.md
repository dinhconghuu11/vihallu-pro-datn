# Báo cáo Kiểm kê Hiện trạng ĐATN (Gate G0 → G7) — ViHallu (Cập nhật sau Phần 4)

- **Ngày cập nhật:** 2026-12-22
- **Thư mục làm việc:** `C:\DATN CGIANG`
- **Trạng thái tổng thể:** **HOÀN TẤT ĐÓNG BĂNG GATE G7** (sẵn sàng viết khóa luận & demo bảo vệ trên `http://127.0.0.1:8055`).

---

## 1. Bảng tổng hợp kiểm kê Gate G0 → G7

| Gate / Hạng mục | Trạng thái | Đường dẫn hiện vật thực tế | Kết quả / Ghi chú |
| --- | :---: | --- | --- |
| **G0 — Baseline & Môi trường** | **ĐẠT (100%)** | `outputs/gate0/01..06*` + `90_samples_manual_reading.csv` | Đủ 6 tệp bắt buộc + 90 mẫu đọc tay. |
| **G1 — EDA & Leakage Audit** | **ĐẠT (100%)** | `experiments/eda_report.json`, `data/splits/split_audit_report.json`, `outputs/thesis_figures/fig01_eda_distribution.png` | Đủ thống kê nhãn/độ dài/duplicate; xác nhận `P1 overlap = 0` (`zero_overlap_verified: true`). |
| **G2 — Protocol P0 vs P1 (RQ3)** | **ĐẠT (B0)** | `data/splits/{p0,p1}_*.csv`, `experiments/frozen_model_comparison.json` | Đã chứng minh leakage `P0 = 68.95%` vs `P1 = 0%`, `B0` giảm `0.4644 → 0.4464`. *(Tùy chọn mở rộng: `B1/B2` trên `P0` nếu muốn bổ sung sau).* |
| **G3 — B0 Baseline (TF-IDF + SVM)** | **ĐẠT (100%)** | `outputs/models/b0_tfidf_svm/{model.joblib,metrics.json,p0_val_predictions.csv,p1_test_predictions.csv}` | P1 Test: `Macro-F1 = 0.4464`, `Acc = 0.4486`, `ECE = 0.0300`. |
| **G4 — B1 Transformer (XLM-R)** | **ĐẠT (XLM-R)** | `outputs/models/b1_xlmr/{best/,metrics.json,*_probs.npy}` | P1 Test: `Macro-F1 = 0.7574`, `Acc = 0.7552`, `ECE = 0.0847`. *(Chọn XLM-R-base làm backbone B1 chính; `b1_phobert` để dạng tùy chọn).* |
| **G5 — B2 Evidence-Aware & Ablation** | **ĐẠT (100%)** | `outputs/models/b2_evidence/{model.joblib,ablation_report.json,temperature.json,p1_test_predictions.csv}`, `outputs/thesis_figures/fig03_b2_ablation.png` | P1 Test: **`Macro-F1 = 0.7906`**, `Acc = 0.7895`, `ECE = 0.0303` (`T = 1.7232`), đủ 4 chặng Ablation. |
| **G6 — Error Analysis (5 nhóm lỗi)** | **ĐẠT (100%)** | `experiments/error_analysis_b2/{error_analysis_sheet.csv,error_analysis_summary.json}`, `outputs/thesis_figures/fig05_error_analysis.png` | Đủ phiếu lỗi chi tiết theo ID cho `221/1.050` lỗi + 10 ca tiêu biểu trong `thesis_final_freeze_summary.md`. |
| **G7 — Ngoài miền (VietPS-Hallu) & Freeze** | **ĐẠT (100%)** | `data/external_vietps/postgenerate_gpt.csv`, `scripts/eval_external_vietps.py`, `experiments/external_vietps_report.json`, `experiments/freeze_manifest.json`, `experiments/thesis_final_freeze_summary.md`, `outputs/thesis_figures/fig01..05.png` | Đã tải đủ `3.717` cặp (`7.434` mẫu) và chạy RQ4 không tune ngưỡng: `B0 = 0.6693` (`n=7.434`), `B1 = 0.4203`, `B2 = 0.6011` (`n=40` CPU stratified, `Hallu Recall = 1.00`). Khóa `30` tệp bằng SHA-256. |
| **Sản phẩm Web & Thương mại (Mục 12.1–12.3)** | **ĐẠT (100%)** | `app/{config,pipeline,store,server}.py`, `app/static/`, `Dockerfile`, `docker-compose.yml`, `DEPLOY.md` | Đủ 5 màn hình: Soát tài liệu (Evidence Signals), Hàng loạt (Batch Evaluation + CM 3×3 + lọc lỗi), Giám sát & Duyệt, So sánh mô hình (Mục 12.3), Tích hợp API (API Key + Quota + RPM). |

---

## 2. Lưu ý duy nhất về phần cứng GPU
- Tại thời điểm đóng băng, `nvidia-smi` trên Windows vẫn báo `GPU0: 0000:01:00.0: GPU is lost. Reboot the system to recover this GPU` (tắt mở ứng dụng hoặc Fast Startup không reset PCIe — cần **Restart** đầy đủ Windows).
- Ngay sau khi Windows **Restart** khôi phục GPU0, chạy `.\start.ps1` sẽ tự động hiển thị `GPU · b2_evidence`, và có thể tùy chọn chạy lại `.\.venv\Scripts\python.exe scripts\eval_external_vietps.py --gpu-subset-n 1000` (mất ~2 phút trên GPU) nếu muốn mở rộng kích thước mẫu `n` của `B1/B2` trên `VietPS-Hallu` từ `40` lên `1.000`.
