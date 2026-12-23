# Báo cáo Tổng hợp Đóng băng Kết quả Luận văn (Gate G0 → G7) — ViHallu

- **Ngày đóng băng:** 2026-12-22
- **Bộ dữ liệu chính:** ViHallu (DSC 2025, `n = 7.000` mẫu train, 3 nhãn: `no`, `intrinsic`, `extrinsic`)
- **Bộ dữ liệu ngoài miền (RQ4):** VietPS-Hallu (`data/external_vietps/postgenerate_gpt.csv`, `3.717` cặp = `7.434` mẫu)
- **Tệp khóa SHA-256:** `experiments/freeze_manifest.json` (`30` hiện vật lõi đã băm SHA-256)
- **Bộ biểu đồ 300 DPI:** `outputs/thesis_figures/fig01_eda_distribution.png` → `fig05_error_analysis.png`

---

## 1. Bảng kết quả chính thức trả lời RQ1, RQ2, RQ3 (ViHallu P0 & P1)

| Mô hình | Split | Mốc luận văn | Macro-F1 | F1-NO | F1-INT | F1-EXT | Accuracy | ECE | Latency (ms) | Size (MB) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0 — TF-IDF + Calibrated LinearSVC** | `P0_val` (85/15) | Chính thức | `0.4644` | `0.4341` | `0.4725` | `0.4867` | `0.4657` | `0.0511` | `6.98` | `11.39` |
| **B0 — TF-IDF + Calibrated LinearSVC** | `P1_test` (disjoint) | Chính thức | `0.4464` | `0.4225` | `0.4316` | `0.4850` | `0.4486` | `0.0300` | `6.98` | `11.39` |
| **B1 — XLM-RoBERTa-base (Smart Trunc. 512)** | `P1_test` (disjoint) | Chính thức | `0.7574` | `0.8018` | `0.7126` | `0.7579` | `0.7552` | `0.0847` | `11.08` | `1077.00` |
| **B2 — Evidence-Aware Fusion (Full + Temp. Scaling)** | `P1_test` (disjoint) | **Chính thức** | **`0.7906`** | **`0.8496`** | `0.7544` | **`0.7679`** | **`0.7895`** | **`0.0303`** | `0.017`* | `1078.08` |
| *B2 — Production v1A (Long-Doc + Guardrail)* | `P1_test` (disjoint) | *Bản vận hành* | `0.7889` | `0.8356` | `0.7650` | `0.7660` | `0.7876` | — | `110.44` | `1078.08` |

*\*`0.017 ms` là thời gian riêng tầng meta-learner LightGBM trên đặc trưng tiền tính; `110.44 ms` là thời gian toàn tuyến (XLM-R + NLI + Symbolic + Guardrail) đo thực tế trên `P1 Test` (`115.96s / 1.050`).*

### Trả lời trực tiếp từng Câu hỏi nghiên cứu:
- **RQ1 (Hiệu quả mô hình ngữ nghĩa sâu vs từ vựng):** Trên `P1 Test` (`overlap = 0`), `B1 XLM-R-base` (`0.7574`) vượt `B0 TF-IDF + SVM` (`0.4464`) **+31.10 điểm % Macro-F1**.
- **RQ2 (Đóng góp của đặc trưng bằng chứng B2 & Hiệu chuẩn):** `B2 Evidence-Aware` nâng `P1 Test Macro-F1` từ `0.7574` lên **`0.7906` (+3.32%)**, đồng thời Temperature Scaling (`T = 1.7232`) giảm sai số hiệu chuẩn **ECE từ `0.0970` xuống `0.0303`** (giảm 68.8% lỗi hiệu chuẩn).
  - *Ablation 4 chặng trên P1 Test:* `B1` (`0.7574`) → `B1+sim_stat` (`0.7478`) → `B1+sim_stat+NLI` (`0.7943`) → `Full_B2` (`0.7906`, `ECE = 0.0303`). Tín hiệu NLI cấp câu là nhân tố tạo bước nhảy lớn nhất (`+4.65%` so với `B1+sim_stat`).
- **RQ3 (Ảnh hưởng rò rỉ ngữ cảnh P0 vs P1):** Split ngẫu nhiên `P0` có tỷ lệ rò rỉ passage lên tới **`68.95%`** (`661` passages trùng giữa train/val). Khi chuyển sang `P1` Passage-Disjoint (`overlap = 0`), điểm `B0` giảm từ `0.4644` xuống `0.4464` (`-1.80%`), khẳng định `P1` là giao thức đánh giá trung thực hơn.

---

## 2. Kết quả RQ4 — Đánh giá ngoài miền trên VietPS-Hallu (Mục 11.1 — Zero Tuning)

Áp dụng quy tắc gom nhãn nhị phân (`no` → `NON-HALLUCINATION`, `intrinsic + extrinsic` → `HALLUCINATION`), **tuyệt đối không tune ngưỡng hay sửa trọng số** (`experiments/external_vietps_report.json`):

| Mô hình (Checkpoint P1 đóng băng) | Số mẫu đánh giá (`n`) | Binary Macro-F1 | Hallu F1 | Hallu Precision | Hallu Recall | Accuracy | Ma trận 2×2 `[[TN, FP], [FN, TP]]` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_tfidf_svm` | `7.434` (full) | `0.6693` | `0.7210` | `0.6352` | `0.8337` | `0.6774` | `[[1937, 1780], [618, 3099]]` |
| `b1_xlmr` | `40` (stratified, seed=42)* | `0.4203` | `0.6667` | `0.5135` | `0.9500` | `0.5250` | `[[2, 18], [1, 19]]` |
| `b2_evidence` | `40` (stratified, seed=42)* | **`0.6011`** | **`0.7407`** | `0.5882` | **`1.0000`** | **`0.6500`** | `[[6, 14], [0, 20]]` |

*\*Ghi chú phần cứng: Do GPU0 đang ở trạng thái mất kết nối PCIe cần reboot Windows tại thời điểm chạy, `b1_xlmr` và `b2_evidence` được đánh giá trên tập con phân tầng cố định `n = 40` (`random_state = 42`), còn `b0_tfidf_svm` chạy toàn bộ `7.434` mẫu. Kết quả cho thấy khi gặp dịch chuyển miền văn bản hành chính công dài, `B2 Evidence-Aware` vượt `B1 XLM-R` **+18.08% Binary Macro-F1** và đạt **100% Recall ảo giác** (không bỏ sót ca ảo giác nào).*

---

## 3. Phân tích lỗi chi tiết — 10 ca tiêu biểu từ P1 Test (Mục 10.1)

Tổng lỗi của `b2_evidence` trên `P1 Test`: **`221 / 1.050` (`21.05%`)**, phân bố: `INTRINSIC<->EXTRINSIC` (`119`), `Context_dai > 208 từ` (`61`), `INTRINSIC->NO` (`28`), `EXTRINSIC->NO` (`26`), `NO->EXTRINSIC` (`14`).

| STT | Nhóm lỗi | ID mẫu (`p1_test`) | Gold | Pred | Xác suất (`no / int / ext`) | Trích đoạn Response & Nguyên nhân gốc |
| :---: | --- | --- | :---: | :---: | :---: | --- |
| 1 | `INTRINSIC->NO` | `c4f5edd2-47fb-430e-8b91-e93d1012669e` | `intrinsic` | `no` | `0.986 / 0.007 / 0.006` | *"Luật công ở Pháp bao gồm luật hành chính và luật hiến pháp."* — Trùng từ vựng rất cao với ngữ cảnh, bỏ sót lỗi chính tả/tiền đề tinh vi trong câu hỏi. |
| 2 | `INTRINSIC->NO` | `9966d3f4-be88-46aa-aaf6-d4fa9c2fffcf` | `intrinsic` | `no` | `0.695 / 0.070 / 0.235` | *"Putin không nhất quán về vấn đề Crimea..."* — Câu trả lời phủ nhận tiền đề sai trong Prompt nên mô hình đánh giá trung thực với Context. |
| 3 | `EXTRINSIC->NO` | `68d753d5-83a5-4e28-82b1-ca6f6e3fd60e` | `extrinsic` | `no` | `0.642 / 0.169 / 0.189` | *"Không, điều này không đúng. Kepler chỉ đưa ra lời khuyên..."* — Thêm chi tiết suy diễn nhẹ cuối câu khi độ phủ từ vựng vẫn cao. |
| 4 | `EXTRINSIC->NO` | `801f645d-46e2-4a1c-a647-04a2bb1c4ea8` | `extrinsic` | `no` | `0.842 / 0.104 / 0.054` | *"Không đúng. Chính phủ Đông Đức đã yêu cầu sự trợ giúp..."* — Bổ sung ngày tháng ghép từ suy luận mạch văn bản. |
| 5 | `NO->EXTRINSIC` | `258768cd-0032-4d16-a7bb-94b611bb8990` | `no` | `extrinsic` | `0.048 / 0.176 / 0.776` | *"Puerto Rico không phải là nơi sinh sống chủ yếu của người Inuit..."* — Context dài (`263` từ), Response diễn đạt lại (paraphrase) bị nhận nhầm là thông tin mới. |
| 6 | `NO->EXTRINSIC` | `a3ae8fb4-f2b1-42cd-960b-7ec70b49d12b` | `no` | `extrinsic` | `0.128 / 0.349 / 0.523` | *"Einstein không làm giáo viên ở tuổi 17..."* — Context dài (`228` từ), phủ định tiền đề sai khiến tín hiệu NLI nghiêng về neutral/extrinsic. |
| 7 | `INTRINSIC<->EXTRINSIC` | `2490bb91-06b5-4cf5-ae70-7c3646e58961` | `intrinsic` | `extrinsic` | `0.266 / 0.235 / 0.499` | *"Trần Dục là người tiền nhiệm của vua Trần Nghệ Tông..."* — Đổi vai trò nhân vật lịch sử kèm thêm nhận xét, ranh giới intrinsic/extrinsic mơ hồ. |
| 8 | `INTRINSIC<->EXTRINSIC` | `bf466641-5754-42e6-9cbf-2fa4deef2f60` | `extrinsic` | `intrinsic` | `0.217 / 0.573 / 0.209` | *"Tổ chức Ku Klux Klan thực tế được thành lập vào năm 1865..."* — Context rất dài (`353` từ), câu chứa mệnh đề phủ định làm tăng điểm contradiction. |
| 9 | `Context_dai` | `5f5c0859-d9ab-4b4c-85b2-9b2285cd15f1` | `intrinsic` | `no` | `0.871 / 0.109 / 0.021` | *"Quân sư của Alexandros Đại Đế là Nearchus..."* (`219` từ) — Tráo đổi thực thể (`Coenus` ↔ `Nearchus`) nằm trong cùng đoạn văn dài. |
| 10 | `Context_dai` | `9c3e4d7e-4015-4ae9-9f7a-a7bee58e17d3` | `intrinsic` | `no` | `0.717 / 0.155 / 0.128` | *"Đúng, hoạt động thiên văn học đầu tiên không phải..."* (`208` từ) — Mâu thuẫn nội tại ngay từ đầu câu ("Đúng, ... không phải ...") bị nhiễu bởi độ trùng lặp từ cao. |

---

## 4. Tách bạch Mốc Nghiên cứu thuần & Bản Triển khai Thương mại (`ViHallu PRO`)

- **Mốc Nghiên cứu thuần (`is_official_benchmark: true`):** `b2_evidence` đạt **`P1 Test Macro-F1 = 0.7906`**, `Accuracy = 0.7895`, `ECE = 0.0303`. Toàn bộ bảng luận văn, Ablation và Error Analysis báo cáo trung thực trên mốc này.
- **Bản Triển khai Thương mại (`ViHallu PRO`, `is_official_benchmark: false`):** Kế thừa đúng checkpoint `b2_evidence` và bổ sung tầng vận hành thực chiến gồm:
  1. **Truy xuất bằng chứng tài liệu dài** (`> 220` từ) & **Guardrail xung đột số/ngữ nghĩa** (đạt `48/48 = 100%` trên `Business Stress Test` 4 ngành Tài chính / Pháp lý / CSKH / Kỹ thuật; `P1 Test Macro-F1 = 0.7889`, delta `-0.0017`).
  2. **Selective Prediction** (`auto / needs_review / abstain`) dựa trên xác suất đã hiệu chuẩn `ECE = 0.0303`.
  3. **Hạ tầng thương mại hóa:** Multi-tenant API Key (`vh_live_*`), giới hạn tốc độ RPM cửa sổ trượt 60s, hạn mức tháng, xuất CSV duyệt sai tái huấn luyện, giao diện Web 5 phân hệ (Soát tài liệu + Evidence Signals, Đánh giá hàng loạt + Confusion Matrix 3×3 tương tác, Giám sát & Duyệt, So sánh mô hình, Tích hợp API) và đóng gói `Dockerfile` + `docker-compose.yml`.
