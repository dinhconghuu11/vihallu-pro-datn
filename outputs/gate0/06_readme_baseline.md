# Gate 0 — Báo cáo Chạy Tái Lập Baseline B0 (TF-IDF + Calibrated LinearSVC)

- **Nguồn chuẩn gốc (không chỉnh sửa):** `reference/DSC_2025` (`https://github.com/CherryNhu/DSC_2025`)
- **Dữ liệu:** `data/raw/vihallu-train.csv` (7000 mẫu), `data/raw/vihallu-public-test.csv` (1000 mẫu)
- **Kiến trúc B0:** `FeatureUnion(TF-IDF word 1-2, TF-IDF char 3-5)` + `CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), method="sigmoid", cv=5)`
- **Thiết bị chạy:** Thuần CPU (không sử dụng GPU/CUDA).

## Kết quả đo thực tế

| Giao thức chia tập | Tập đánh giá | Macro-F1 | Accuracy | F1 (no) | F1 (intrinsic) | F1 (extrinsic) | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P0** (Random Stratified 85/15) | Val (1050) | **0.4644** | 0.4657 | 0.4341 | 0.4725 | 0.4867 | 0.0511 |
| **P1** (Passage-Disjoint 70/15/15, overlap=0) | Dev (1050) | **0.4601** | 0.4610 | 0.4368 | 0.4436 | 0.5000 | 0.0459 |
| **P1** (Passage-Disjoint 70/15/15, overlap=0) | Test (1050) | **0.4464** | 0.4486 | 0.4225 | 0.4316 | 0.4850 | 0.0300 |

- **Độ trễ suy luận CPU:** `6.976 ms/mẫu`
- **Kích thước checkpoint:** `11.388 MB` (`outputs/models/b0_tfidf_svm/model.joblib`)
- **Tệp nộp bài mẫu:** `outputs/gate0/05_submission_tfidf.csv` (1000 dòng dự đoán)
