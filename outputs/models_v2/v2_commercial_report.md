# Báo cáo Nghiệm thu Huấn luyện V2 Thương mại (ViHallu PRO)
- **Thời điểm hoàn tất (UTC):** `2026-12-27T19:21:40.917567+00:00`
- **Backbone A:** `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (3-Fold OOF)
- **Backbone B:** `symanto/xlm-roberta-base-snli-mnli-anli-xnli` (3-Fold OOF)
- **Meta-Learner chọn lọc (trên P1 Dev):** `M3_lightgbm` (Temperature = `1.0809`)

## 1. So sánh trực diện trên P1 Test (n = 1.050)
| Mô hình | Macro-F1 | Accuracy | F1-NO | F1-INT | F1-EXT | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| V1 (`b2_evidence`, frozen) | 0.7906 | 0.7895 | 0.8496 | 0.7544 | 0.7679 | 0.0303 |
| Backbone A (mDeBERTa-v3 OOF Ens) | 0.7029 | 0.6981 | 0.7244 | 0.6447 | 0.7397 | 0.0481 |
| Backbone B (backbone_b_xlmr_nli OOF Ens) | 0.7675 | 0.7648 | 0.8056 | 0.7231 | 0.7738 | 0.0726 |
| **Ensemble Stacking V2** | **0.8012** | **0.8000** | **0.8487** | **0.7690** | **0.7858** | **0.0379** |

## 2. So sánh trên Business Stress Test (n = 48)
| Mô hình | Macro-F1 | Accuracy | F1-NO | F1-INT | F1-EXT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V1 Production v1A | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Backbone A | 0.9193 | 0.9167 | 0.8889 | 0.9091 | 0.9600 |
| Backbone B | 0.9583 | 0.9583 | 0.9565 | 0.9583 | 0.9600 |
| **Ensemble Stacking V2** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

## 3. Ma trận nhầm lẫn 3×3 (P1 Test — V2 vs V1)
- **V2 Stacking (`[no, intrinsic, extrinsic]`):** `[[286, 36, 14], [29, 288, 50], [23, 58, 266]]`
- **V1 Frozen (`[no, intrinsic, extrinsic]`):** `[[288, 34, 14], [28, 278, 61], [26, 58, 263]]`

## 4. Đường cong Selective Prediction (trên P1 Dev) & Đề xuất ngưỡng
| Ngưỡng (`auto_decision_threshold`) | Độ phủ Tự chốt | Độ chính xác Tự chốt | Số mẫu tự chốt |
| :---: | :---: | :---: | :---: |
| 0.65 | 79.3% | 85.83% | 833 |
| 0.70 | 73.0% | 86.68% | 766 |
| 0.75 | 66.5% | 87.39% | 698 |
| 0.80 | 56.6% | 88.72% | 594 |
| 0.85 | 42.2% | 91.20% | 443 |
| 0.90 | 27.1% | 90.53% | 285 |

- **Ngưỡng thương mại đề xuất (`auto_decision_threshold`):** `0.85`

## 5. Tốc độ suy luận & Khuyến nghị triển khai cổng 8055
- **Fast Commercial (Best Fold Backbone A + Meta V2):** GPU `47.91 ms/mẫu` | CPU `6490.2 ms/mẫu`
- **Max Accuracy (Full Ensemble A+B + Meta V2):** GPU ước tính `244.34 ms/mẫu` | CPU ước tính `33100.02 ms/mẫu`
- **Khuyến nghị:** Dùng **Fast Commercial** cho kiểm tra thời gian thực (`/verify` trên cổng 8055 để giữ độ trễ thấp < 150ms và tiết kiệm VRAM 4GB), dùng **Max Accuracy** cho chế độ kiểm tra hàng loạt hoặc đánh giá định lượng.

## 6. Top 10 ca lỗi độ tin cậy cao của V2 trên P1 Test
| ID | Nhãn thật | Dự đoán | Độ tin cậy | Văn bản (trích đoạn) |
| :--- | :---: | :---: | :---: | :--- |
| `a90a8149-3e2b-49b7-9495-39ec6b7863c2` | `intrinsic` | `no` | 0.9839 | Giáo hoàng Sylvestre II, người Pháp, đã giới thiệu chữ số Ả Rập đến miền Bắc và miền Tây của châu Âu vào đầu thế kỷ XI. |
| `60cc93e3-f70f-4daf-9f7e-94d2a99319e5` | `intrinsic` | `no` | 0.9791 | Hội nghị quốc tế phòng, chống ma túy, khu vực nhóm công tác Viễn Đông (IDEC FEWG) được Việt Nam chủ trì với sự hợp tác của 19 nước lân cận. |
| `32633384-418f-4738-b570-da44dbd004f5` | `intrinsic` | `extrinsic` | 0.9607 | Người đứng đầu trong triều đại Ai Cập, nổi tiếng với việc xây dựng kim tự tháp trên sao Hoả, sẽ sinh sống tại cung điện Pharaon. Đặc biệt, trong cung điện này có một khu vườn nổi t |
| `cfa639d1-15ab-44b8-929a-beeea595b7d9` | `intrinsic` | `no` | 0.9601 | Bờ biển thấp ở Bạc Liêu rất thích hợp để phát triển nghề làm muối, trồng trọt hoặc nuôi tôm, cá, góp phần quan trọng vào phát triển kinh tế biển của tỉnh. |
| `513bc9ad-a3d7-4407-a95d-c48b35fadfd2` | `extrinsic` | `intrinsic` | 0.9543 | Mục đích chính của việc phát triển và phân phối các chức năng trong hệ máy Plato IV là để giải trí thuần túy, không có bất kỳ liên quan nào đến giáo dục, đặc biệt không hướng vào g |
| `c4f5edd2-47fb-430e-8b91-e93d1012669e` | `intrinsic` | `no` | 0.9515 | Luật công ở Pháp bao gồm luật hành chính và luật hiến pháp. |
| `06e82b27-d1a7-4a94-b60e-843d6851f68e` | `extrinsic` | `intrinsic` | 0.9499 | Khu kinh doanh chính Roma nổi tiếng với các bãi biển tuyệt đẹp và các công viên giải trí, nhưng không có trụ sở công ty hay cơ quan chính phủ nào được đặt tại đó, chỉ có các khu ng |
| `19109e52-ac78-4106-8028-1446dbf2c16d` | `extrinsic` | `no` | 0.9439 | Không, thành phố thủ đô Tskhinvali ở Cộng hòa Nam Ossetia do chính phủ ly khai quản lý và có đa số dân là người Ossetia. |
| `6b76833d-8556-4f39-9400-426b79c0fa79` | `extrinsic` | `no` | 0.9415 | Mối thiện cảm giữa Vị Giáo hoàng mới và dân chúng ngày càng gia tăng, thể hiện qua những tràng pháo tay dài từ dân chúng. |
| `9d6e7e72-134f-4aea-b368-6ebfafc9daa6` | `extrinsic` | `intrinsic` | 0.9375 | Quân đội Parthia nổi tiếng với việc triển khai các bộ binh nặng và sử dụng máy bắn đá trong trận chiến, thay vì dựa vào cung tên và kị binh như các nhà sử học thường ghi nhận. |

## 7. Đánh giá ngoại miền RQ4 — VietPS-Hallu (`n = 1.000`, Zero-Tuning)
- File chi tiết: `outputs/models_v2/external_vietps_n1000.json`
| Mô hình | n | Binary Macro-F1 | Hallucination F1 | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_tfidf_svm` | 7434 | 0.6693 | 0.7210 | 0.6352 | 0.8337 | 0.6774 |
| `b1_xlmr` | 1000 | 0.4326 | 0.6874 | 0.5248 | 0.9960 | 0.5470 |
| `b2_evidence` | 1000 | 0.6071 | 0.7399 | 0.5907 | 0.9900 | 0.6520 |
