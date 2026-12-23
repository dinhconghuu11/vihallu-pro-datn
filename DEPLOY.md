# Hướng dẫn Triển khai & Vận hành VeriGround

VeriGround chạy gọn trên **1 cổng duy nhất (`8055`)**, phục vụ đồng thời giao diện Web nội bộ và API thương mại (`/verify`, `/verify/batch`, `/api-keys`, `/export/retrain-csv`).

---

## 1. Chạy cục bộ trên Windows (Local)

Mở PowerShell tại thư mục gốc `C:\DATN CGIANG` và chạy 1 lệnh duy nhất:

```powershell
.\start.ps1
```

- Truy cập giao diện & API: `http://127.0.0.1:8055`
- Kiểm tra sức khỏe hệ thống: `GET http://127.0.0.1:8055/health`
- Tùy chọn bật chế độ bắt buộc API Key khi chạy local:

```powershell
$env:VERIGROUND_REQUIRE_API_KEY = "true"
.\start.ps1
```

---

## 2. Triển khai bằng Docker (GPU / CPU)

Image Docker không đóng gói sẵn thư mục `outputs/models/` và `data/` để giữ dung lượng gọn và dễ nâng cấp trọng số mô hình qua volume mount.

### 2.1. Chạy có GPU NVIDIA (khuyến nghị)
Yêu cầu máy chủ đã cài Docker + `nvidia-container-toolkit`:

```bash
docker compose up -d --build
```

### 2.2. Chạy thuần CPU (không có GPU)
1. Trong `docker-compose.yml`, đổi `DEVICE: "cpu"` và tạm chú thích (`#`) khối `deploy.resources.reservations.devices`.
2. Khởi chạy:

```bash
docker compose up -d --build
```

Xem log vận hành:

```bash
docker compose logs -f veriground
```

---

## 3. Bật chế độ bắt buộc API Key trên Production

1. Trong `docker-compose.yml` (hoặc biến môi trường máy chủ), đặt:
   ```yaml
   VERIGROUND_REQUIRE_API_KEY: "true"
   ```
   (Hoặc cấu hình `"REQUIRE_API_KEY": true` trong `settings.json`).
2. Khởi động lại container/server:
   ```bash
   docker compose up -d
   ```
3. Mở giao diện `http://<host>:8055` → bấm **Tích hợp API** ở góc phải thanh điều hướng để tạo khóa theo khách hàng (`POST /api-keys`), thiết lập hạn mức tháng (`monthly_quota`) và giới hạn tốc độ (`rate_limit_rpm`).
4. Khách hàng gửi header `X-API-Key: vh_live_...` khi gọi `POST /verify` hoặc `POST /verify/batch`. Phản hồi sẽ tự động trả kèm các header giám sát:
   - `X-RateLimit-Limit`, `X-RateLimit-Remaining`
   - `X-Quota-Limit`, `X-Quota-Remaining`

---

## 4. Quy trình xuất dữ liệu duyệt sai để tái huấn luyện (Retrain v2)

Trong quá trình vận hành, đội ngũ duyệt nội dung đánh dấu **Đúng / Sai** (và có thể chọn `corrected_label`) ngay tại tab **Giám sát & Duyệt**:

1. Bấm nút **Xuất CSV huấn luyện** trên thanh lọc của tab **Giám sát & Duyệt**, hoặc gọi trực tiếp:
   - Chỉ lấy các mẫu mô hình dự đoán sai:
     ```bash
     curl -o veriground_retrain_feedback.csv "http://127.0.0.1:8055/export/retrain-csv?scope=incorrect"
     ```
   - Lấy toàn bộ mẫu đã duyệt:
     ```bash
     curl -o veriground_all_reviewed.csv "http://127.0.0.1:8055/export/retrain-csv?scope=all_reviewed"
     ```
2. Tệp CSV xuất ra ở chuẩn UTF-8 BOM gồm các cột:
   `check_id,context,prompt,response,predicted_label,confidence,decision,feedback,corrected_label,created_at`
3. Gộp các mẫu đã gán `corrected_label` vào tập `P1 Train` (tuyệt đối giữ nguyên tập `P1 Dev` và `P1 Test` để đánh giá công bằng) rồi chạy lại quy trình huấn luyện đợt v2.
