# ViHallu Enterprise v2.0 — Python B2B SDK

SDK Python chuẩn Contract-First khớp 100% với `contracts/schemas.py`, không phụ thuộc thư viện nặng (chỉ dùng Python stdlib), hỗ trợ đầy đủ timeout, retry và 2 chế độ an toàn `FAIL_OPEN` / `FAIL_CLOSED`.

## Cài đặt nội bộ

```bash
pip install -e .
```

## Sử dụng nhanh

```python
from vihallu_sdk import ViHalluClient, FailMode, PolicyConfig, PolicyPreset

client = ViHalluClient(
    base_url="http://127.0.0.1:8000",
    api_key="vh_live_your_key",
    fail_mode=FailMode.FAIL_OPEN,
    timeout=3.0,
    max_retries=2,
)

result = client.verify(
    context="Lãi suất ưu đãi 12 tháng đầu là 8,2%/năm.",
    prompt="Lãi suất năm đầu là bao nhiêu?",
    response="Lãi suất ưu đãi 12 tháng đầu là 6,5%/năm.",
    policy=PolicyConfig(preset=PolicyPreset.STRICT, tau_intrinsic=0.30, tau_extrinsic=0.40),
)
print(result.verdict, result.overall_label)
```

## Chạy Unit Test

```bash
python -m unittest discover -s tests -v
```
