"""Overnight Commercial V2 Training Pipeline for ViHallu (RTX 3050 4GB VRAM, Windows).

Executes 5 sequential, VRAM-safe steps without overwriting any legacy checkpoints:
  Step 1: Prepare P1 Train Hard-Negative augmentation (~1,000 samples, zero Dev/Test leakage)
          and 48-sample out-of-domain Business Stress Test (`data/business_stress_test.csv`).
  Step 2: Fine-tune `b1_mdeberta_v2` (from local HF cached mDeBERTa-v3-base NLI checkpoint)
          with BF16, gradient checkpointing, Adafactor, and automatic OOM fallback.
  Step 3: Fine-tune `b1_phobert_v2` (`vinai/phobert-base-v2`, consistent `pyvi` segmentation
          when available) with graceful error/OOM fallback.
  Step 4: Train 2-stage & 1-stage `b2_v2_commercial` meta-fusion using 5-fold GroupKFold
          by `context_hash` strictly on `P1 Dev`, plus Temperature Scaling & threshold tuning.
  Step 5: Evaluate `b2_evidence`, `b1_mdeberta_v2`, `b1_phobert_v2`, and `b2_v2_commercial`
          side-by-side on `P1 Test (n=1,050)` and `business_stress_test.csv (n=48)`, and
          export `experiments/overnight_v2_report.md` + `experiments/overnight_v2_report.json`.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import inspect
import json
import logging
import math
import os
import random
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.pipeline import (  # noqa: E402
    LABELS,
    apply_temperature_scaling,
    compat_prepare_for_model,
    extract_similarity_and_nli_features,
    extract_symbolic_signals,
    safe_parse_number,
)
from src.data.dataset import load_split_dataframes  # noqa: E402
from src.data.preprocess import ID2LABEL, LABEL2ID, compute_context_hash  # noqa: E402
from src.evaluation.metrics import compute_classification_metrics  # noqa: E402
from src.features.entities import EntityFeatureExtractor  # noqa: E402
from src.features.nli import NLISignalExtractor  # noqa: E402
from src.features.similarity import SimilarityFeatureExtractor  # noqa: E402

LOG_PATH = ROOT_DIR / "outputs" / "logs" / "overnight_v2.log"
SPLITS_DIR = ROOT_DIR / "data" / "splits"
AUG_TRAIN_PATH = ROOT_DIR / "data" / "p1_train_v2_augmented.csv"
STRESS_TEST_PATH = ROOT_DIR / "data" / "business_stress_test.csv"

MDEBERTA_OUT_DIR = ROOT_DIR / "outputs" / "models" / "b1_mdeberta_v2"
PHOBERT_OUT_DIR = ROOT_DIR / "outputs" / "models" / "b1_phobert_v2"
B2_V2_OUT_DIR = ROOT_DIR / "outputs" / "models" / "b2_v2_commercial"
LEGACY_B1_XLMR_DIR = ROOT_DIR / "outputs" / "models" / "b1_xlmr"
LEGACY_B2_DIR = ROOT_DIR / "outputs" / "models" / "b2_evidence"

REPORT_MD_PATH = ROOT_DIR / "experiments" / "overnight_v2_report.md"
REPORT_JSON_PATH = ROOT_DIR / "experiments" / "overnight_v2_report.json"

SEED = 42


def setup_logger() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("overnight_v2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_gpu(logger: logging.Logger | None = None, tag: str = "") -> float:
    """Free GPU cache and return peak allocated VRAM in MB before reset."""
    peak_mb = 0.0
    if torch.cuda.is_available():
        try:
            peak_mb = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        except Exception:
            peak_mb = 0.0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats(0)
    if logger and tag:
        logger.info("[GPU Cleanup] %s | peak_vram_mb=%.1f MB", tag, peak_mb)
    return peak_mb


def is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or type(exc).__name__ == "OutOfMemoryError"
    )


def maybe_pyvi_tokenize(text: str, use_pyvi: bool) -> str:
    if not use_pyvi:
        return text
    from pyvi import ViTokenizer

    return ViTokenizer.tokenize(text or "")


def smart_encode_sample(
    tokenizer: Any,
    context: str,
    prompt: str,
    response: str,
    *,
    max_length: int,
    min_context_tokens: int,
    use_pyvi: bool = False,
) -> dict[str, list[int]]:
    """Smart Truncation keeping Prompt+Response intact and trimming only tail of Context."""
    p_txt = maybe_pyvi_tokenize((prompt or "").strip(), use_pyvi)
    r_txt = maybe_pyvi_tokenize((response or "").strip(), use_pyvi)
    c_txt = maybe_pyvi_tokenize((context or "").strip(), use_pyvi)

    pr_text = f"PRM: {p_txt} \nRSP: {r_txt}"
    ctx_text = f"CTX: {c_txt}"

    pr_ids = list(tokenizer.encode(pr_text, add_special_tokens=False))
    ctx_ids = list(tokenizer.encode(ctx_text, add_special_tokens=False))

    num_special_fn = getattr(tokenizer, "num_special_tokens_to_add", None)
    num_special = int(num_special_fn(pair=True)) if callable(num_special_fn) else 4
    budget = max(16, int(max_length) - num_special)

    max_pr = max(32, budget - int(min_context_tokens))
    if len(pr_ids) > max_pr:
        pr_ids = pr_ids[:max_pr]

    rem_ctx = max(0, budget - len(pr_ids))
    if len(ctx_ids) > rem_ctx:
        ctx_ids = ctx_ids[:rem_ctx]

    return compat_prepare_for_model(
        tokenizer,
        pr_ids,
        ctx_ids,
        truncation=False,
        max_length=max_length,
        return_attention_mask=True,
    )


class OvernightDataset(torch.utils.data.Dataset):
    """Pre-tokenized or on-the-fly Smart Truncation dataset safe for num_workers=0."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: Any,
        *,
        max_length: int,
        min_context_tokens: int,
        include_labels: bool = True,
        use_pyvi: bool = False,
    ) -> None:
        self.contexts = df["context"].fillna("").astype(str).tolist()
        self.prompts = df["prompt"].fillna("").astype(str).tolist()
        self.responses = df["response"].fillna("").astype(str).tolist()
        self.labels = (
            [LABEL2ID[str(x).strip().lower()] for x in df["label"].tolist()]
            if include_labels and "label" in df.columns
            else None
        )
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.min_context_tokens = min_context_tokens
        self.use_pyvi = use_pyvi

    def __len__(self) -> int:
        return len(self.contexts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = smart_encode_sample(
            self.tokenizer,
            self.contexts[idx],
            self.prompts[idx],
            self.responses[idx],
            max_length=self.max_length,
            min_context_tokens=self.min_context_tokens,
            use_pyvi=self.use_pyvi,
        )
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


# ===========================================================================
# STEP 1: Hard-Negative Augmentation (P1 Train ONLY) + Business Stress Test
# ===========================================================================

_NUM_TOKEN_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w.])")

_POLARITY_SWAPS: tuple[tuple[str, str], ...] = (
    ("miễn phí", "tính phí"),
    ("tính phí", "miễn phí"),
    ("không thu phí", "thu phí bắt buộc"),
    ("thu phí", "miễn phí hoàn toàn"),
    ("không được phép", "được phép"),
    ("được phép", "không được phép"),
    ("không được", "được"),
    ("không thể", "có thể"),
    ("có thể", "không thể"),
    ("không có", "có đầy đủ"),
    ("tối đa", "tối thiểu"),
    ("tối thiểu", "tối đa"),
    ("tăng trưởng", "suy giảm"),
    ("tăng lên", "giảm xuống"),
    ("giảm xuống", "tăng lên"),
    ("tăng", "giảm"),
    ("giảm", "tăng"),
    ("trước khi", "sau khi"),
    ("sau khi", "trước khi"),
    ("bắt buộc", "không bắt buộc"),
    ("nghiêm cấm", "cho phép"),
    ("chấp thuận", "từ chối"),
    ("từ chối", "chấp thuận"),
    ("đầu tiên", "cuối cùng"),
    ("lớn nhất", "nhỏ nhất"),
    ("nhỏ nhất", "lớn nhất"),
    ("cao nhất", "thấp nhất"),
    ("thấp nhất", "cao nhất"),
    ("duy nhất", "không phải duy nhất"),
    ("hoàn toàn", "chỉ một phần nhỏ"),
)

_EXTRINSIC_ADDONS: tuple[str, ...] = (
    " Ngoài ra, báo cáo bổ sung năm 2027 xác nhận kế hoạch mở rộng sang thị trường Bắc Âu với ngân sách 45 triệu USD.",
    " Bên cạnh đó, tổ chức kiểm định quốc tế Veritas Global cũng cấp chứng nhận hạng Kim Cương cho đơn vị này.",
    " Đồng thời, chương trình còn tặng kèm gói bảo hiểm mở rộng trị giá 12.000.000 VNĐ cho khách hàng đăng ký sớm.",
    " Theo phụ lục nội bộ số 99/QĐ-BT, quy định này sẽ tự động hết hiệu lực vào ngày 31/12/2028.",
    " Hơn nữa, một khảo sát của Viện Nghiên cứu Thái Bình Dương chỉ ra mức độ hài lòng đạt 97,4% trong năm vừa qua.",
    " Thêm vào đó, trụ sở điều hành khu vực đã được chuyển về đặc khu kinh tế mới tại thành phố cảng Hải Phòng.",
    " Ngoài ra, hội đồng quản trị cũng phê duyệt khoản thưởng đặc biệt 15% cho toàn bộ nhân sự tham gia dự án.",
    " Bên cạnh đó, hệ thống còn tích hợp thêm mô-đun dự báo thời tiết vệ tinh do đối tác Nhật Bản phát triển.",
    " Đồng thời, người tham gia sẽ nhận được ưu đãi giảm 30% phí dịch vụ thường niên trong 3 năm liên tiếp.",
    " Ngoài thông tin trên, tài liệu lưu trữ tại thư viện quốc gia còn ghi nhận thêm 4 đợt cải tổ lớn vào thập niên sau.",
    " Bên cạnh đó, chính sách mới cho phép chuyển nhượng toàn bộ quyền lợi này cho bên thứ ba mà không cần thông báo.",
    " Thêm vào đó, chi phí vận hành hằng năm được tài trợ 100% bởi Quỹ Phát triển Bền vững Đông Nam Á.",
    " Ngoài ra, giải thưởng Sáng tạo Châu Á cũng đã vinh danh công trình này ở hạng mục đặc biệt dành cho chuyên gia trẻ.",
    " Đồng thời, phiên bản nâng cấp dự kiến bổ sung kết nối lượng tử và hỗ trợ 18 ngôn ngữ bản địa khác nhau.",
    " Bên cạnh đó, cơ quan thanh tra liên ngành đã ban hành mức phạt bổ sung 250 triệu đồng nếu chậm trễ quá 48 giờ.",
    " Ngoài ra, sự kiện còn được phát sóng trực tiếp trên 14 kênh truyền hình quốc tế với hơn 2 triệu lượt xem.",
    " Thêm vào đó, đơn vị cung cấp cam kết đổi thiết bị mới trong vòng 2 giờ kèm máy dự phòng miễn phí tận nhà.",
    " Bên cạnh đó, điều khoản mở rộng cho phép khách hàng rút toàn bộ vốn bất kỳ lúc nào mà vẫn giữ nguyên lãi suất ưu đãi.",
    " Đồng thời, các chuyên gia từ Đại học Zurich đã công bố thêm một nghiên cứu độc lập bác bỏ giả thuyết cũ.",
    " Ngoài ra, tuyến vận tải chuyên biệt kết nối trực tiếp hai trung tâm logistics đã đi vào khai thác từ quý IV.",
)


def _format_perturbed_number(raw_num: str, val: float, rng: random.Random) -> str | None:
    """Perturb a valid number by ±10%..50% while preserving Vietnamese decimal/integer formatting."""
    if val == 0:
        return None
    # Pick factor in [0.55, 0.88] U [1.15, 1.48] so change is noticeable and realistic
    if rng.random() < 0.5:
        factor = rng.uniform(0.55, 0.85)
    else:
        factor = rng.uniform(1.18, 1.48)

    # For 4-digit years (1800..2030), shift by ±2..15 years instead of percentage
    is_int_plain = "." not in raw_num and "," not in raw_num
    if is_int_plain and 1500 <= val <= 2035:
        delta = rng.choice([-12, -8, -5, -3, 3, 5, 8, 11])
        new_int = int(val) + delta
        if new_int == int(val) or new_int <= 0:
            return None
        return str(new_int)

    new_val = val * factor
    if math.isclose(new_val, val, rel_tol=0.05):
        return None

    if is_int_plain:
        new_int = max(1, int(round(new_val)))
        if new_int == int(val):
            new_int = int(val) + rng.choice([2, 3, 5])
        return str(new_int)

    if "," in raw_num and "." not in raw_num:
        dec_digits = len(raw_num.split(",", 1)[1])
        formatted = f"{new_val:.{dec_digits}f}".replace(".", ",")
        return formatted if formatted != raw_num else None

    if "." in raw_num and "," not in raw_num:
        if re.match(r"^\d{1,3}(?:\.\d{3})+$", raw_num):
            new_int = max(1000, int(round(new_val / 100.0) * 100))
            formatted = f"{new_int:,}".replace(",", ".")
            return formatted if formatted != raw_num else None
        dec_digits = len(raw_num.split(".", 1)[1])
        formatted = f"{new_val:.{dec_digits}f}"
        return formatted if formatted != raw_num else None

    return None


def _mutate_number_intrinsic(response: str, rng: random.Random) -> str | None:
    """Perturb one valid number in response (skipping multi-dot tokens like 10.6.1)."""
    matches = list(_NUM_TOKEN_RE.finditer(response))
    if not matches:
        return None
    rng.shuffle(matches)
    for m in matches:
        raw = m.group(1)
        # Skip if adjacent to another dot (version string like 10.6.1)
        s, e = m.span(1)
        if (s > 0 and response[s - 1] == ".") or (e < len(response) and response[e] == "."):
            continue
        val = safe_parse_number(raw, prefer_decimal=True)
        if val is None or val <= 0:
            continue
        new_str = _format_perturbed_number(raw, val, rng)
        if new_str and new_str != raw:
            return response[:s] + new_str + response[e:]
    return None


def _mutate_polarity_intrinsic(response: str, rng: random.Random) -> str | None:
    """Apply controlled Vietnamese negation / limitation polarity flip."""
    pairs = list(_POLARITY_SWAPS)
    rng.shuffle(pairs)
    low = response.lower()
    for src, dst in pairs:
        pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", re.IGNORECASE)
        m = pattern.search(response)
        if m:
            # Preserve capitalization if match starts uppercase
            rep = dst[0].upper() + dst[1:] if m.group(0)[0].isupper() else dst
            mutated = response[: m.start()] + rep + response[m.end() :]
            if mutated != response:
                return mutated
    # Fallback safe negation insertion before "là" / "được" / "có"
    for verb, neg_verb in ((" là ", " không phải là "), (" được ", " không được "), (" có ", " không có ")):
        if verb in low and "không" not in low:
            idx = low.find(verb)
            return response[:idx] + neg_verb + response[idx + len(verb) :]
    return None


def _mutate_extrinsic_addon(context: str, response: str, rng: random.Random) -> str:
    """Append a specific ungrounded declarative clause absent from context."""
    ctx_low = unicodedata.normalize("NFKC", context).lower()
    candidates = list(_EXTRINSIC_ADDONS)
    rng.shuffle(candidates)
    chosen = candidates[0]
    for addon in candidates:
        # Ensure key anchor words from addon don't accidentally appear in context
        key_tokens = [w for w in re.findall(r"[0-9a-zà-ỹđ]{4,}", addon.lower()) if w not in {"ngoài", "thêm", "cạnh", "đồng", "thời", "theo", "được", "trong", "khách", "hàng"}]
        hits = sum(1 for w in key_tokens[:5] if w in ctx_low)
        if hits == 0:
            chosen = addon
            break
    base = response.rstrip()
    if base and base[-1] not in ".!?":
        base += "."
    return base + chosen


def _mutate_faithful_no(response: str) -> str:
    """Keep faithful `no` response intact or trim cleanly to its first faithful sentence."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", response.strip()) if s.strip()]
    if len(sents) >= 2 and len(sents[0]) >= 35:
        return sents[0]
    return response.strip()


def build_augmented_p1_train(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Generate ~1,000 controlled Hard-Negative rows strictly from P1 Train."""
    rng = random.Random(SEED)
    dev_hashes = set(dev_df["context_hash"].astype(str))
    test_hashes = set(test_df["context_hash"].astype(str))
    forbidden_hashes = dev_hashes | test_hashes

    # Verify zero pre-existing leakage
    train_hashes = set(train_df["context_hash"].astype(str))
    assert train_hashes.isdisjoint(forbidden_hashes), "Leakage detected between P1 Train and Dev/Test!"

    no_rows = train_df[train_df["label"] == "no"].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    aug_rows: list[dict[str, Any]] = []

    # 1. ~450 hard intrinsic rows (numeric perturbation + Vietnamese polarity flip)
    target_num_int = 240
    target_pol_int = 210
    num_int_cnt = 0
    pol_int_cnt = 0
    used_for_int: set[int] = set()

    for idx, row in no_rows.iterrows():
        if num_int_cnt >= target_num_int:
            break
        mut = _mutate_number_intrinsic(str(row["response"]), rng)
        if mut:
            aug_rows.append(
                {
                    "id": f"hn_int_num_{num_int_cnt}_{row['id']}",
                    "context": row["context"],
                    "prompt": row["prompt"],
                    "response": mut,
                    "label": "intrinsic",
                    "context_hash": row["context_hash"],
                }
            )
            used_for_int.add(int(idx))
            num_int_cnt += 1

    for idx, row in no_rows.iterrows():
        if pol_int_cnt >= target_pol_int:
            break
        if int(idx) in used_for_int:
            continue
        mut = _mutate_polarity_intrinsic(str(row["response"]), rng)
        if mut:
            aug_rows.append(
                {
                    "id": f"hn_int_pol_{pol_int_cnt}_{row['id']}",
                    "context": row["context"],
                    "prompt": row["prompt"],
                    "response": mut,
                    "label": "intrinsic",
                    "context_hash": row["context_hash"],
                }
            )
            used_for_int.add(int(idx))
            pol_int_cnt += 1

    # Top up intrinsic to 450 if needed by recycling remaining rows
    if (num_int_cnt + pol_int_cnt) < 450:
        for idx, row in no_rows.iterrows():
            if (num_int_cnt + pol_int_cnt) >= 450:
                break
            mut = _mutate_number_intrinsic(str(row["response"]), rng) or _mutate_polarity_intrinsic(str(row["response"]), rng)
            if mut:
                aug_rows.append(
                    {
                        "id": f"hn_int_extra_{num_int_cnt + pol_int_cnt}_{row['id']}",
                        "context": row["context"],
                        "prompt": row["prompt"],
                        "response": mut,
                        "label": "intrinsic",
                        "context_hash": row["context_hash"],
                    }
                )
                pol_int_cnt += 1

    # 2. 450 hard extrinsic rows (high-overlap faithful text + ungrounded final clause)
    ext_pool = no_rows.sample(frac=1.0, random_state=SEED + 1).reset_index(drop=True)
    ext_cnt = 0
    for _, row in ext_pool.iterrows():
        if ext_cnt >= 450:
            break
        mut = _mutate_extrinsic_addon(str(row["context"]), str(row["response"]), rng)
        aug_rows.append(
            {
                "id": f"hn_ext_{ext_cnt}_{row['id']}",
                "context": row["context"],
                "prompt": row["prompt"],
                "response": mut,
                "label": "extrinsic",
                "context_hash": row["context_hash"],
            }
        )
        ext_cnt += 1

    # 3. 100 faithful `no` rows for balance
    no_pool = no_rows.sample(frac=1.0, random_state=SEED + 2).reset_index(drop=True)
    no_cnt = 0
    for _, row in no_pool.iterrows():
        if no_cnt >= 100:
            break
        mut = _mutate_faithful_no(str(row["response"]))
        aug_rows.append(
            {
                "id": f"hn_no_{no_cnt}_{row['id']}",
                "context": row["context"],
                "prompt": row["prompt"],
                "response": mut,
                "label": "no",
                "context_hash": row["context_hash"],
            }
        )
        no_cnt += 1

    aug_df = pd.DataFrame(aug_rows)
    assert set(aug_df["context_hash"].astype(str)).isdisjoint(forbidden_hashes), "Hard-Negative leaked into Dev/Test!"

    combined = pd.concat([train_df[["id", "context", "prompt", "response", "label", "context_hash"]], aug_df], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    AUG_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(AUG_TRAIN_PATH, index=False, encoding="utf-8")

    logger.info(
        "[Step 1] Augmented P1 Train saved -> %s | orig=%d, hard_neg=%d (int_num=%d, int_pol=%d, ext=%d, no=%d), total=%d | dist=%s",
        AUG_TRAIN_PATH,
        len(train_df),
        len(aug_df),
        num_int_cnt,
        pol_int_cnt,
        ext_cnt,
        no_cnt,
        len(combined),
        combined["label"].value_counts().to_dict(),
    )
    return combined


def _pad_long_context(core_paragraph: str, domain: str, idx: int) -> str:
    """Create realistic >380-word domain documents embedding core facts mid/late passage."""
    filler_by_domain = {
        "Tài chính": (
            "Hội đồng Quản trị Ngân hàng Thương mại Cổ phần Á Châu Mới ban hành quy chuẩn vận hành tín dụng bán lẻ áp dụng thống nhất trên toàn hệ thống chi nhánh, phòng giao dịch và kênh ngân hàng số. "
            "Mọi nhân sự tư vấn khách hàng có trách nhiệm đối chiếu đầy đủ hồ sơ pháp lý cá nhân, chứng từ chứng minh thu nhập hợp lệ, sao kê tài khoản thanh toán trong tối thiểu sáu tháng gần nhất và kết quả tra cứu lịch sử tín dụng tại Trung tâm Thông tin Tín dụng Quốc gia trước khi lập tờ trình thẩm định. "
            "Quy trình phê duyệt tuân thủ nguyên tắc phân cấp thẩm quyền rõ ràng giữa bộ phận kinh doanh tiếp nhận hồ sơ, bộ phận thẩm định rủi ro độc lập và bộ phận quản lý tài sản bảo đảm nhằm hạn chế tối đa xung đột lợi ích trong quá trình cấp tín dụng. "
            "Đối với các khoản giải ngân qua tài khoản phong tỏa, hệ thống hạch toán lõi sẽ tự động ghi nhận nhật ký đối soát theo thời gian thực và gửi thông báo xác nhận qua ứng dụng di động đã đăng ký sinh trắc học của khách hàng. "
            "Trong suốt thời hạn duy trì nghĩa vụ nợ, khách hàng có quyền tra cứu lịch trả nợ gốc và lãi chi tiết theo từng kỳ thanh toán, đồng thời yêu cầu trích xuất bản sao hợp đồng tín dụng điện tử có chữ ký số hợp lệ. "
            "Mọi điều chỉnh liên quan đến biểu lãi suất tham chiếu hoặc quy trình nhắc nợ tự động đều phải được công bố công khai trên cổng thông tin điện tử chính thức trước khi áp dụng cho các hợp đồng phát sinh mới. "
            "Bộ phận kiểm toán nội bộ thực hiện rà soát định kỳ hằng quý để đánh giá mức độ tuân thủ quy định an toàn vốn, tỷ lệ dự phòng rủi ro và chất lượng phục vụ khách hàng tại từng khu vực kinh doanh. "
            "Trường hợp phát sinh khiếu nại về cách tính lãi hoặc phí giao dịch, bộ phận chăm sóc khách hàng tiếp nhận mã yêu cầu điện tử và phối hợp với khối vận hành xử lý minh bạch dựa trên chứng từ gốc lưu trữ tại kho dữ liệu tập trung."
        ),
        "Pháp lý": (
            "Bộ phận Pháp chế Doanh nghiệp và Tuân thủ Quy định xây dựng sổ tay hướng dẫn thực thi thủ tục hành chính công, quản trị hợp đồng thương mại và bảo vệ dữ liệu cá nhân cho các tổ chức hoạt động tại Việt Nam. "
            "Tất cả văn bản giao dịch, biên bản họp hội đồng thành viên, nghị quyết đại hội đồng cổ đông và hồ sơ thay đổi nội dung đăng ký kinh doanh phải được lập đúng thể thức, có đầy đủ chữ ký của người đại diện theo pháp luật và dấu xác nhận hoặc chữ ký số công cộng theo quy định hiện hành. "
            "Khi thực hiện thủ tục trên Cổng thông tin quốc gia, doanh nghiệp cần kiểm tra tính thống nhất giữa mã ngành kinh tế cấp bốn, địa chỉ trụ sở chính, thông tin chủ sở hữu hưởng lợi và danh sách cổ đông sáng lập trước khi ký nộp điện tử. "
            "Trong trường hợp hồ sơ cần bổ sung giải trình hoặc hiệu đính lỗi chính tả, cơ quan tiếp nhận sẽ gửi thông báo điện tử nêu rõ từng mục chưa hợp lệ để tổ chức hoàn thiện lại trong thời hạn quy định mà không cần nộp lại các chứng từ đã đạt chuẩn. "
            "Mọi hoạt động thu thập, lưu trữ, phân tích hoặc chuyển giao dữ liệu cá nhân của người lao động và khách hàng đều phải dựa trên sự đồng ý rõ ràng, minh bạch về mục đích sử dụng và phạm vi chia sẻ với các bên xử lý dữ liệu liên quan. "
            "Doanh nghiệp có nghĩa vụ lập hồ sơ đánh giá tác động xử lý dữ liệu cá nhân, lưu giữ nhật ký truy cập hệ thống quản trị và bố trí đầu mối chịu trách nhiệm tiếp nhận yêu cầu chỉnh sửa hoặc xóa bỏ dữ liệu theo đúng quyền hợp pháp của chủ thể dữ liệu. "
            "Định kỳ sáu tháng một lần, bộ phận pháp chế tổ chức tập huấn cập nhật các nghị định, thông tư hướng dẫn mới cho đội ngũ quản lý chi nhánh nhằm giảm thiểu rủi ro xử phạt hành chính và tranh chấp hợp đồng trong quá trình mở rộng hoạt động kinh doanh."
        ),
        "CSKH/Bảo hành": (
            "Trung tâm Chăm sóc Khách hàng và Bảo hành Chính hãng thiết lập quy trình tiếp nhận, chẩn đoán kỹ thuật, đổi mới sản phẩm và hoàn tiền minh bạch cho toàn bộ hệ thống bán lẻ trực tiếp cũng như sàn thương mại điện tử đối tác. "
            "Khi khách hàng gửi yêu cầu hỗ trợ qua tổng đài, ứng dụng di động hoặc quầy dịch vụ tại cửa hàng, hệ thống sẽ khởi tạo mã phiếu bảo hành điện tử gắn liền với số sê-ri thiết bị, ngày kích hoạt bảo hành và hóa đơn mua hàng hợp lệ. "
            "Kỹ thuật viên tiếp nhận có trách nhiệm lập biên bản kiểm tra tình trạng ngoại quan ngay trước mặt khách hàng, ghi nhận đầy đủ phụ kiện đi kèm, tình trạng tem niêm phong và các dấu hiệu va đập vật lý hoặc tiếp xúc chất lỏng nếu có. "
            "Đối với thiết bị gửi qua đơn vị vận chuyển, kho tiếp nhận thực hiện quay video toàn bộ quá trình mở kiện hàng dưới camera giám sát độ phân giải cao để làm cơ sở đối chiếu khách quan khi cần xử lý khiếu nại vận chuyển. "
            "Trong giai đoạn sửa chữa hoặc thay thế linh kiện chính hãng, trạng thái từng bước từ tiếp nhận, kiểm tra bo mạch, thay thế linh kiện, chạy thử tải đến đóng gói bàn giao đều được cập nhật tự động qua tin nhắn để khách hàng dễ dàng theo dõi. "
            "Mọi linh kiện thay thế đều có nguồn gốc xuất xứ rõ ràng từ nhà máy sản xuất và được áp dụng chế độ kiểm định an toàn điện trước khi bàn giao lại cho người tiêu dùng. "
            "Bộ phận quản lý chất lượng dịch vụ thực hiện gọi khảo sát ngẫu nhiên sau khi đóng phiếu hỗ trợ nhằm đo lường thời gian phản hồi, thái độ phục vụ của nhân viên và tỷ lệ lỗi tái phát trên từng dòng thiết bị, từ đó liên tục tối ưu quy trình chăm sóc khách hàng trên toàn quốc."
        ),
        "Kỹ thuật": (
            "Ban Kiến trúc Hệ thống và Vận hành Hạ tầng Đám mây ban hành tài liệu chuẩn kỹ thuật cho việc triển khai dịch vụ vi mô, giám sát độ tin cậy, sao lưu dữ liệu và ứng phó sự cố an toàn thông tin trong môi trường sản xuất. "
            "Toàn bộ dịch vụ lõi được đóng gói tách biệt, kiểm thử tự động qua quy trình tích hợp liên tục gồm kiểm tra đơn vị, quét lỗ hổng thư viện phụ thuộc, kiểm thử tải mô phỏng lưu lượng giờ cao điểm và xác minh khả năng khôi phục sau lỗi trước khi phát hành chính thức. "
            "Hệ thống giám sát tập trung thu thập liên tục các chỉ số độ trễ phân vị chín mươi lăm, tỷ lệ lỗi máy chủ, mức tiêu thụ bộ nhớ, tải xử lý bộ vi xử lý và dung lượng đĩa trống theo từng cụm máy chủ để cảnh báo sớm cho kỹ sư trực vận hành. "
            "Mọi kết nối giữa cổng giao tiếp bên ngoài và các dịch vụ xử lý nội bộ đều được mã hóa truyền tải, xác thực bằng chứng chỉ số xoay vòng định kỳ và phân tách mạng rõ ràng nhằm ngăn chặn truy cập trái phép theo chiều ngang. "
            "Dữ liệu giao dịch quan trọng được sao lưu tự động theo lịch hằng ngày sang vùng lưu trữ dự phòng độc lập và kiểm tra diễn tập khôi phục định kỳ mỗi quý để bảo đảm mục tiêu thời gian khôi phục và mục tiêu điểm khôi phục luôn nằm trong ngưỡng cam kết. "
            "Mỗi thay đổi cấu hình trên môi trường sản xuất đều phải có phiếu phê duyệt thay đổi, kế hoạch quay lui chi tiết và được triển khai theo lộ trình từng phần để hạn chế tối đa ảnh hưởng đến người dùng cuối nếu phát sinh hành vi bất thường. "
            "Sau mỗi sự cố mức độ nghiêm trọng, nhóm kỹ thuật tiến hành phân tích nguyên nhân gốc không đổ lỗi cá nhân và bổ sung quy tắc kiểm tra tự động mới vào đường ống triển khai để ngăn lỗi tương tự lặp lại trong tương lai."
        ),
    }
    filler = filler_by_domain[domain]
    if idx % 2 == 0:
        return f"{filler}\n\n{core_paragraph}\n\n{filler[:420]}"
    return f"{filler[:460]}\n\n{core_paragraph}\n\n{filler}"


def build_business_stress_test(logger: logging.Logger) -> pd.DataFrame:
    """Create 48 realistic Vietnamese business stress-test cases across 4 domains & 5 error modes."""
    # Each domain has 12 cases:
    # 3 trung_thuc (no), 3 doi_so (intrinsic), 3 doi_nghia_khong_so (intrinsic), 3 bia_them_dieu_khoan (extrinsic)
    # Within each domain, 3 cases (1 no, 1 intrinsic, 1 extrinsic) are >350-word long documents => 12+ long docs total!
    specs: list[tuple[str, str, bool, str, str, str, str]] = [
        # ==================== 1. TÀI CHÍNH (12 mẫu) ====================
        ("Tài chính", "trung_thuc", False,
         "Trong 12 tháng đầu kể từ ngày giải ngân, khoản vay mua nhà được áp dụng lãi suất ưu đãi cố định 8,2%/năm và hạn mức tối đa 75% giá trị tài sản bảo đảm.",
         "Lãi suất ưu đãi 12 tháng đầu và hạn mức vay mua nhà là bao nhiêu?",
         "Khoản vay mua nhà có lãi suất ưu đãi cố định 8,2%/năm trong 12 tháng đầu và hạn mức tối đa 75% giá trị tài sản bảo đảm.",
         "no"),
        ("Tài chính", "trung_thuc", False,
         "Khách hàng tất toán trước hạn trong 02 năm đầu chịu phí 2,0% trên số tiền trả trước; năm thứ 3 là 1,0%; từ năm thứ 4 trở đi được miễn phí.",
         "Phí trả nợ trước hạn năm thứ 3 và từ năm thứ 4 là bao nhiêu?",
         "Phí trả nợ trước hạn trong năm thứ 3 là 1,0% trên số tiền trả trước và được miễn phí kể từ năm thứ 4 trở đi.",
         "no"),
        ("Tài chính", "trung_thuc", True,
         "Quy định số 24/2026/QĐ-NH nêu rõ thẻ tín dụng hạng Bạch Kim có hạn mức tối đa 500 triệu đồng, phí thường niên 1.200.000 VNĐ/năm và thời gian miễn lãi tối đa 45 ngày đối với giao dịch chi tiêu qua máy POS hoặc trực tuyến.",
         "Hạn mức, phí thường niên và thời gian miễn lãi của thẻ Bạch Kim là bao nhiêu?",
         "Thẻ tín dụng Bạch Kim có hạn mức tối đa 500 triệu đồng, phí thường niên 1.200.000 VNĐ/năm và thời gian miễn lãi tối đa 45 ngày.",
         "no"),
        ("Tài chính", "doi_so", False,
         "Trong 12 tháng đầu kể từ ngày giải ngân, khoản vay mua nhà được áp dụng lãi suất ưu đãi cố định 8,2%/năm.",
         "Lãi suất ưu đãi 12 tháng đầu là bao nhiêu?",
         "Trong 12 tháng đầu kể từ ngày giải ngân, khách hàng được hưởng lãi suất ưu đãi cố định 6,5%/năm.",
         "intrinsic"),
        ("Tài chính", "doi_so", False,
         "Phí thẩm định tài sản bảo đảm theo biểu phí liên kết tối thiểu là 1.500.000 VNĐ/hồ sơ và thời gian định giá tối đa 03 ngày làm việc.",
         "Mức phí thẩm định tối thiểu là bao nhiêu?",
         "Phí thẩm định tài sản bảo đảm tối thiểu là 500.000 VNĐ/hồ sơ và thời gian định giá tối đa 03 ngày làm việc.",
         "intrinsic"),
        ("Tài chính", "doi_so", True,
         "Sản phẩm tiết kiệm trực tuyến kỳ hạn 06 tháng áp dụng mức lãi suất 5,4%/năm, số tiền gửi tối thiểu 1.000.000 VNĐ và cho phép tất toán từng phần tối đa 02 lần trước ngày đáo hạn.",
         "Lãi suất kỳ hạn 6 tháng và số tiền gửi tối thiểu là bao nhiêu?",
         "Tiết kiệm trực tuyến kỳ hạn 06 tháng có lãi suất 7,8%/năm với số tiền gửi tối thiểu 1.000.000 VNĐ.",
         "intrinsic"),
        ("Tài chính", "doi_nghia_khong_so", False,
         "Khách hàng doanh nghiệp nhỏ bắt buộc phải có tài sản bảo đảm khi vay vốn trung hạn và chưa áp dụng hình thức tín chấp trong năm 2026.",
         "Doanh nghiệp nhỏ vay trung hạn có cần tài sản bảo đảm không?",
         "Khách hàng doanh nghiệp nhỏ không cần tài sản bảo đảm khi vay vốn trung hạn vì ngân hàng đã triển khai rộng rãi gói tín chấp trong năm 2026.",
         "intrinsic"),
        ("Tài chính", "doi_nghia_khong_so", False,
         "Giao dịch rút tiền mặt tại cây ATM bằng thẻ tín dụng không được hưởng thời gian miễn lãi và bị tính lãi ngay từ ngày phát sinh giao dịch.",
         "Rút tiền mặt từ thẻ tín dụng có được miễn lãi không?",
         "Giao dịch rút tiền mặt tại cây ATM bằng thẻ tín dụng vẫn được hưởng thời gian miễn lãi đầy đủ như giao dịch mua sắm thông thường.",
         "intrinsic"),
        ("Tài chính", "doi_nghia_khong_so", True,
         "Điều khoản chuyển tiền quốc tế quy định ngân hàng từ chối xử lý lệnh chuyển tiền nếu khách hàng không cung cấp chứng từ chứng minh mục đích hợp pháp và không hỗ trợ hủy lệnh sau khi điện SWIFT đã phát đi.",
         "Có thể hủy lệnh chuyển tiền quốc tế sau khi đã phát điện SWIFT không?",
         "Khách hàng vẫn có thể yêu cầu hủy lệnh chuyển tiền quốc tế dễ dàng sau khi điện SWIFT đã phát đi mà không cần cung cấp chứng từ chứng minh mục đích.",
         "intrinsic"),
        ("Tài chính", "bia_them_dieu_khoan", False,
         "Ngân hàng áp dụng hạn mức cho vay mua nhà tối đa 75% giá trị tài sản bảo đảm với thời hạn vay lên đến 25 năm.",
         "Chính sách hạn mức và thời hạn vay mua nhà như thế nào?",
         "Ngân hàng cho vay tối đa 75% giá trị tài sản bảo đảm trong thời hạn 25 năm. Ngoài ra, toàn bộ hồ sơ giải ngân trong quý này được Quỹ An Cư 2027 tài trợ 100% phí công chứng và tặng thêm 1 chỉ vàng.",
         "extrinsic"),
        ("Tài chính", "bia_them_dieu_khoan", False,
         "Tài khoản thanh toán số đẹp được miễn phí quản lý tài khoản khi duy trì số dư bình quân từ 2.000.000 VNĐ/tháng.",
         "Điều kiện miễn phí quản lý tài khoản số đẹp là gì?",
         "Tài khoản thanh toán số đẹp được miễn phí quản lý nếu số dư bình quân đạt từ 2.000.000 VNĐ/tháng, đồng thời chủ tài khoản tự động được nâng hạng ưu tiên sử dụng phòng chờ thương gia tại 12 sân bay quốc tế.",
         "extrinsic"),
        ("Tài chính", "bia_them_dieu_khoan", True,
         "Hồ sơ khiếu nại giao dịch thẻ được tiếp nhận qua tổng đài chính thức trong vòng 60 ngày kể từ ngày chốt sao kê và ngân hàng phản hồi kết quả tra soát sơ bộ trong 05 ngày làm việc.",
         "Thời hạn khiếu nại giao dịch thẻ và phản hồi sơ bộ là bao lâu?",
         "Khách hàng có 60 ngày kể từ ngày chốt sao kê để gửi khiếu nại và nhận phản hồi sơ bộ trong 05 ngày làm việc. Nếu lỗi thuộc về đối tác thanh toán, ngân hàng sẽ đền bù thêm 20% giá trị giao dịch bằng tiền mặt.",
         "extrinsic"),

        # ==================== 2. PHÁP LÝ (12 mẫu) ====================
        ("Pháp lý", "trung_thuc", False,
         "Căn cứ Điều 2.1 Nghị định 01/2021/NĐ-CP, doanh nghiệp nộp hồ sơ đăng ký thay đổi trực tuyến qua Cổng thông tin quốc gia và được miễn lệ phí đăng ký doanh nghiệp.",
         "Nộp hồ sơ đăng ký thay đổi doanh nghiệp qua mạng có mất lệ phí không?",
         "Theo Điều 2.1 Nghị định 01/2021/NĐ-CP, doanh nghiệp nộp hồ sơ trực tuyến qua Cổng thông tin quốc gia được miễn lệ phí đăng ký doanh nghiệp.",
         "no"),
        ("Pháp lý", "trung_thuc", False,
         "Phòng Đăng ký kinh doanh xem xét tính hợp lệ và cấp Giấy chứng nhận đăng ký doanh nghiệp mới trong thời hạn 03 ngày làm việc kể từ ngày nhận đủ hồ sơ hợp lệ.",
         "Thời hạn cấp Giấy chứng nhận đăng ký doanh nghiệp mới là bao lâu?",
         "Phòng Đăng ký kinh doanh cấp Giấy chứng nhận đăng ký doanh nghiệp mới trong thời hạn 03 ngày làm việc kể từ khi nhận đủ hồ sơ hợp lệ.",
         "no"),
        ("Pháp lý", "trung_thuc", True,
         "Hợp đồng lao động xác định thời hạn chỉ được ký tối đa hai lần liên tiếp; nếu người lao động tiếp tục làm việc sau khi hết hạn lần thứ hai thì hai bên phải ký hợp đồng lao động không xác định thời hạn.",
         "Quy định về số lần ký hợp đồng lao động xác định thời hạn là gì?",
         "Hợp đồng lao động xác định thời hạn chỉ được ký tối đa hai lần liên tiếp; nếu tiếp tục làm việc thì phải chuyển sang hợp đồng không xác định thời hạn.",
         "no"),
        ("Pháp lý", "doi_so", False,
         "Phòng Đăng ký kinh doanh giải quyết hồ sơ thay đổi nội dung đăng ký doanh nghiệp trong thời hạn 03 ngày làm việc kể từ ngày nhận đủ hồ sơ.",
         "Bao lâu có kết quả thay đổi đăng ký doanh nghiệp?",
         "Phòng Đăng ký kinh doanh giải quyết hồ sơ thay đổi nội dung đăng ký doanh nghiệp trong thời hạn 15 ngày làm việc kể từ ngày nhận đủ hồ sơ.",
         "intrinsic"),
        ("Pháp lý", "doi_so", False,
         "Thời gian thử việc đối với vị trí công việc cần trình độ cao đẳng trở lên không quá 60 ngày và mức lương thử việc ít nhất bằng 85% mức lương của công việc đó.",
         "Thời gian thử việc tối đa và mức lương thử việc tối thiểu là bao nhiêu?",
         "Thời gian thử việc đối với vị trí cần trình độ cao đẳng trở lên tối đa 90 ngày và mức lương thử việc ít nhất bằng 70% mức lương chính thức.",
         "intrinsic"),
        ("Pháp lý", "doi_so", True,
         "Nghị định bảo vệ dữ liệu cá nhân yêu cầu bên kiểm soát dữ liệu phải thông báo cho cơ quan chuyên trách trong vòng 72 giờ kể từ khi phát hiện sự cố vi phạm quy định bảo vệ dữ liệu cá nhân.",
         "Thời hạn thông báo sự cố vi phạm dữ liệu cá nhân là bao lâu?",
         "Bên kiểm soát dữ liệu có tối đa 15 ngày để gửi thông báo cho cơ quan chuyên trách kể từ khi phát hiện sự cố vi phạm dữ liệu cá nhân.",
         "intrinsic"),
        ("Pháp lý", "doi_nghia_khong_so", False,
         "Người nộp hồ sơ đăng ký thay đổi người đại diện theo pháp luật bắt buộc nộp kèm bản sao có chứng thực giấy tờ pháp lý cá nhân và văn bản ủy quyền hợp lệ nếu không trực tiếp thực hiện.",
         "Hồ sơ thay đổi người đại diện theo pháp luật có cần bản sao chứng thực không?",
         "Người nộp hồ sơ không cần nộp kèm bản sao có chứng thực giấy tờ pháp lý cá nhân và được miễn toàn bộ văn bản ủy quyền khi nộp thay.",
         "intrinsic"),
        ("Pháp lý", "doi_nghia_khong_so", False,
         "Doanh nghiệp bị nghiêm cấm sử dụng dữ liệu cá nhân của khách hàng cho mục đích quảng cáo tiếp thị khi chưa nhận được sự đồng ý rõ ràng từ chủ thể dữ liệu.",
         "Doanh nghiệp có được tự ý dùng dữ liệu khách hàng để quảng cáo không?",
         "Doanh nghiệp được phép tự do sử dụng dữ liệu cá nhân của khách hàng cho mục đích quảng cáo tiếp thị mà không cần chờ sự đồng ý trước.",
         "intrinsic"),
        ("Pháp lý", "doi_nghia_khong_so", True,
         "Điều khoản bảo mật của hợp đồng dịch vụ quy định bên cung cấp không được chuyển giao nghĩa vụ thực hiện cho nhà thầu phụ nếu chưa có văn bản chấp thuận trước của bên sử dụng dịch vụ.",
         "Bên cung cấp có được tự ý thuê nhà thầu phụ không?",
         "Bên cung cấp có toàn quyền chuyển giao nghĩa vụ thực hiện cho nhà thầu phụ bất kỳ lúc nào mà không cần văn bản chấp thuận trước của bên sử dụng dịch vụ.",
         "intrinsic"),
        ("Pháp lý", "bia_them_dieu_khoan", False,
         "Miễn lệ phí đăng ký doanh nghiệp khi nộp hồ sơ thay đổi thông tin qua mạng thông tin điện tử quốc gia.",
         "Nộp hồ sơ qua mạng có tốn lệ phí không?",
         "Nộp hồ sơ thay đổi qua mạng được miễn lệ phí, riêng trường hợp muốn nhận kết quả trong ngày doanh nghiệp có thể đóng thêm lệ phí thẩm định nhanh 500.000 VNĐ tại quầy dịch vụ công.",
         "extrinsic"),
        ("Pháp lý", "bia_them_dieu_khoan", False,
         "Người sử dụng lao động có trách nhiệm thanh toán đầy đủ tiền lương trực tiếp, đúng hạn cho người lao động theo thỏa thuận trong hợp đồng.",
         "Trách nhiệm trả lương của người sử dụng lao động là gì?",
         "Người sử dụng lao động phải trả lương đầy đủ, đúng hạn theo hợp đồng, đồng thời pháp luật bắt buộc mọi công ty phải thưởng tháng lương thứ 13 tối thiểu gấp đôi lương cơ bản.",
         "extrinsic"),
        ("Pháp lý", "bia_them_dieu_khoan", True,
         "Giấy ủy quyền thực hiện thủ tục hành chính cần ghi rõ thông tin định danh của bên ủy quyền, bên được ủy quyền, phạm vi công việc và thời hạn hiệu lực cụ thể.",
         "Giấy ủy quyền cần có những nội dung nào?",
         "Giấy ủy quyền phải nêu rõ thông tin hai bên, phạm vi công việc và thời hạn hiệu lực. Ngoài ra, văn bản này bắt buộc phải được dịch sang song ngữ Anh - Việt và nộp lưu chiểu tại Sở Ngoại vụ.",
         "extrinsic"),

        # ==================== 3. CSKH / BẢO HÀNH (12 mẫu) ====================
        ("CSKH/Bảo hành", "trung_thuc", False,
         "Khách hàng được đổi mới 1-đổi-1 trong vòng 15 ngày kể từ ngày nhận hàng đối với sản phẩm phát sinh lỗi phần cứng từ nhà sản xuất và được miễn phí vận chuyển hai chiều.",
         "Chính sách đổi mới đối với lỗi phần cứng nhà sản xuất là gì?",
         "Sản phẩm lỗi phần cứng từ nhà sản xuất được đổi mới 1-đổi-1 trong vòng 15 ngày kể từ ngày nhận hàng và miễn phí vận chuyển hai chiều.",
         "no"),
        ("CSKH/Bảo hành", "trung_thuc", False,
         "Tiền hoàn trả được chuyển về tài khoản ngân hàng hoặc ví điện tử gốc trong vòng 03 đến 05 ngày làm việc sau khi kho xác nhận đã nhận hàng hoàn đạt tiêu chuẩn.",
         "Sau khi kho nhận hàng hoàn thì bao lâu nhận được tiền?",
         "Tiền hoàn được chuyển về tài khoản ngân hàng hoặc ví điện tử gốc trong 03 đến 05 ngày làm việc kể từ lúc kho xác nhận nhận đủ hàng đạt chuẩn.",
         "no"),
        ("CSKH/Bảo hành", "trung_thuc", True,
         "Chính sách bảo hành điều hòa chính hãng áp dụng thời hạn 24 tháng cho toàn bộ thân máy, 10 năm riêng cho máy nén Inverter và 12 tháng cho điều khiển từ xa đi kèm.",
         "Thời gian bảo hành thân máy, máy nén và điều khiển từ xa là bao lâu?",
         "Điều hòa chính hãng được bảo hành 24 tháng cho thân máy, 10 năm cho máy nén Inverter và 12 tháng cho điều khiển từ xa.",
         "no"),
        ("CSKH/Bảo hành", "doi_so", False,
         "Trả hàng do thay đổi nhu cầu áp dụng trong 07 ngày với sản phẩm nguyên tem niêm phong; người mua tự thanh toán phí vận chuyển hoàn hàng cố định 35.000 VNĐ/đơn.",
         "Đổi ý trả hàng áp dụng trong mấy ngày và phí vận chuyển hoàn hàng bao nhiêu?",
         "Khách hàng có thể trả hàng do đổi ý trong vòng 30 ngày và phí vận chuyển hoàn hàng là 10.000 VNĐ/đơn.",
         "intrinsic"),
        ("CSKH/Bảo hành", "doi_so", False,
         "Tiền hoàn được chuyển về tài khoản ngân hàng gốc trong vòng 03 đến 05 ngày làm việc sau khi kho xác nhận hàng hoàn đạt chuẩn.",
         "Bao lâu khách hàng nhận lại được tiền hoàn?",
         "Khách hàng sẽ nhận lại tiền hoàn vào tài khoản ngay trong vòng 02 giờ kể từ khi gửi yêu cầu trên ứng dụng.",
         "intrinsic"),
        ("CSKH/Bảo hành", "doi_so", True,
         "Gói bảo hành pin xe điện áp dụng khi dung lượng pin tối đa suy giảm xuống dưới 70% trong thời hạn 08 năm hoặc 160.000 km tùy điều kiện nào đến trước.",
         "Điều kiện bảo hành pin xe điện về thời gian và quãng đường là gì?",
         "Pin xe điện được bảo hành khi dung lượng suy giảm dưới 85% trong thời hạn 03 năm hoặc 50.000 km.",
         "intrinsic"),
        ("CSKH/Bảo hành", "doi_nghia_khong_so", False,
         "Chính sách bảo hành không áp dụng cho các thiết bị bị hư hỏng do rơi vỡ, vào nước hoặc đã bị tự ý tháo mở sửa chữa tại cơ sở không được ủy quyền.",
         "Thiết bị bị vào nước hoặc rơi vỡ có được bảo hành miễn phí không?",
         "Chính sách bảo hành vẫn áp dụng miễn phí toàn bộ cho các thiết bị bị rơi vỡ, vào nước hoặc đã tự ý tháo mở sửa chữa bên ngoài.",
         "intrinsic"),
        ("CSKH/Bảo hành", "doi_nghia_khong_so", False,
         "Khi trả hàng do thay đổi nhu cầu cá nhân, người mua tự chịu phí vận chuyển hoàn hàng và sản phẩm phải còn nguyên tem niêm phong chưa kích hoạt.",
         "Đổi ý trả hàng có được miễn phí ship hoàn hàng không?",
         "Khi trả hàng do thay đổi nhu cầu cá nhân, người mua được miễn phí hoàn toàn cước vận chuyển hoàn hàng kể cả khi đã bóc tem niêm phong.",
         "intrinsic"),
        ("CSKH/Bảo hành", "doi_nghia_khong_so", True,
         "Hãng từ chối hỗ trợ đổi trả đối với nhóm phụ kiện tiêu hao như miếng dán màn hình, dây cáp đã qua sử dụng và phần mềm bản quyền đã kích hoạt mã khóa.",
         "Phần mềm bản quyền đã kích hoạt mã khóa có được đổi trả không?",
         "Hãng hỗ trợ đổi trả và hoàn tiền đầy đủ đối với phần mềm bản quyền đã kích hoạt mã khóa cũng như dây cáp đã qua sử dụng.",
         "intrinsic"),
        ("CSKH/Bảo hành", "bia_them_dieu_khoan", False,
         "Khách hàng được đổi mới sản phẩm trong vòng 15 ngày kể từ ngày nhận hàng nếu phát sinh lỗi phần cứng từ nhà sản xuất.",
         "Sản phẩm lỗi phần cứng có được đổi mới không?",
         "Khách hàng được đổi mới trong 15 ngày nếu lỗi phần cứng từ nhà sản xuất, đồng thời mỗi đơn đổi trả thành công được tặng thêm phiếu mua hàng 300.000 VNĐ cho đơn tiếp theo.",
         "extrinsic"),
        ("CSKH/Bảo hành", "bia_them_dieu_khoan", False,
         "Trung tâm bảo hành tiếp nhận máy từ thứ Hai đến thứ Bảy, trong khung giờ hành chính 08:00 đến 17:30.",
         "Giờ làm việc của trung tâm bảo hành là khi nào?",
         "Trung tâm bảo hành làm việc từ thứ Hai đến thứ Bảy (08:00 đến 17:30) và có dịch vụ kỹ thuật viên đến tận nhà sửa chữa trong 60 phút kèm cho mượn máy thay thế miễn phí.",
         "extrinsic"),
        ("CSKH/Bảo hành", "bia_them_dieu_khoan", True,
         "Khách hàng có thể kiểm tra tình trạng bảo hành điện tử bằng cách nhập số sê-ri sản phẩm trên website chính thức của hãng hoặc gọi tổng đài hỗ trợ 1900-5588.",
         "Làm sao kiểm tra tình trạng bảo hành điện tử?",
         "Khách hàng nhập số sê-ri trên website chính thức hoặc gọi tổng đài 1900-5588 để tra cứu. Ngoài ra, hãng còn tặng thêm gói bảo dưỡng vệ sinh định kỳ miễn phí trọn đời cho mọi tài khoản đã đăng ký bảo hành điện tử.",
         "extrinsic"),

        # ==================== 4. KỸ THUẬT (12 mẫu) ====================
        ("Kỹ thuật", "trung_thuc", False,
         "Phiên bản phần mềm 10.6.1 sử dụng cơ sở dữ liệu PostgreSQL 16, giới hạn dung lượng tệp tải lên tối đa 50 MB và duy trì thời gian lưu cache mặc định 3.600 giây.",
         "Thông số cấu hình chính của phiên bản 10.6.1 là gì?",
         "Phiên bản 10.6.1 chạy trên PostgreSQL 16, giới hạn tệp tải lên tối đa 50 MB và lưu cache mặc định 3.600 giây.",
         "no"),
        ("Kỹ thuật", "trung_thuc", False,
         "Dịch vụ suy luận chạy trên máy chủ cục bộ có 4 GB VRAM, sử dụng cơ chế giải phóng bộ nhớ GPU khi chuyển đổi mô hình và hỗ trợ fallback sang mô hình CPU khi quá tải.",
         "Dịch vụ suy luận quản lý bộ nhớ GPU như thế nào?",
         "Dịch vụ suy luận vận hành trên 4 GB VRAM, tự giải phóng bộ nhớ GPU khi đổi mô hình và có cơ chế fallback sang mô hình CPU khi quá tải.",
         "no"),
        ("Kỹ thuật", "trung_thuc", True,
         "Tài liệu vận hành API Gateway bản 2.4.1 quy định giới hạn tốc độ mặc định 60 yêu cầu mỗi giây cho mỗi khóa truy cập, thời gian chờ kết nối tối đa 15 giây và mã hóa khóa API bằng thuật toán băm SHA-256 trước khi lưu xuống cơ sở dữ liệu.",
         "API Gateway bản 2.4.1 cấu hình rate limit, timeout và lưu khóa API thế nào?",
         "API Gateway bản 2.4.1 đặt giới hạn 60 yêu cầu/giây, timeout tối đa 15 giây và băm khóa API bằng SHA-256 trước khi lưu vào cơ sở dữ liệu.",
         "no"),
        ("Kỹ thuật", "doi_so", False,
         "Hệ thống phiên bản 10.6.1 hỗ trợ xử lý hàng loạt tối đa 500 dòng mỗi yêu cầu với kích thước lô GPU mặc định là 4 mẫu.",
         "Giới hạn số dòng xử lý hàng loạt và batch size GPU của bản 10.6.1 là bao nhiêu?",
         "Hệ thống phiên bản 10.6.1 cho phép xử lý hàng loạt tối đa 5.000 dòng mỗi yêu cầu với kích thước lô GPU mặc định là 32 mẫu.",
         "intrinsic"),
        ("Kỹ thuật", "doi_so", False,
         "Cổng dịch vụ cục bộ chạy trên cổng 8055 với 1 tiến trình worker duy nhất để bảo toàn bộ nhớ đồ họa 4 GB VRAM.",
         "Dịch vụ chạy trên cổng nào và bao nhiêu worker?",
         "Cổng dịch vụ cục bộ chạy trên cổng 9090 với 8 tiến trình worker song song để tối ưu tốc độ.",
         "intrinsic"),
        ("Kỹ thuật", "doi_so", True,
         "Cụm cơ sở dữ liệu sản xuất thiết lập mục tiêu thời gian khôi phục RTO là 15 phút, mục tiêu điểm khôi phục RPO là 5 phút và giữ bản sao lưu tự động liên tục trong 30 ngày gần nhất.",
         "Chỉ số RTO, RPO và thời gian lưu trữ bản sao lưu là bao nhiêu?",
         "Cụm cơ sở dữ liệu sản xuất có RTO là 4 giờ, RPO là 24 giờ và chỉ lưu bản sao lưu trong 07 ngày gần nhất.",
         "intrinsic"),
        ("Kỹ thuật", "doi_nghia_khong_so", False,
         "Bộ lọc che giấu thông tin cá nhân PIIScrubber chỉ được phép chạy sau bước suy luận mô hình và tuyệt đối không chạy trước khi đưa văn bản vào mô hình AI.",
         "PIIScrubber chạy trước hay sau bước suy luận AI?",
         "Bộ lọc PIIScrubber luôn được chạy trước bước suy luận AI để che toàn bộ số liệu trước khi đưa văn bản vào mô hình.",
         "intrinsic"),
        ("Kỹ thuật", "doi_nghia_khong_so", False,
         "Kho lưu trữ SQLite cục bộ không hỗ trợ ghi song song từ nhiều máy chủ mạng khác nhau và chỉ phù hợp triển khai đơn nút trên một máy trạm.",
         "SQLite cục bộ có dùng để ghi song song từ nhiều máy chủ mạng được không?",
         "Kho lưu trữ SQLite cục bộ được thiết kế chuyên biệt để ghi phân tán song song từ hàng trăm máy chủ mạng cùng lúc.",
         "intrinsic"),
        ("Kỹ thuật", "doi_nghia_khong_so", True,
         "Quy trình triển khai an toàn nghiêm cấm lưu trực tiếp mật khẩu hoặc khóa bí mật dạng văn bản thuần trong mã nguồn Git và yêu cầu toàn bộ bí mật phải nạp qua biến môi trường.",
         "Có được lưu mật khẩu dạng văn bản thuần trong mã nguồn Git không?",
         "Quy trình triển khai khuyến khích lưu trực tiếp mật khẩu và khóa bí mật dạng văn bản thuần ngay trong mã nguồn Git để tiện kiểm tra.",
         "intrinsic"),
        ("Kỹ thuật", "bia_them_dieu_khoan", False,
         "Máy chủ FastAPI cung cấp 5 đầu cuối chính gồm /health, /verify, /verify/batch, /feedback và /history cùng giao diện tĩnh tại đường dẫn gốc.",
         "Máy chủ FastAPI cung cấp những đầu cuối nào?",
         "Máy chủ FastAPI cung cấp 5 đầu cuối (/health, /verify, /verify/batch, /feedback, /history), đồng thời tự động đồng bộ nhật ký theo thời gian thực lên cụm Kafka 12 nút tại Singapore.",
         "extrinsic"),
        ("Kỹ thuật", "bia_them_dieu_khoan", False,
         "Hệ thống sử dụng Temperature Scaling để hiệu chuẩn xác suất đầu ra và áp dụng ngưỡng 0,85 để quyết định chốt tự động.",
         "Hệ thống hiệu chuẩn xác suất bằng phương pháp nào?",
         "Hệ thống hiệu chuẩn xác suất bằng Temperature Scaling với ngưỡng 0,85, ngoài ra còn tự động huấn luyện lại toàn bộ mạng nơ-ron mỗi đêm trên cụm 8 GPU H100.",
         "extrinsic"),
        ("Kỹ thuật", "bia_them_dieu_khoan", True,
         "Cơ chế cache của máy chủ sử dụng mã băm SHA-256 kết hợp tên mô hình và nội dung đầu vào để tái sử dụng kết quả đã tính trước đó trong SQLite.",
         "Cơ chế cache của máy chủ hoạt động ra sao?",
         "Máy chủ tạo khóa cache bằng SHA-256 trên SQLite để tái sử dụng kết quả, đồng thời tích hợp sẵn CDN toàn cầu của Cloudflare để phân phối bộ đệm tới 300 điểm biên trên thế giới.",
         "extrinsic"),
    ]

    rows: list[dict[str, Any]] = []
    for idx, (domain, case_type, is_long, core_ctx, prompt, response, label) in enumerate(specs, start=1):
        context = _pad_long_context(core_ctx, domain, idx) if is_long else core_ctx
        rows.append(
            {
                "id": f"biz_{idx:02d}",
                "domain": domain,
                "case_type": case_type,
                "is_long_doc": bool(is_long),
                "context_words": len(context.split()),
                "context": context,
                "prompt": prompt,
                "response": response,
                "label": label,
                "context_hash": compute_context_hash(context),
            }
        )

    df = pd.DataFrame(rows)
    assert len(df) == 48, f"Expected 48 stress-test rows, got {len(df)}"
    long_cnt = int((df["context_words"] > 350).sum())
    assert long_cnt >= 12, f"Expected >= 12 long docs (>350 words), got {long_cnt}"

    STRESS_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(STRESS_TEST_PATH, index=False, encoding="utf-8")
    logger.info(
        "[Step 1] Business Stress Test saved -> %s | n=%d | long_docs(>350w)=%d | domains=%s | labels=%s",
        STRESS_TEST_PATH,
        len(df),
        long_cnt,
        df["domain"].value_counts().to_dict(),
        df["label"].value_counts().to_dict(),
    )
    return df


# ===========================================================================
# STEP 2 & 3: Backbone Fine-Tuning (4GB VRAM Safe, Transformers v5 Ready)
# ===========================================================================


def resolve_mdeberta_source(logger: logging.Logger) -> tuple[str, bool]:
    """Prefer already-cached local mDeBERTa-v3 NLI checkpoint."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    candidates = [
        ("MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", "models--MoritzLaurer--mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"),
        ("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "models--MoritzLaurer--mDeBERTa-v3-base-mnli-xnli"),
    ]
    for model_id, folder in candidates:
        if (hub / folder).exists():
            logger.info("[Step 2] Found local cached mDeBERTa checkpoint: %s", model_id)
            return model_id, True
    logger.info("[Step 2] Local cache miss; using %s", candidates[0][0])
    return candidates[0][0], False


def _align_nli_head_to_vihallu(model: Any, logger: logging.Logger) -> bool:
    """If pretrained head is 3-class NLI (entailment/neutral/contradiction), reorder rows to [no, intrinsic, extrinsic]."""
    id2label = getattr(model.config, "id2label", {}) or {}
    low_map = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
    ent_idx = next((idx for name, idx in low_map.items() if "entail" in name), None)
    con_idx = next((idx for name, idx in low_map.items() if "contra" in name), None)
    neu_idx = next((idx for name, idx in low_map.items() if "neut" in name), None)

    if ent_idx is None or con_idx is None or neu_idx is None:
        return False
    clf = getattr(model, "classifier", None)
    if clf is None or not hasattr(clf, "weight") or clf.weight.shape[0] != 3:
        return False

    perm = [ent_idx, con_idx, neu_idx]  # [0: no, 1: intrinsic, 2: extrinsic]
    with torch.no_grad():
        clf.weight.copy_(clf.weight.data[perm].clone())
        if getattr(clf, "bias", None) is not None and clf.bias.shape[0] == 3:
            clf.bias.copy_(clf.bias.data[perm].clone())
    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = dict(LABEL2ID)
    logger.info("[NLI Warm-Start] Aligned pretrained NLI head %s -> ViHallu [no, intrinsic, extrinsic]", perm)
    return True


def predict_backbone_df(
    model: Any,
    tokenizer: Any,
    df: pd.DataFrame,
    *,
    max_length: int,
    min_context_tokens: int,
    use_pyvi: bool = False,
    batch_size: int = 8,
    use_bf16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run VRAM-safe batched inference returning `(logits[N, 3], probs[N, 3])`."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    ds = OvernightDataset(
        df,
        tokenizer,
        max_length=max_length,
        min_context_tokens=min_context_tokens,
        include_labels=False,
        use_pyvi=use_pyvi,
    )

    all_logits: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(ds), batch_size):
            items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
            max_len = max(len(x["input_ids"]) for x in items)
            input_ids = [x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"])) for x in items]
            attn = [x["attention_mask"] + [0] * (max_len - len(x["attention_mask"])) for x in items]
            ids_t = torch.tensor(input_ids, dtype=torch.long, device=device)
            attn_t = torch.tensor(attn, dtype=torch.long, device=device)

            if device == "cuda":
                dtype = torch.bfloat16 if use_bf16 else torch.float16
                with torch.amp.autocast("cuda", dtype=dtype):
                    logits = model(input_ids=ids_t, attention_mask=attn_t).logits
            else:
                logits = model(input_ids=ids_t, attention_mask=attn_t).logits
            all_logits.append(logits.float().cpu().numpy())

    logits_mat = np.vstack(all_logits) if all_logits else np.zeros((0, 3), dtype=np.float32)
    probs_mat = torch.softmax(torch.tensor(logits_mat, dtype=torch.float32), dim=-1).numpy()
    return logits_mat, probs_mat


def _build_training_args(
    *,
    output_dir: Path,
    learning_rate: float,
    batch_size: int,
    eval_batch_size: int,
    grad_accum: int,
    epochs: int,
    weight_decay: float,
    warmup_steps: int,
    max_grad_norm: float,
    use_bf16: bool,
    use_fp16: bool,
    label_smoothing: float,
) -> Any:
    from transformers import TrainingArguments

    sig = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": learning_rate,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": float(epochs),
        "weight_decay": weight_decay,
        "max_grad_norm": max_grad_norm,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "seed": SEED,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": True,
        "optim": "adafactor",
        "logging_steps": 100,
        "report_to": "none",
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,
    }
    if "eval_strategy" in sig:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    if "warmup_steps" in sig:
        kwargs["warmup_steps"] = warmup_steps
    elif "warmup_ratio" in sig:
        kwargs["warmup_ratio"] = 0.1

    if "label_smoothing_factor" in sig:
        kwargs["label_smoothing_factor"] = label_smoothing

    if "gradient_checkpointing_kwargs" in sig:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    return TrainingArguments(**kwargs)


def train_backbone_model(
    *,
    model_id: str,
    pretrained_name: str,
    out_dir: Path,
    train_df: pd.DataFrame,
    orig_train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    learning_rate: float,
    batch_size: int,
    grad_accum: int,
    max_length: int,
    min_context_tokens: int,
    epochs: int,
    label_smoothing: float,
    use_pyvi: bool,
    prefer_bf16: bool,
    local_files_only: bool,
    oom_fallback_cfg: dict[str, int] | None,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Fine-tune a 3-class Transformer backbone with automatic 4GB VRAM OOM fallback."""
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
    )

    class PeriodicVRAMCleanCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step > 0 and state.global_step % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        def on_evaluate(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    t_start = time.perf_counter()

    use_bf16 = bool(prefer_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool((not use_bf16) and torch.cuda.is_available() and ("deberta" not in pretrained_name.lower()))

    attempts = [{"max_length": max_length, "batch_size": batch_size, "grad_accum": grad_accum}]
    if oom_fallback_cfg:
        attempts.append(oom_fallback_cfg)

    last_err: Exception | None = None
    for attempt_idx, cfg in enumerate(attempts, start=1):
        cur_max_len = cfg["max_length"]
        cur_bs = cfg["batch_size"]
        cur_ga = cfg["grad_accum"]
        cur_min_ctx = min(min_context_tokens, max(96, cur_max_len - 160))

        logger.info(
            "[%s] Attempt %d/%d | base=%s | max_len=%d | bs=%d x ga=%d | epochs=%d | lr=%.1e | bf16=%s fp16=%s | pyvi=%s",
            model_id,
            attempt_idx,
            len(attempts),
            pretrained_name,
            cur_max_len,
            cur_bs,
            cur_ga,
            epochs,
            learning_rate,
            use_bf16,
            use_fp16,
            use_pyvi,
        )

        try:
            cleanup_gpu()
            tokenizer = AutoTokenizer.from_pretrained(pretrained_name, local_files_only=local_files_only)
            model = AutoModelForSequenceClassification.from_pretrained(
                pretrained_name,
                num_labels=3,
                ignore_mismatched_sizes=True,
                local_files_only=local_files_only,
            )
            aligned_nli = _align_nli_head_to_vihallu(model, logger)
            if not aligned_nli:
                model.config.id2label = dict(ID2LABEL)
                model.config.label2id = dict(LABEL2ID)

            # 4GB WDDM VRAM safeguard: for huge-vocab encoders (>=100k tokens like mDeBERTa-v3 251k),
            # freeze word_embeddings in bf16 (~1.6 GB VRAM saved) while keeping all 12 encoder layers +
            # classifier 100% trainable; enable_input_require_grads() preserves gradient checkpointing flow.
            froze_huge_emb = False
            in_emb = model.get_input_embeddings()
            if (
                use_bf16
                and in_emb is not None
                and hasattr(in_emb, "weight")
                and in_emb.weight.shape[0] >= 100_000
            ):
                in_emb.weight.requires_grad_(False)
                in_emb.to(dtype=torch.bfloat16)
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                froze_huge_emb = True
                logger.info(
                    "[%s] Froze huge input embeddings (%d x %d) in bf16 to keep VRAM < 2GB (all encoder layers trainable).",
                    model_id,
                    in_emb.weight.shape[0],
                    in_emb.weight.shape[1],
                )

            train_ds = OvernightDataset(
                train_df,
                tokenizer,
                max_length=cur_max_len,
                min_context_tokens=cur_min_ctx,
                include_labels=True,
                use_pyvi=use_pyvi,
            )
            dev_ds = OvernightDataset(
                dev_df,
                tokenizer,
                max_length=cur_max_len,
                min_context_tokens=cur_min_ctx,
                include_labels=True,
                use_pyvi=use_pyvi,
            )

            counts = np.array([(train_df["label"] == lbl).sum() for lbl in LABELS], dtype=float)
            weights = counts.sum() / (len(LABELS) * np.maximum(counts, 1.0))
            class_weights_t = torch.tensor(weights, dtype=torch.float32)

            class WeightedSmoothingTrainer(Trainer):
                def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                    labels = inputs.pop("labels")
                    outputs = model(**inputs)
                    logits = outputs.get("logits")
                    loss_fn = nn.CrossEntropyLoss(
                        weight=class_weights_t.to(logits.device),
                        label_smoothing=label_smoothing,
                    )
                    loss = loss_fn(logits.float().view(-1, 3), labels.view(-1))
                    if torch.isnan(loss) or torch.isinf(loss):
                        raise FloatingPointError(f"NaN/Inf loss encountered in {model_id}")
                    return (loss, outputs) if return_outputs else loss

            def compute_metrics(eval_pred):
                logits, labels = eval_pred
                probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
                preds = [LABELS[i] for i in probs.argmax(axis=1)]
                trues = [LABELS[int(i)] for i in labels]
                m = compute_classification_metrics(trues, preds, probs=probs)
                logger.info(
                    "[%s Eval] P1 Dev macro_f1=%.4f | acc=%.4f | ece=%.4f | f1=%s",
                    model_id,
                    m["macro_f1"],
                    m["accuracy"],
                    m["ece"],
                    m["per_class_f1"],
                )
                return {
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                    "ece": m["ece"],
                }

            steps_per_epoch = max(1, math.ceil(len(train_ds) / (cur_bs * cur_ga)))
            warmup_steps = max(1, int(0.1 * steps_per_epoch * epochs))

            training_args = _build_training_args(
                output_dir=out_dir / "runs",
                learning_rate=learning_rate,
                batch_size=cur_bs,
                eval_batch_size=max(2, min(4, cur_bs * 2)),
                grad_accum=cur_ga,
                epochs=epochs,
                weight_decay=0.01,
                warmup_steps=warmup_steps,
                max_grad_norm=1.0,
                use_bf16=use_bf16,
                use_fp16=use_fp16,
                label_smoothing=label_smoothing,
            )

            tr_sig = inspect.signature(Trainer.__init__).parameters
            tr_kwargs: dict[str, Any] = {
                "model": model,
                "args": training_args,
                "train_dataset": train_ds,
                "eval_dataset": dev_ds,
                "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
                "compute_metrics": compute_metrics,
                "callbacks": [PeriodicVRAMCleanCallback()],
            }
            if "processing_class" in tr_sig:
                tr_kwargs["processing_class"] = tokenizer
            elif "tokenizer" in tr_sig:
                tr_kwargs["tokenizer"] = tokenizer

            trainer = WeightedSmoothingTrainer(**tr_kwargs)
            trainer.train()

            best_dir = out_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            if froze_huge_emb:
                best_emb = trainer.model.get_input_embeddings()
                if best_emb is not None:
                    best_emb.to(dtype=torch.float32)
            trainer.save_model(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))

            # Export probabilities on P1 Train (original 4900), P1 Dev, P1 Test, and Business Stress Test
            infer_bs = 8 if cur_max_len <= 256 else 4
            tr_logits, tr_probs = predict_backbone_df(
                trainer.model, tokenizer, orig_train_df,
                max_length=cur_max_len, min_context_tokens=cur_min_ctx,
                use_pyvi=use_pyvi, batch_size=infer_bs, use_bf16=use_bf16,
            )
            dv_logits, dv_probs = predict_backbone_df(
                trainer.model, tokenizer, dev_df,
                max_length=cur_max_len, min_context_tokens=cur_min_ctx,
                use_pyvi=use_pyvi, batch_size=infer_bs, use_bf16=use_bf16,
            )
            te_logits, te_probs = predict_backbone_df(
                trainer.model, tokenizer, test_df,
                max_length=cur_max_len, min_context_tokens=cur_min_ctx,
                use_pyvi=use_pyvi, batch_size=infer_bs, use_bf16=use_bf16,
            )
            st_logits, st_probs = predict_backbone_df(
                trainer.model, tokenizer, stress_df,
                max_length=cur_max_len, min_context_tokens=cur_min_ctx,
                use_pyvi=use_pyvi, batch_size=infer_bs, use_bf16=use_bf16,
            )

            np.save(out_dir / "train_logits.npy", tr_logits)
            np.save(out_dir / "train_probs.npy", tr_probs)
            np.save(out_dir / "dev_logits.npy", dv_logits)
            np.save(out_dir / "dev_probs.npy", dv_probs)
            np.save(out_dir / "test_logits.npy", te_logits)
            np.save(out_dir / "test_probs.npy", te_probs)
            np.save(out_dir / "stress_logits.npy", st_logits)
            np.save(out_dir / "stress_probs.npy", st_probs)

            dev_metrics = compute_classification_metrics(
                dev_df["label"].tolist(), [LABELS[i] for i in dv_probs.argmax(axis=1)], probs=dv_probs
            )
            test_metrics = compute_classification_metrics(
                test_df["label"].tolist(), [LABELS[i] for i in te_probs.argmax(axis=1)], probs=te_probs
            )
            stress_metrics = compute_classification_metrics(
                stress_df["label"].tolist(), [LABELS[i] for i in st_probs.argmax(axis=1)], probs=st_probs
            )

            elapsed_min = round((time.perf_counter() - t_start) / 60.0, 2)
            del trainer, model, tokenizer
            peak_vram_mb = cleanup_gpu(logger, f"Finished {model_id}")

            metadata = {
                "model_id": model_id,
                "pretrained_name": pretrained_name,
                "aligned_nli_head": aligned_nli,
                "use_pyvi": use_pyvi,
                "max_length": cur_max_len,
                "min_context_tokens": cur_min_ctx,
                "batch_size": cur_bs,
                "gradient_accumulation_steps": cur_ga,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "label_smoothing": label_smoothing,
                "bf16": use_bf16,
                "fp16": use_fp16,
                "train_rows": len(train_df),
                "elapsed_minutes": elapsed_min,
                "peak_vram_mb": peak_vram_mb,
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "p1_dev": dev_metrics,
                "p1_test": test_metrics,
                "business_stress_test": stress_metrics,
            }
            (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_id": model_id,
                        "model_name": pretrained_name,
                        "max_length": cur_max_len,
                        "min_context_tokens": cur_min_ctx,
                        "use_pyvi": use_pyvi,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            (out_dir / "label_map.json").write_text(
                json.dumps({"labels": list(LABELS), "label2id": LABEL2ID, "id2label": ID2LABEL}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            logger.info(
                "[%s DONE] time=%.2f min | peak_vram=%.1f MB | Dev F1=%.4f | Test F1=%.4f | Stress F1=%.4f",
                model_id,
                elapsed_min,
                peak_vram_mb,
                dev_metrics["macro_f1"],
                test_metrics["macro_f1"],
                stress_metrics["macro_f1"],
            )
            return metadata

        except Exception as exc:
            last_err = exc
            cleanup_gpu(logger, f"{model_id} error cleanup")
            if is_oom_error(exc) and attempt_idx < len(attempts):
                logger.warning("[%s] CUDA OOM on attempt %d: %s -> retrying with smaller config!", model_id, attempt_idx, exc)
                continue
            raise

    raise RuntimeError(f"Training failed for {model_id}: {last_err}")


# ===========================================================================
# STEP 4: B2_V2_COMMERCIAL Fusion (GroupKFold on P1 Dev, 1-stage vs 2-stage)
# ===========================================================================


def fit_temperature_scalar(probs: np.ndarray, y_idx: np.ndarray, *, min_t: float = 0.25, max_t: float = 5.0) -> float:
    def nll(t: float) -> float:
        scaled = apply_temperature_scaling(probs, t)
        p_true = np.clip(scaled[np.arange(len(y_idx)), y_idx], 1e-9, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(min_t, max_t), method="bounded")
    return round(float(res.x), 4)


def predict_with_class_multipliers(probs: np.ndarray, weights: Sequence[float]) -> list[str]:
    scaled = np.asarray(probs, dtype=np.float64) * np.asarray(weights, dtype=np.float64)[None, :]
    return [LABELS[int(i)] for i in scaled.argmax(axis=1)]


def tune_class_weights_on_dev(probs: np.ndarray, y_true: list[str]) -> tuple[list[float], float]:
    """Coordinate grid search for class multipliers strictly on OOF P1 Dev to maximize Macro-F1."""
    best_w = [1.0, 1.0, 1.0]
    best_f1 = compute_classification_metrics(y_true, [LABELS[int(i)] for i in probs.argmax(axis=1)])["macro_f1"]

    grid = np.linspace(0.75, 1.35, 13)
    for w_int in grid:
        for w_ext in grid:
            w = [1.0, float(round(w_int, 3)), float(round(w_ext, 3))]
            preds = predict_with_class_multipliers(probs, w)
            f1 = compute_classification_metrics(y_true, preds)["macro_f1"]
            if f1 > best_f1 + 1e-5:
                best_f1 = f1
                best_w = w
    return best_w, round(float(best_f1), 4)


def _extract_clean_features_for_df(
    df: pd.DataFrame,
    *,
    dense_model_name: str | None,
    nli_model_name: str | None,
    logger: logging.Logger,
    tag: str,
) -> pd.DataFrame:
    """Extract clean evidence features (sim_stat + GPU NLI + numeric/novel-token signals)."""
    contexts = df["context"].fillna("").astype(str).tolist()
    prompts = df["prompt"].fillna("").astype(str).tolist()
    responses = df["response"].fillna("").astype(str).tolist()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sim_ext = SimilarityFeatureExtractor(dense_model_name=dense_model_name, device=device)
    sim_rows = sim_ext.extract_batch(contexts, prompts, responses)
    del sim_ext
    cleanup_gpu(logger, f"Feature sim ({tag})")

    nli_ext = NLISignalExtractor(model_name=nli_model_name, device=device)
    nli_rows = nli_ext.extract_batch(contexts, prompts, responses, batch_size=16)
    del nli_ext
    cleanup_gpu(logger, f"Feature nli ({tag})")

    ent_rows = EntityFeatureExtractor().extract_batch(contexts, responses)

    # Keep clean high-signal subset + full compatibility columns for legacy B2 comparison
    sim_df = pd.DataFrame(sim_rows)
    nli_df = pd.DataFrame(nli_rows)
    ent_df = pd.DataFrame(ent_rows)
    return pd.concat([sim_df.reset_index(drop=True), nli_df.reset_index(drop=True), ent_df.reset_index(drop=True)], axis=1)


def _build_meta_matrix(
    backbone_probs: dict[str, np.ndarray],
    feat_df: pd.DataFrame,
    selected_feature_cols: list[str],
) -> tuple[np.ndarray, list[str]]:
    parts: list[pd.DataFrame] = []
    for name in sorted(backbone_probs.keys()):
        p = np.asarray(backbone_probs[name], dtype=np.float64)
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
        margin = p[:, 1] - p[:, 2]  # intrinsic - extrinsic margin
        hallu_sum = p[:, 1] + p[:, 2]
        parts.append(
            pd.DataFrame(
                {
                    f"{name}_p_no": p[:, 0],
                    f"{name}_p_int": p[:, 1],
                    f"{name}_p_ext": p[:, 2],
                    f"{name}_hallu": hallu_sum,
                    f"{name}_int_ext_margin": margin,
                    f"{name}_entropy": entropy,
                }
            )
        )

    # Cross-backbone ensemble averages (very strong anti-overfit features!)
    avg_p = np.mean([np.asarray(v, dtype=np.float64) for v in backbone_probs.values()], axis=0)
    parts.append(
        pd.DataFrame(
            {
                "ens_p_no": avg_p[:, 0],
                "ens_p_int": avg_p[:, 1],
                "ens_p_ext": avg_p[:, 2],
                "ens_hallu": avg_p[:, 1] + avg_p[:, 2],
                "ens_int_ext_margin": avg_p[:, 1] - avg_p[:, 2],
            }
        )
    )
    parts.append(feat_df[selected_feature_cols].reset_index(drop=True))
    merged = pd.concat(parts, axis=1)
    return merged.to_numpy(dtype=np.float32), list(merged.columns)


class TwoStageMetaModel:
    """Hierarchical 2-stage classifier: Stage 1 (no vs hallucinated), Stage 2 (intrinsic vs extrinsic)."""

    def __init__(self, kind: str = "logreg", c_val: float = 0.5, seed: int = SEED) -> None:
        self.kind = kind
        self.c_val = c_val
        self.seed = seed
        self.stage1: Any = None
        self.stage2: Any = None

    def _make_binary_clf(self) -> Any:
        if self.kind == "lgbm":
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=120,
                learning_rate=0.04,
                max_depth=3,
                num_leaves=7,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                class_weight="balanced",
                random_state=self.seed,
                verbose=-1,
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=self.c_val,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=self.seed,
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> TwoStageMetaModel:
        y_bin = (y != 0).astype(int)  # 0=no, 1=hallucinated
        self.stage1 = self._make_binary_clf()
        self.stage1.fit(X, y_bin)

        mask_h = y != 0
        X_h = X[mask_h]
        y_h = (y[mask_h] == 2).astype(int)  # 0=intrinsic (label 1), 1=extrinsic (label 2)
        self.stage2 = self._make_binary_clf()
        self.stage2.fit(X_h, y_h)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_s1 = self.stage1.predict_proba(X)  # [:, 0]=P(no), [:, 1]=P(hallu)
        p_s2 = self.stage2.predict_proba(X)  # [:, 0]=P(int|hallu), [:, 1]=P(ext|hallu)
        p_no = p_s1[:, 0]
        p_hallu = p_s1[:, 1]
        p_int = p_hallu * p_s2[:, 0]
        p_ext = p_hallu * p_s2[:, 1]
        out = np.stack([p_no, p_int, p_ext], axis=1)
        out = np.clip(out, 1e-7, 1.0)
        return out / out.sum(axis=1, keepdims=True)


def _make_one_stage_clf(kind: str, c_val: float = 0.5, seed: int = SEED) -> Any:
    if kind == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=120,
            learning_rate=0.04,
            max_depth=3,
            num_leaves=7,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c_val,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def evaluate_detailed_metrics(
    df: pd.DataFrame,
    probs: np.ndarray,
    preds: list[str],
) -> dict[str, Any]:
    y_true = df["label"].astype(str).str.strip().str.lower().tolist()
    base = compute_classification_metrics(y_true, preds, probs=probs)
    cm = base["confusion_matrix"]  # rows=true [no, int, ext], cols=pred [no, int, ext]
    total = len(y_true)
    errors = sum(1 for t, p in zip(y_true, preds) if t != p)
    int_ext_errors = int(cm[1][2] + cm[2][1])
    missed_hallu = int(cm[1][0] + cm[2][0])
    total_hallu = max(1, int(sum(cm[1]) + sum(cm[2])))
    false_pos_no = int(cm[0][1] + cm[0][2])
    total_no = max(1, int(sum(cm[0])))

    out = {
        **base,
        "total_errors": errors,
        "error_rate": round(errors / max(1, total), 4),
        "int_ext_confusion_errors": int_ext_errors,
        "missed_hallu_count": missed_hallu,
        "missed_hallu_rate": round(missed_hallu / total_hallu, 4),
        "false_positive_no_count": false_pos_no,
        "false_positive_no_rate": round(false_pos_no / total_no, 4),
    }

    if "case_type" in df.columns:
        by_case: dict[str, dict[str, Any]] = {}
        for ct, sub in df.groupby("case_type"):
            idxs = sub.index.tolist()
            sub_t = [y_true[i] for i in idxs]
            sub_p = [preds[i] for i in idxs]
            correct = sum(1 for a, b in zip(sub_t, sub_p) if a == b)
            by_case[str(ct)] = {
                "correct": correct,
                "total": len(idxs),
                "accuracy": round(correct / max(1, len(idxs)), 4),
            }
        if "is_long_doc" in df.columns:
            long_idxs = df[df["is_long_doc"] == True].index.tolist()  # noqa: E712
            if long_idxs:
                c_long = sum(1 for i in long_idxs if y_true[i] == preds[i])
                by_case["long_doc_gt350w"] = {
                    "correct": c_long,
                    "total": len(long_idxs),
                    "accuracy": round(c_long / len(long_idxs), 4),
                }
        out["by_case_type"] = by_case
    return out


def predict_legacy_b1_xlmr_on_df(df: pd.DataFrame, logger: logging.Logger) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    best_dir = LEGACY_B1_XLMR_DIR / "best"
    cfg = json.loads((LEGACY_B1_XLMR_DIR / "config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(best_dir), local_files_only=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(str(best_dir), local_files_only=True)
    _, probs = predict_backbone_df(
        mdl,
        tok,
        df,
        max_length=int(cfg.get("max_length", 512)),
        min_context_tokens=int(cfg.get("min_context_tokens", 220)),
        use_pyvi=False,
        batch_size=8,
        use_bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )
    del mdl, tok
    cleanup_gpu(logger, "Legacy b1_xlmr stress predict")
    return probs


def run_step4_and_step5(
    *,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    backbone_info: dict[str, dict[str, Any]],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Step 4: Train b2_v2_commercial; Step 5: Side-by-side comparison & report export."""
    B2_V2_OUT_DIR.mkdir(parents=True, exist_ok=True)
    y_dev_str = dev_df["label"].astype(str).str.strip().str.lower().tolist()
    y_dev_idx = np.array([LABEL2ID[y] for y in y_dev_str], dtype=int)
    dev_groups = dev_df["context_hash"].astype(str).to_numpy()

    # 1. Load & temperature-calibrate each available backbone strictly on P1 Dev
    raw_dev_probs: dict[str, np.ndarray] = {}
    raw_test_probs: dict[str, np.ndarray] = {}
    raw_stress_probs: dict[str, np.ndarray] = {}
    cal_dev_probs: dict[str, np.ndarray] = {}
    cal_test_probs: dict[str, np.ndarray] = {}
    cal_stress_probs: dict[str, np.ndarray] = {}
    backbone_temps: dict[str, float] = {}

    # Always include legacy b1_xlmr (existing trained checkpoint, untouched)
    xlmr_dev = np.load(LEGACY_B1_XLMR_DIR / "dev_probs.npy")
    xlmr_test = np.load(LEGACY_B1_XLMR_DIR / "test_probs.npy")
    xlmr_stress = predict_legacy_b1_xlmr_on_df(stress_df, logger)
    raw_dev_probs["b1_xlmr"] = xlmr_dev
    raw_test_probs["b1_xlmr"] = xlmr_test
    raw_stress_probs["b1_xlmr"] = xlmr_stress

    for b_id, b_dir in (("b1_mdeberta_v2", MDEBERTA_OUT_DIR), ("b1_phobert_v2", PHOBERT_OUT_DIR)):
        if (b_dir / "dev_probs.npy").exists() and (b_dir / "test_probs.npy").exists():
            raw_dev_probs[b_id] = np.load(b_dir / "dev_probs.npy")
            raw_test_probs[b_id] = np.load(b_dir / "test_probs.npy")
            raw_stress_probs[b_id] = np.load(b_dir / "stress_probs.npy")

    for b_id in sorted(raw_dev_probs.keys()):
        t_val = fit_temperature_scalar(raw_dev_probs[b_id], y_dev_idx)
        backbone_temps[b_id] = t_val
        cal_dev_probs[b_id] = apply_temperature_scaling(raw_dev_probs[b_id], t_val)
        cal_test_probs[b_id] = apply_temperature_scaling(raw_test_probs[b_id], t_val)
        cal_stress_probs[b_id] = apply_temperature_scaling(raw_stress_probs[b_id], t_val)
        logger.info("[Step 4] Calibrated backbone %s with T=%.4f on P1 Dev", b_id, t_val)

    # 2. Extract clean evidence features (reusing cached dense sim + mDeBERTa NLI extractors)
    legacy_b2_cfg = json.loads((LEGACY_B2_DIR / "config.json").read_text(encoding="utf-8"))
    dense_name = legacy_b2_cfg.get("dense_sim_model")
    nli_name = legacy_b2_cfg.get("nli_model")

    dev_feat_df = _extract_clean_features_for_df(dev_df, dense_model_name=dense_name, nli_model_name=nli_name, logger=logger, tag="P1_Dev")
    test_feat_df = _extract_clean_features_for_df(test_df, dense_model_name=dense_name, nli_model_name=nli_name, logger=logger, tag="P1_Test")
    stress_feat_df = _extract_clean_features_for_df(stress_df, dense_model_name=dense_name, nli_model_name=nli_name, logger=logger, tag="Stress_48")

    # Clean ablation-proven subset: sim_stat + NLI + numeric/novel-token (drops noisy features)
    clean_cols = [
        "semantic_similarity",
        "word_cos_ctx_rsp",
        "char3_cos_ctx_rsp",
        "unigram_coverage",
        "bigram_overlap",
        "novel_token_ratio",
        "max_sent_sim",
        "mean_top2_sent_sim",
        "rsp_to_ctx_ratio",
        "nli_entailment_max",
        "nli_entailment_min",
        "nli_contradiction_max",
        "nli_contradiction_mean",
        "nli_neutral_max",
        "numeric_mismatch",
        "number_overlap_ratio",
        "symbolic_conflict_count",
    ]

    X_dev, meta_cols = _build_meta_matrix(cal_dev_probs, dev_feat_df, clean_cols)
    X_test, _ = _build_meta_matrix(cal_test_probs, test_feat_df, clean_cols)
    X_stress, _ = _build_meta_matrix(cal_stress_probs, stress_feat_df, clean_cols)

    # 3. 5-fold GroupKFold by context_hash on P1 Dev comparing 1-stage vs 2-stage candidates
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_dev, y_dev_idx, groups=dev_groups))

    candidates: list[tuple[str, Any]] = [
        ("one_stage_logreg_c02", lambda: _make_one_stage_clf("logreg", c_val=0.2)),
        ("one_stage_logreg_c05", lambda: _make_one_stage_clf("logreg", c_val=0.5)),
        ("one_stage_lgbm_reg", lambda: _make_one_stage_clf("lgbm")),
        ("two_stage_logreg_c02", lambda: TwoStageMetaModel("logreg", c_val=0.2)),
        ("two_stage_logreg_c05", lambda: TwoStageMetaModel("logreg", c_val=0.5)),
        ("two_stage_lgbm_reg", lambda: TwoStageMetaModel("lgbm")),
    ]

    candidate_results: list[dict[str, Any]] = []
    best_name = ""
    best_score = (-1.0, 1.0)  # (macro_f1, -missed_hallu_rate)
    best_oof_probs = np.zeros_like(xlmr_dev)
    best_fold_models: list[Any] = []

    for cname, factory in candidates:
        oof = np.zeros((len(dev_df), 3), dtype=np.float64)
        fold_models: list[Any] = []
        for tr_i, va_i in splits:
            m = factory()
            m.fit(X_dev[tr_i], y_dev_idx[tr_i])
            oof[va_i] = m.predict_proba(X_dev[va_i])
            fold_models.append(m)

        oof_preds = [LABELS[int(i)] for i in oof.argmax(axis=1)]
        met = evaluate_detailed_metrics(dev_df, oof, oof_preds)
        candidate_results.append(
            {
                "candidate": cname,
                "oof_dev_macro_f1": met["macro_f1"],
                "oof_dev_accuracy": met["accuracy"],
                "oof_dev_ece": met["ece"],
                "oof_dev_int_ext_errors": met["int_ext_confusion_errors"],
                "oof_dev_missed_hallu_rate": met["missed_hallu_rate"],
            }
        )
        logger.info(
            "[Step 4 CV] %-22s | OOF Dev F1=%.4f | Acc=%.4f | ECE=%.4f | int<->ext=%d | miss=%.4f",
            cname,
            met["macro_f1"],
            met["accuracy"],
            met["ece"],
            met["int_ext_confusion_errors"],
            met["missed_hallu_rate"],
        )
        rank_key = (met["macro_f1"], -met["missed_hallu_rate"])
        if rank_key > best_score:
            best_score = rank_key
            best_name = cname
            best_oof_probs = oof
            best_fold_models = fold_models

    # Also evaluate pure calibrated backbone average as a safeguard baseline
    ens_dev_oof = np.mean([cal_dev_probs[k] for k in sorted(cal_dev_probs.keys())], axis=0)
    ens_preds = [LABELS[int(i)] for i in ens_dev_oof.argmax(axis=1)]
    ens_met = evaluate_detailed_metrics(dev_df, ens_dev_oof, ens_preds)
    candidate_results.append(
        {
            "candidate": "calibrated_backbone_avg",
            "oof_dev_macro_f1": ens_met["macro_f1"],
            "oof_dev_accuracy": ens_met["accuracy"],
            "oof_dev_ece": ens_met["ece"],
            "oof_dev_int_ext_errors": ens_met["int_ext_confusion_errors"],
            "oof_dev_missed_hallu_rate": ens_met["missed_hallu_rate"],
        }
    )
    logger.info(
        "[Step 4 CV] %-22s | OOF Dev F1=%.4f | Acc=%.4f | ECE=%.4f | int<->ext=%d | miss=%.4f",
        "calibrated_backbone_avg",
        ens_met["macro_f1"],
        ens_met["accuracy"],
        ens_met["ece"],
        ens_met["int_ext_confusion_errors"],
        ens_met["missed_hallu_rate"],
    )

    # Temperature scaling + class threshold tuning strictly on OOF P1 Dev
    meta_temp = fit_temperature_scalar(best_oof_probs, y_dev_idx)
    cal_oof_dev = apply_temperature_scaling(best_oof_probs, meta_temp)
    class_multipliers, tuned_dev_f1 = tune_class_weights_on_dev(cal_oof_dev, y_dev_str)

    # Predict on P1 Test and Business Stress Test by bagging the 5 GroupKFold models (lowest variance!)
    raw_meta_test = np.mean([fm.predict_proba(X_test) for fm in best_fold_models], axis=0)
    raw_meta_stress = np.mean([fm.predict_proba(X_stress) for fm in best_fold_models], axis=0)

    b2v2_test_probs = apply_temperature_scaling(raw_meta_test, meta_temp)
    b2v2_stress_probs = apply_temperature_scaling(raw_meta_stress, meta_temp)

    b2v2_dev_preds = predict_with_class_multipliers(cal_oof_dev, class_multipliers)
    b2v2_test_preds = predict_with_class_multipliers(b2v2_test_probs, class_multipliers)
    b2v2_stress_preds = predict_with_class_multipliers(b2v2_stress_probs, class_multipliers)

    # Save b2_v2_commercial artifacts
    bundle = {
        "architecture": best_name,
        "fold_models": best_fold_models,
        "feature_columns": meta_cols,
        "clean_feature_cols": clean_cols,
        "backbones": sorted(raw_dev_probs.keys()),
        "backbone_temperatures": backbone_temps,
        "temperature": meta_temp,
        "class_multipliers": class_multipliers,
        "labels": list(LABELS),
        "dense_sim_model": dense_name,
        "nli_model": nli_name,
    }
    joblib.dump(bundle, B2_V2_OUT_DIR / "model.joblib", compress=3)

    dev_ece_before = compute_classification_metrics(y_dev_str, [LABELS[int(i)] for i in best_oof_probs.argmax(axis=1)], probs=best_oof_probs)["ece"]
    dev_ece_after = compute_classification_metrics(y_dev_str, b2v2_dev_preds, probs=cal_oof_dev)["ece"]
    test_ece_before = compute_classification_metrics(test_df["label"].tolist(), [LABELS[int(i)] for i in raw_meta_test.argmax(axis=1)], probs=raw_meta_test)["ece"]
    test_ece_after = compute_classification_metrics(test_df["label"].tolist(), b2v2_test_preds, probs=b2v2_test_probs)["ece"]

    (B2_V2_OUT_DIR / "temperature.json").write_text(
        json.dumps(
            {
                "temperature": meta_temp,
                "backbone_temperatures": backbone_temps,
                "class_multipliers": class_multipliers,
                "dev_ece_before": dev_ece_before,
                "dev_ece_after": dev_ece_after,
                "test_ece_before": test_ece_before,
                "test_ece_after": test_ece_after,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save P1 Test predictions CSV (compatible with src/evaluation/error_analysis.py)
    pred_out = test_df[["id", "context", "prompt", "response", "label", "context_hash"]].copy()
    pred_out["predicted_label"] = b2v2_test_preds
    pred_out["prob_no"] = np.round(b2v2_test_probs[:, 0], 4)
    pred_out["prob_intrinsic"] = np.round(b2v2_test_probs[:, 1], 4)
    pred_out["prob_extrinsic"] = np.round(b2v2_test_probs[:, 2], 4)
    pred_out.to_csv(B2_V2_OUT_DIR / "p1_test_predictions.csv", index=False, encoding="utf-8")

    # Also evaluate legacy b2_evidence on BOTH P1 Test and Business Stress Test (apples-to-apples)
    legacy_b2_bundle = joblib.load(LEGACY_B2_DIR / "model.joblib")
    leg_base_test = pd.DataFrame(xlmr_test, columns=["b1_prob_no", "b1_prob_intrinsic", "b1_prob_extrinsic"])
    leg_X_test = pd.concat([leg_base_test, test_feat_df.reset_index(drop=True)], axis=1)[legacy_b2_bundle["feature_columns"]].to_numpy(dtype=np.float32)
    leg_test_probs = apply_temperature_scaling(legacy_b2_bundle["meta_classifier"].predict_proba(leg_X_test), float(legacy_b2_bundle.get("temperature", 1.0)))
    leg_test_preds = [LABELS[int(i)] for i in leg_test_probs.argmax(axis=1)]

    leg_base_stress = pd.DataFrame(xlmr_stress, columns=["b1_prob_no", "b1_prob_intrinsic", "b1_prob_extrinsic"])
    leg_X_stress = pd.concat([leg_base_stress, stress_feat_df.reset_index(drop=True)], axis=1)[legacy_b2_bundle["feature_columns"]].to_numpy(dtype=np.float32)
    leg_stress_probs = apply_temperature_scaling(legacy_b2_bundle["meta_classifier"].predict_proba(leg_X_stress), float(legacy_b2_bundle.get("temperature", 1.0)))
    leg_stress_preds = [LABELS[int(i)] for i in leg_stress_probs.argmax(axis=1)]

    # Compile Step 5 side-by-side comparison
    comparison: dict[str, dict[str, Any]] = {}
    comparison["b2_evidence"] = {
        "p1_test": evaluate_detailed_metrics(test_df, leg_test_probs, leg_test_preds),
        "business_stress_test": evaluate_detailed_metrics(stress_df, leg_stress_probs, leg_stress_preds),
        "peak_vram_mb": None,
        "notes": "Mốc gốc (B1 XLM-R + LightGBM + Temperature Scaling)",
    }

    if "b1_mdeberta_v2" in raw_test_probs:
        p_t = raw_test_probs["b1_mdeberta_v2"]
        p_s = raw_stress_probs["b1_mdeberta_v2"]
        comparison["b1_mdeberta_v2"] = {
            "p1_test": evaluate_detailed_metrics(test_df, p_t, [LABELS[int(i)] for i in p_t.argmax(axis=1)]),
            "business_stress_test": evaluate_detailed_metrics(stress_df, p_s, [LABELS[int(i)] for i in p_s.argmax(axis=1)]),
            "peak_vram_mb": backbone_info.get("b1_mdeberta_v2", {}).get("peak_vram_mb"),
            "notes": "Backbone 1 mới (mDeBERTa-v3-base NLI warm-start + Hard-Negative)",
        }

    if "b1_phobert_v2" in raw_test_probs:
        p_t = raw_test_probs["b1_phobert_v2"]
        p_s = raw_stress_probs["b1_phobert_v2"]
        comparison["b1_phobert_v2"] = {
            "p1_test": evaluate_detailed_metrics(test_df, p_t, [LABELS[int(i)] for i in p_t.argmax(axis=1)]),
            "business_stress_test": evaluate_detailed_metrics(stress_df, p_s, [LABELS[int(i)] for i in p_s.argmax(axis=1)]),
            "peak_vram_mb": backbone_info.get("b1_phobert_v2", {}).get("peak_vram_mb"),
            "notes": f"Backbone 2 mới (PhoBERT-base-v2, use_pyvi={backbone_info.get('b1_phobert_v2', {}).get('use_pyvi')})",
        }

    comparison["b2_v2_commercial"] = {
        "p1_test": evaluate_detailed_metrics(test_df, b2v2_test_probs, b2v2_test_preds),
        "business_stress_test": evaluate_detailed_metrics(stress_df, b2v2_stress_probs, b2v2_stress_preds),
        "peak_vram_mb": max(
            [v for v in (backbone_info.get("b1_mdeberta_v2", {}).get("peak_vram_mb"), backbone_info.get("b1_phobert_v2", {}).get("peak_vram_mb")) if v is not None] or [0.0]
        ),
        "notes": f"Meta-fusion chọn tốt nhất trên OOF Dev: {best_name} (T={meta_temp}, weights={class_multipliers})",
    }

    b2_v2_meta = {
        "model_id": "b2_v2_commercial",
        "selected_architecture": best_name,
        "backbones_used": sorted(raw_dev_probs.keys()),
        "backbone_temperatures": backbone_temps,
        "temperature": meta_temp,
        "class_multipliers": class_multipliers,
        "tuned_oof_dev_macro_f1": tuned_dev_f1,
        "cv_candidates": candidate_results,
        "p1_test": comparison["b2_v2_commercial"]["p1_test"],
        "business_stress_test": comparison["b2_v2_commercial"]["business_stress_test"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    (B2_V2_OUT_DIR / "metadata.json").write_text(json.dumps(b2_v2_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export experiments/overnight_v2_report.json & .md
    report_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "backbones": backbone_info,
        "b2_v2_cv_candidates": candidate_results,
        "selected_b2_v2_architecture": best_name,
        "comparison": comparison,
    }
    REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Báo cáo Huấn luyện Xuyên đêm ViHallu V2 (`overnight_v2`)",
        "",
        f"- **Thời gian hoàn tất (UTC):** `{report_payload['generated_at']}`",
        f"- **GPU:** `{report_payload['gpu']}` (4 GB VRAM, `num_workers=0`)",
        f"- **Kiến trúc `b2_v2_commercial` được chọn (OOF P1 Dev):** `{best_name}` (backbones: `{', '.join(sorted(raw_dev_probs.keys()))}`, `T={meta_temp}`, `weights={class_multipliers}`)",
        "",
        "## 1. Bảng so sánh trên P1 Test (`n = 1.050`)",
        "",
        "| Mô hình | Macro-F1 | Accuracy | ECE | Tổng lỗi / 1050 | Lỗi `int<->ext` | Bỏ sót ảo giác (`→no`) | Báo động giả (`no→hallu`) | VRAM Peak (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mid in ("b2_evidence", "b1_mdeberta_v2", "b1_phobert_v2", "b2_v2_commercial"):
        if mid not in comparison:
            continue
        m = comparison[mid]["p1_test"]
        vp = comparison[mid]["peak_vram_mb"]
        vp_str = f"{vp:.1f}" if isinstance(vp, (int, float)) else "—"
        md_lines.append(
            f"| `{mid}` | **{m['macro_f1']:.4f}** | {m['accuracy']:.4f} | {m['ece']:.4f} | "
            f"{m['total_errors']}/1050 | {m['int_ext_confusion_errors']} | "
            f"{m['missed_hallu_count']} ({m['missed_hallu_rate']*100:.1f}%) | "
            f"{m['false_positive_no_count']} ({m['false_positive_no_rate']*100:.1f}%) | {vp_str} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Bảng so sánh trên Business Stress Test (`n = 48`, 4 ngành, ≥12 tài liệu dài >350 từ)",
            "",
            "| Mô hình | Macro-F1 | Accuracy | Trung thực (`no`) | Đổi số (`int`) | Đổi nghĩa (`int`) | Bịa điều khoản (`ext`) | Tài liệu dài (>350 từ) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mid in ("b2_evidence", "b1_mdeberta_v2", "b1_phobert_v2", "b2_v2_commercial"):
        if mid not in comparison:
            continue
        s = comparison[mid]["business_stress_test"]
        bc = s.get("by_case_type", {})

        def _fmt_bucket(k: str) -> str:
            b = bc.get(k)
            return f"{b['correct']}/{b['total']} ({b['accuracy']*100:.0f}%)" if b else "—"

        md_lines.append(
            f"| `{mid}` | **{s['macro_f1']:.4f}** | {s['accuracy']:.4f} | "
            f"{_fmt_bucket('trung_thuc')} | {_fmt_bucket('doi_so')} | "
            f"{_fmt_bucket('doi_nghia_khong_so')} | {_fmt_bucket('bia_them_dieu_khoan')} | "
            f"{_fmt_bucket('long_doc_gt350w')} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. So sánh ứng viên Fusion trên OOF P1 Dev (5-fold GroupKFold theo `context_hash`)",
            "",
            "| Ứng viên | OOF Dev Macro-F1 | OOF Dev Acc | OOF Dev ECE | Lỗi `int<->ext` | Bỏ sót ảo giác |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for c in candidate_results:
        md_lines.append(
            f"| `{c['candidate']}` | {c['oof_dev_macro_f1']:.4f} | {c['oof_dev_accuracy']:.4f} | "
            f"{c['oof_dev_ece']:.4f} | {c['oof_dev_int_ext_errors']} | {c['oof_dev_missed_hallu_rate']*100:.1f}% |"
        )

    REPORT_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("[Step 5] Reports exported -> %s & %s", REPORT_MD_PATH, REPORT_JSON_PATH)
    return report_payload


def _prevent_windows_sleep(enable: bool) -> None:
    """Prevent Windows idle sleep while GPU training runs (no permanent OS setting change)."""
    if os.name != "nt":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Overnight V2 Training Pipeline (5 steps).")
    parser.add_argument("--only-step1", action="store_true", help="Only run Step 1 data preparation & stress test.")
    parser.add_argument("--skip-mdeberta", action="store_true", help="Skip Step 2 if already trained.")
    parser.add_argument("--skip-phobert", action="store_true", help="Skip Step 3 if already trained.")
    args = parser.parse_args()

    logger = setup_logger()
    logger.info("================ START OVERNIGHT V2 PIPELINE ================")
    set_seed(SEED)
    _prevent_windows_sleep(True)
    try:
        _run_pipeline(args, logger)
    finally:
        _prevent_windows_sleep(False)
        cleanup_gpu(logger, "Final pipeline exit")


def _run_pipeline(args: argparse.Namespace, logger: logging.Logger) -> None:

    # Load frozen P1 splits
    splits = load_split_dataframes("P1", SPLITS_DIR)
    orig_train_df = splits["train"]
    dev_df = splits["dev"]
    test_df = splits["test"]
    logger.info("Loaded frozen P1 splits: train=%d, dev=%d, test=%d", len(orig_train_df), len(dev_df), len(test_df))

    # STEP 1
    aug_train_df = build_augmented_p1_train(orig_train_df, dev_df, test_df, logger)
    stress_df = build_business_stress_test(logger)
    if args.only_step1:
        logger.info("[--only-step1] Completed Step 1 cleanly.")
        return

    backbone_info: dict[str, dict[str, Any]] = {}

    # STEP 2: b1_mdeberta_v2 (max_length=384, bs=2, ga=8, bf16 + frozen huge embeddings -> ~1.7GB VRAM)
    if args.skip_mdeberta and (MDEBERTA_OUT_DIR / "metadata.json").exists():
        backbone_info["b1_mdeberta_v2"] = json.loads((MDEBERTA_OUT_DIR / "metadata.json").read_text(encoding="utf-8"))
        logger.info("[Step 2] Loaded existing b1_mdeberta_v2 metadata.")
    else:
        mdeb_name, mdeb_local = resolve_mdeberta_source(logger)
        backbone_info["b1_mdeberta_v2"] = train_backbone_model(
            model_id="b1_mdeberta_v2",
            pretrained_name=mdeb_name,
            out_dir=MDEBERTA_OUT_DIR,
            train_df=aug_train_df,
            orig_train_df=orig_train_df,
            dev_df=dev_df,
            test_df=test_df,
            stress_df=stress_df,
            learning_rate=2e-5,
            batch_size=2,
            grad_accum=8,
            max_length=384,
            min_context_tokens=180,
            epochs=4,
            label_smoothing=0.05,
            use_pyvi=False,
            prefer_bf16=True,
            local_files_only=mdeb_local,
            oom_fallback_cfg={"max_length": 320, "batch_size": 1, "grad_accum": 16},
            logger=logger,
        )

    # STEP 3: b1_phobert_v2 (graceful fallback on network/OOM failure)
    if args.skip_phobert and (PHOBERT_OUT_DIR / "metadata.json").exists():
        backbone_info["b1_phobert_v2"] = json.loads((PHOBERT_OUT_DIR / "metadata.json").read_text(encoding="utf-8"))
        logger.info("[Step 3] Loaded existing b1_phobert_v2 metadata.")
    else:
        has_pyvi = False
        try:
            import pyvi  # noqa: F401

            has_pyvi = True
        except ImportError:
            has_pyvi = False
        try:
            backbone_info["b1_phobert_v2"] = train_backbone_model(
                model_id="b1_phobert_v2",
                pretrained_name="vinai/phobert-base-v2",
                out_dir=PHOBERT_OUT_DIR,
                train_df=aug_train_df,
                orig_train_df=orig_train_df,
                dev_df=dev_df,
                test_df=test_df,
                stress_df=stress_df,
                learning_rate=2.5e-5,
                batch_size=4,
                grad_accum=4,
                max_length=256,
                min_context_tokens=110,
                epochs=5,
                label_smoothing=0.05,
                use_pyvi=has_pyvi,
                prefer_bf16=True,
                local_files_only=False,
                oom_fallback_cfg={"max_length": 224, "batch_size": 2, "grad_accum": 8},
                logger=logger,
            )
        except Exception as exc:
            logger.error("[Step 3] b1_phobert_v2 failed (%s); continuing to Step 4 with available backbones!", exc)
            backbone_info["b1_phobert_v2"] = {"status": "failed", "error": str(exc)}
            cleanup_gpu(logger, "Step 3 failure recovery")

    # STEP 4 & STEP 5
    run_step4_and_step5(
        dev_df=dev_df,
        test_df=test_df,
        stress_df=stress_df,
        backbone_info=backbone_info,
        logger=logger,
    )
    logger.info("================ FINISHED OVERNIGHT V2 PIPELINE ================")


if __name__ == "__main__":
    main()
