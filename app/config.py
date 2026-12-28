"""Application configuration loaded from defaults -> settings.json -> environment variables."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
RUNTIME_SETTINGS_PATH: Path = ROOT_DIR / "data" / "settings.json"
MODELS_V2_DIR: Path = ROOT_DIR / "outputs" / "models_v2"
MODELS_V1_DIR: Path = ROOT_DIR / "outputs" / "models"
MIN_SAFETENSORS_BYTES: int = 50 * 1024 * 1024  # 50 MB (reject 135-byte Git LFS pointer files)
VALID_MODELS: tuple[str, ...] = ("v2_commercial", "b2_evidence", "b1_xlmr", "b0_tfidf_svm")


def has_real_safetensors(model_dir: Path, *, min_bytes: int = MIN_SAFETENSORS_BYTES) -> bool:
    """Return True only when `model.safetensors` exists and is > 50 MB (not a Git LFS pointer)."""
    sf_path = model_dir / "model.safetensors"
    try:
        return sf_path.is_file() and sf_path.stat().st_size > min_bytes
    except OSError:
        return False


def _resolve_repo_path(raw: str | Path) -> Path:
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return p
    return ROOT_DIR / p


def is_b1_xlmr_available(models_dir: Path = MODELS_V1_DIR) -> bool:
    """Check whether `b1_xlmr/best` has config.json and a real >50 MB `model.safetensors`."""
    best_dir = models_dir / "b1_xlmr" / "best"
    return (best_dir / "config.json").is_file() and has_real_safetensors(best_dir)


def is_b2_evidence_available(models_dir: Path = MODELS_V1_DIR) -> bool:
    """Check whether `b2_evidence` bundle and its underlying `b1_xlmr` safetensors are real."""
    return (models_dir / "b2_evidence" / "model.joblib").is_file() and is_b1_xlmr_available(models_dir)


def is_v2_commercial_available(v2_dir: Path = MODELS_V2_DIR) -> bool:
    """Check whether V2 Commercial meta bundle + both best folds have real >50 MB safetensors."""
    if not (v2_dir / "meta_v2_bundle.joblib").is_file():
        return False
    sum_a = v2_dir / "backbone_a_mdeberta" / "oof_summary.json"
    if not sum_a.is_file():
        return False
    bb_b_candidates = sorted(v2_dir.glob("backbone_b_*/oof_summary.json"))
    if not bb_b_candidates:
        return False
    try:
        raw_a = json.loads(sum_a.read_text(encoding="utf-8")).get("best_fold_dir", "")
        raw_b = json.loads(bb_b_candidates[0].read_text(encoding="utf-8")).get("best_fold_dir", "")
        if not raw_a or not raw_b:
            return False
        a_dir = _resolve_repo_path(raw_a)
        b_dir = _resolve_repo_path(raw_b)
        return (
            (a_dir / "config.json").is_file()
            and has_real_safetensors(a_dir)
            and (b_dir / "config.json").is_file()
            and has_real_safetensors(b_dir)
        )
    except Exception:
        return False

# Safe built-in defaults (RTX 3050 4GB VRAM, single-port local server)
_DEFAULTS: dict[str, Any] = {
    "DEFAULT_MODEL": "b2_evidence",
    "DEVICE": "cuda",
    "HOST": "127.0.0.1",
    "PORT": 8055,
    "WORKERS": 1,
    "DB_PATH": "data/app.db",
    "MODELS_DIR": "outputs/models",
    "STATIC_DIR": "app/static",
    "COMPARISON_PATH": "experiments/model_comparison.json",
    "GPU_BATCH_SIZE": 4,
    "HIGH_CONF_THRESHOLD": 0.85,
    "LOW_CONF_THRESHOLD": 0.60,
    "VERIGROUND_API_KEY": "",
    "VIHALLU_API_KEY": "",
    "REQUIRE_API_KEY": False,
    "SESSION_COOKIE_NAME": "veriground_session",
    "SESSION_TTL_HOURS": 168,
    "DEFAULT_ADMIN_EMAIL": "admin@veriground.vn",
    "DEFAULT_ADMIN_PASSWORD": "VeriGround@2026",
}


def _read_settings_json(settings_path: Path) -> dict[str, Any]:
    if not settings_path.exists():
        return {}
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _get_str(key: str, file_cfg: dict[str, Any]) -> str:
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    if key in file_cfg and file_cfg[key] is not None and str(file_cfg[key]).strip() != "":
        return str(file_cfg[key]).strip()
    return str(_DEFAULTS[key])


def _get_int(key: str, file_cfg: dict[str, Any], *, min_value: int = 1) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        raw = file_cfg.get(key, _DEFAULTS[key])
    try:
        val = int(raw)
        return val if val >= min_value else int(_DEFAULTS[key])
    except (TypeError, ValueError):
        return int(_DEFAULTS[key])


def _get_float(
    key: str,
    file_cfg: dict[str, Any],
    *,
    min_value: float = 0.0,
    max_value: float = 1.0,
) -> float:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        raw = file_cfg.get(key, _DEFAULTS[key])
    try:
        val = float(raw)
        return val if min_value <= val <= max_value else float(_DEFAULTS[key])
    except (TypeError, ValueError):
        return float(_DEFAULTS[key])


def _get_bool(
    env_keys: tuple[str, ...],
    file_keys: tuple[str, ...],
    file_cfg: dict[str, Any],
    *,
    default: bool = False,
) -> bool:
    for key in env_keys:
        raw_env = os.getenv(key)
        if raw_env is not None and raw_env.strip() != "":
            val = raw_env.strip().lower()
            if val in {"1", "true", "yes", "on"}:
                return True
            if val in {"0", "false", "no", "off"}:
                return False
    for key in file_keys:
        if key in file_cfg and file_cfg[key] is not None:
            raw_file = file_cfg[key]
            if isinstance(raw_file, bool):
                return raw_file
            val = str(raw_file).strip().lower()
            if val in {"1", "true", "yes", "on"}:
                return True
            if val in {"0", "false", "no", "off"}:
                return False
    return default


@dataclass(frozen=True)
class AppConfig:
    default_model: str = "b2_evidence"
    device: str = "cuda"
    host: str = "127.0.0.1"
    port: int = 8055
    workers: int = 1
    db_path: str = "data/app.db"
    models_dir: str = "outputs/models"
    static_dir: str = "app/static"
    comparison_path: str = "experiments/model_comparison.json"
    gpu_batch_size: int = 4
    high_conf_threshold: float = 0.85
    low_conf_threshold: float = 0.60
    api_key: str = ""
    require_api_key: bool = False
    session_cookie_name: str = "veriground_session"
    session_ttl_hours: int = 168
    default_admin_email: str = "admin@veriground.vn"
    default_admin_password: str = "VeriGround@2026"

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (ROOT_DIR / p)

    @property
    def db_file(self) -> Path:
        return self.resolve_path(self.db_path)

    @property
    def models_path(self) -> Path:
        return self.resolve_path(self.models_dir)

    @property
    def static_path(self) -> Path:
        return self.resolve_path(self.static_dir)

    @property
    def comparison_file(self) -> Path:
        return self.resolve_path(self.comparison_path)


def load_config(settings_file: str | Path | None = None) -> AppConfig:
    """Load configuration with precedence: defaults < settings.json < environment variables."""
    if settings_file is not None:
        cfg_path = Path(settings_file)
    else:
        env_settings = os.getenv("SETTINGS_PATH", "").strip()
        cfg_path = Path(env_settings) if env_settings else (ROOT_DIR / "settings.json")
    if not cfg_path.is_absolute():
        cfg_path = ROOT_DIR / cfg_path

    file_cfg = _read_settings_json(cfg_path)

    device = _get_str("DEVICE", file_cfg).lower()
    if device not in {"cuda", "cpu", "auto"}:
        device = "cuda"

    high_conf = _get_float("HIGH_CONF_THRESHOLD", file_cfg, min_value=0.05, max_value=0.99)
    low_conf = _get_float("LOW_CONF_THRESHOLD", file_cfg, min_value=0.01, max_value=0.98)
    if low_conf > high_conf:
        low_conf = min(high_conf, float(_DEFAULTS["LOW_CONF_THRESHOLD"]))

    raw_api_key = os.getenv("VERIGROUND_API_KEY") or os.getenv("VIHALLU_API_KEY")
    if raw_api_key is None or raw_api_key.strip() == "":
        raw_api_key = str(
            file_cfg.get("api_key")
            or file_cfg.get("VERIGROUND_API_KEY")
            or file_cfg.get("VIHALLU_API_KEY")
            or ""
        ).strip()
    else:
        raw_api_key = raw_api_key.strip()

    require_api_key = _get_bool(
        ("VERIGROUND_REQUIRE_API_KEY", "VIHALLU_REQUIRE_API_KEY", "REQUIRE_API_KEY"),
        ("REQUIRE_API_KEY", "require_api_key", "VERIGROUND_REQUIRE_API_KEY", "VIHALLU_REQUIRE_API_KEY"),
        file_cfg,
        default=bool(_DEFAULTS["REQUIRE_API_KEY"]),
    )

    return AppConfig(
        default_model=_get_str("DEFAULT_MODEL", file_cfg),
        device=device,
        host=_get_str("HOST", file_cfg),
        port=_get_int("PORT", file_cfg, min_value=1),
        workers=_get_int("WORKERS", file_cfg, min_value=1),
        db_path=_get_str("DB_PATH", file_cfg),
        models_dir=_get_str("MODELS_DIR", file_cfg),
        static_dir=_get_str("STATIC_DIR", file_cfg),
        comparison_path=_get_str("COMPARISON_PATH", file_cfg),
        gpu_batch_size=_get_int("GPU_BATCH_SIZE", file_cfg, min_value=1),
        high_conf_threshold=high_conf,
        low_conf_threshold=low_conf,
        api_key=raw_api_key,
        require_api_key=require_api_key,
        session_cookie_name=_get_str("SESSION_COOKIE_NAME", file_cfg),
        session_ttl_hours=_get_int("SESSION_TTL_HOURS", file_cfg, min_value=1),
        default_admin_email=_get_str("DEFAULT_ADMIN_EMAIL", file_cfg).lower(),
        default_admin_password=_get_str("DEFAULT_ADMIN_PASSWORD", file_cfg),
    )


settings: AppConfig = load_config()

# Exported module-level constants for concise imports
DEFAULT_MODEL: str = settings.default_model
DEVICE: str = settings.device
HOST: str = settings.host
PORT: int = settings.port
WORKERS: int = settings.workers
DB_PATH: str = settings.db_path
HIGH_CONF_THRESHOLD: float = settings.high_conf_threshold
LOW_CONF_THRESHOLD: float = settings.low_conf_threshold
REQUIRE_API_KEY: bool = settings.require_api_key
SESSION_COOKIE_NAME: str = settings.session_cookie_name
SESSION_TTL_HOURS: int = settings.session_ttl_hours
DEFAULT_ADMIN_EMAIL: str = settings.default_admin_email
DEFAULT_ADMIN_PASSWORD: str = settings.default_admin_password

RUNTIME_SETTINGS_DEFAULTS: dict[str, Any] = {
    "default_model": "v2_commercial" if is_v2_commercial_available() else (DEFAULT_MODEL if DEFAULT_MODEL in VALID_MODELS else "b2_evidence"),
    "auto_decision_threshold": round(float(HIGH_CONF_THRESHOLD), 2),
    "enable_guardrails": True,
    "enable_long_doc_retrieval": True,
    "long_doc_word_threshold": 220,
    "enable_cache": True,
    "require_api_key": bool(REQUIRE_API_KEY),
    "show_advanced_metrics": False,
}


def normalize_runtime_settings(
    raw: dict[str, Any] | None,
    *,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and normalize runtime settings dictionary."""
    merged = dict(RUNTIME_SETTINGS_DEFAULTS)
    if isinstance(base, dict):
        merged.update(base)
    if isinstance(raw, dict):
        for key in RUNTIME_SETTINGS_DEFAULTS:
            if key in raw and raw[key] is not None:
                merged[key] = raw[key]

    model_val = str(merged.get("default_model", "b2_evidence")).strip()
    if model_val not in VALID_MODELS:
        raise ValueError(f"Mô hình không hợp lệ: '{model_val}'. Hỗ trợ: {', '.join(VALID_MODELS)}.")

    try:
        thr_val = float(merged.get("auto_decision_threshold", 0.85))
    except (TypeError, ValueError) as exc:
        raise ValueError("Ngưỡng tự động chốt phải là số thực từ 0.50 đến 0.95.") from exc
    if not (0.50 <= thr_val <= 0.95):
        raise ValueError("Ngưỡng tự động chốt phải nằm trong khoảng 0.50 đến 0.95.")

    try:
        ld_words = int(merged.get("long_doc_word_threshold", 220))
    except (TypeError, ValueError) as exc:
        raise ValueError("Ngưỡng số từ tài liệu dài phải là số nguyên từ 100 đến 1000.") from exc
    if not (100 <= ld_words <= 1000):
        raise ValueError("Ngưỡng số từ tài liệu dài phải nằm trong khoảng 100 đến 1000.")

    def _as_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(v)
        return str(v).strip().lower() in {"1", "true", "yes", "on"}

    return {
        "default_model": model_val,
        "auto_decision_threshold": round(thr_val, 2),
        "enable_guardrails": _as_bool(merged.get("enable_guardrails", True)),
        "enable_long_doc_retrieval": _as_bool(merged.get("enable_long_doc_retrieval", True)),
        "long_doc_word_threshold": ld_words,
        "enable_cache": _as_bool(merged.get("enable_cache", True)),
        "require_api_key": _as_bool(merged.get("require_api_key", False)),
        "show_advanced_metrics": _as_bool(merged.get("show_advanced_metrics", False)),
    }


def _pick_fallback_default_model() -> str:
    if is_v2_commercial_available():
        return "v2_commercial"
    if is_b2_evidence_available():
        return "b2_evidence"
    if is_b1_xlmr_available():
        return "b1_xlmr"
    return "b0_tfidf_svm"


def load_runtime_settings(path: Path = RUNTIME_SETTINGS_PATH) -> dict[str, Any]:
    """Load `data/settings.json`, auto-creating defaults if missing & safely falling back if weights absent."""
    if not path.exists():
        cfg = normalize_runtime_settings(None)
        save_runtime_settings(cfg, path=path)
    else:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            cfg = normalize_runtime_settings(raw if isinstance(raw, dict) else None)
        except Exception:
            cfg = normalize_runtime_settings(None)
    dm = cfg.get("default_model")
    if dm == "v2_commercial" and not is_v2_commercial_available():
        cfg["default_model"] = _pick_fallback_default_model()
    elif dm == "b2_evidence" and not is_b2_evidence_available():
        cfg["default_model"] = _pick_fallback_default_model()
    elif dm == "b1_xlmr" and not is_b1_xlmr_available():
        cfg["default_model"] = _pick_fallback_default_model()
    return cfg


def save_runtime_settings(
    updates: dict[str, Any],
    *,
    path: Path = RUNTIME_SETTINGS_PATH,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and atomically persist runtime settings to `data/settings.json`."""
    normalized = normalize_runtime_settings(updates, base=base)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)
    return normalized
