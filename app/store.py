"""Lightweight SQLite persistence for verification history, feedback, and exact SHA-256 cache."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _current_usage_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class AppStore:
    """Single SQLite store (`data/app.db`) for history, feedback, and SHA-256 response cache."""

    def __init__(self, db_path: str | Path = "data/app.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS verify_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS verify_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cache_key TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    context TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    decision TEXT NOT NULL DEFAULT 'auto',
                    decision_reason TEXT NOT NULL DEFAULT '',
                    probs_json TEXT NOT NULL,
                    signals_json TEXT NOT NULL,
                    claims_json TEXT NOT NULL DEFAULT '[]',
                    elapsed_ms REAL NOT NULL,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Lightweight non-destructive migration for existing data/app.db tables
            existing_cols = {
                row["name"] for row in cur.execute("PRAGMA table_info(verify_history)").fetchall()
            }
            if "decision" not in existing_cols:
                cur.execute(
                    "ALTER TABLE verify_history ADD COLUMN decision TEXT NOT NULL DEFAULT 'auto'"
                )
            if "decision_reason" not in existing_cols:
                cur.execute(
                    "ALTER TABLE verify_history ADD COLUMN decision_reason TEXT NOT NULL DEFAULT ''"
                )
            if "claims_json" not in existing_cols:
                cur.execute(
                    "ALTER TABLE verify_history ADD COLUMN claims_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "corrected_label" not in existing_cols:
                cur.execute(
                    "ALTER TABLE verify_history ADD COLUMN corrected_label TEXT"
                )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_created ON verify_history (id DESC)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    history_id INTEGER,
                    model_id TEXT,
                    context TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    corrected_label TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            fb_cols = {
                row["name"] for row in cur.execute("PRAGMA table_info(feedback)").fetchall()
            }
            if "corrected_label" not in fb_cols:
                cur.execute("ALTER TABLE feedback ADD COLUMN corrected_label TEXT")
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_history_id ON feedback (history_id)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    plan TEXT NOT NULL DEFAULT 'starter',
                    monthly_quota INTEGER NOT NULL DEFAULT 1000,
                    rate_limit_rpm INTEGER NOT NULL DEFAULT 60,
                    used_this_month INTEGER NOT NULL DEFAULT 0,
                    usage_month TEXT NOT NULL,
                    total_requests INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys (key_hash)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    organization TEXT,
                    role TEXT NOT NULL DEFAULT 'member',
                    password_hash TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_users_email ON users (email)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS user_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    remember_me INTEGER NOT NULL DEFAULT 0,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions (user_id)"
            )
            self._conn.commit()

    CACHE_KEY_VERSION = "v3_longsem2"

    @classmethod
    def make_cache_key(
        cls,
        model_id: str,
        context: str,
        prompt: str,
        response: str,
        *,
        config_sig: str = "",
    ) -> str:
        """Compute deterministic versioned cache key for `(model_id, config_sig, context, prompt, response)`."""
        prefix = f"{cls.CACHE_KEY_VERSION}:{model_id}:{config_sig}" if config_sig else f"{cls.CACHE_KEY_VERSION}:{model_id}"
        raw = f"{prefix}\x1f{context}\x1f{prompt}\x1f{response}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_cache(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT result_json FROM verify_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["result_json"])
        except Exception:
            return None

    def set_cache(self, cache_key: str, model_id: str, result: dict[str, Any]) -> None:
        payload = json.dumps(result, ensure_ascii=False)
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO verify_cache (cache_key, model_id, result_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    model_id = excluded.model_id,
                    result_json = excluded.result_json,
                    created_at = excluded.created_at
                """,
                (cache_key, model_id, payload, now),
            )
            self._conn.commit()

    def add_history(
        self,
        *,
        cache_key: str,
        context: str,
        prompt: str,
        response: str,
        result: dict[str, Any],
        cache_hit: bool = False,
    ) -> int:
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO verify_history (
                    cache_key, model_id, context, prompt, response,
                    label, confidence, decision, decision_reason,
                    probs_json, signals_json, claims_json,
                    elapsed_ms, cache_hit, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    str(result["model_id"]),
                    context,
                    prompt,
                    response,
                    str(result["label"]),
                    float(result["confidence"]),
                    str(result.get("decision", "auto")),
                    str(result.get("decision_reason", "")),
                    json.dumps(result["probs"], ensure_ascii=False),
                    json.dumps(result["signals"], ensure_ascii=False),
                    json.dumps(result.get("claims", []), ensure_ascii=False),
                    float(result["elapsed_ms"]),
                    1 if cache_hit else 0,
                    now,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_history(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        filter_mode: str = "all",
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))
        mode = (filter_mode or "all").strip().lower()

        where_clause = ""
        if mode == "pending_review":
            where_clause = (
                "WHERE h.decision IN ('needs_review', 'abstain') "
                "AND NOT EXISTS (SELECT 1 FROM feedback f2 WHERE f2.history_id = h.id)"
            )
        elif mode == "hallucinated":
            where_clause = "WHERE h.label IN ('intrinsic', 'extrinsic')"
        elif mode == "reviewed":
            where_clause = "WHERE EXISTS (SELECT 1 FROM feedback f2 WHERE f2.history_id = h.id)"

        query = f"""
            SELECT h.id, h.cache_key, h.model_id, h.context, h.prompt, h.response,
                   h.label, h.confidence, h.decision, h.decision_reason,
                   h.probs_json, h.signals_json, h.claims_json,
                   h.elapsed_ms, h.cache_hit, h.created_at,
                   (
                       SELECT f.id FROM feedback f
                       WHERE f.history_id = h.id
                       ORDER BY f.id DESC LIMIT 1
                   ) AS feedback_id,
                   (
                       SELECT f.corrected_label FROM feedback f
                       WHERE f.history_id = h.id
                       ORDER BY f.id DESC LIMIT 1
                   ) AS feedback_label
            FROM verify_history h
            {where_clause}
            ORDER BY h.id DESC
            LIMIT ? OFFSET ?
        """
        with self._lock:
            rows = self._conn.execute(query, (safe_limit, safe_offset)).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            conf = float(r["confidence"])
            dec = r["decision"]
            dec_reason = r["decision_reason"]
            if not dec_reason:
                if conf >= 0.85:
                    dec = dec or "auto"
                    dec_reason = "Độ tin cậy cao — chốt tự động"
                elif conf >= 0.60:
                    dec = "needs_review" if not dec or dec == "auto" else dec
                    dec_reason = "Vùng giáp ranh — khuyến nghị người duyệt"
                else:
                    dec = "abstain" if not dec or dec == "auto" else dec
                    dec_reason = "Chưa đủ căn cứ — không tự động chốt"
            fb_id = r["feedback_id"]
            out.append(
                {
                    "id": r["id"],
                    "cache_key": r["cache_key"],
                    "model_id": r["model_id"],
                    "context": r["context"],
                    "prompt": r["prompt"],
                    "response": r["response"],
                    "label": r["label"],
                    "confidence": conf,
                    "decision": dec,
                    "decision_reason": dec_reason,
                    "probs": json.loads(r["probs_json"]),
                    "signals": json.loads(r["signals_json"]),
                    "claims": json.loads(r["claims_json"] or "[]"),
                    "elapsed_ms": r["elapsed_ms"],
                    "cache_hit": bool(r["cache_hit"]),
                    "created_at": r["created_at"],
                    "reviewed": fb_id is not None,
                    "feedback_id": int(fb_id) if fb_id is not None else None,
                    "feedback_label": r["feedback_label"],
                }
            )
        return out

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_checks,
                    SUM(CASE WHEN label IN ('intrinsic', 'extrinsic') THEN 1 ELSE 0 END) AS hallucination_count,
                    SUM(CASE WHEN label = 'no' THEN 1 ELSE 0 END) AS cnt_no,
                    SUM(CASE WHEN label = 'intrinsic' THEN 1 ELSE 0 END) AS cnt_intrinsic,
                    SUM(CASE WHEN label = 'extrinsic' THEN 1 ELSE 0 END) AS cnt_extrinsic,
                    AVG(elapsed_ms) AS avg_elapsed_ms
                FROM verify_history
                """
            ).fetchone()
            pending_row = self._conn.execute(
                """
                SELECT COUNT(*) AS pending_cnt
                FROM verify_history h
                WHERE h.decision IN ('needs_review', 'abstain')
                  AND NOT EXISTS (SELECT 1 FROM feedback f WHERE f.history_id = h.id)
                """
            ).fetchone()
            reviewed_row = self._conn.execute(
                """
                SELECT COUNT(*) AS reviewed_cnt
                FROM verify_history h
                WHERE EXISTS (SELECT 1 FROM feedback f WHERE f.history_id = h.id)
                """
            ).fetchone()
            lat_rows = self._conn.execute(
                """
                SELECT elapsed_ms
                FROM verify_history
                WHERE cache_hit = 0 AND elapsed_ms >= 1.0 AND elapsed_ms <= 3000.0
                ORDER BY elapsed_ms ASC
                """
            ).fetchall()

        total = int(row["total_checks"] or 0)
        hallu = int(row["hallucination_count"] or 0)
        rate = round(hallu / total, 4) if total > 0 else 0.0
        avg_ms = round(float(row["avg_elapsed_ms"] or 0.0), 2)
        pending = int(pending_row["pending_cnt"] or 0)
        reviewed = int(reviewed_row["reviewed_cnt"] or 0)

        lat_vals = [float(r["elapsed_ms"]) for r in lat_rows]
        if lat_vals:
            mid = len(lat_vals) // 2
            if len(lat_vals) % 2 == 1:
                p50_ms = round(lat_vals[mid], 2)
            else:
                p50_ms = round((lat_vals[mid - 1] + lat_vals[mid]) / 2.0, 2)
        else:
            p50_ms = avg_ms

        return {
            "total_checks": total,
            "hallucination_count": hallu,
            "hallucination_rate": rate,
            "pending_review_count": pending,
            "reviewed_count": reviewed,
            "avg_elapsed_ms": avg_ms,
            "p50_elapsed_ms": p50_ms,
            "label_breakdown": {
                "no": int(row["cnt_no"] or 0),
                "intrinsic": int(row["cnt_intrinsic"] or 0),
                "extrinsic": int(row["cnt_extrinsic"] or 0),
            },
        }

    def add_feedback(
        self,
        *,
        context: str,
        prompt: str,
        response: str,
        predicted_label: str,
        corrected_label: str | None = None,
        history_id: int | None = None,
        model_id: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        clean_pred = predicted_label.strip().lower()
        clean_corr = (corrected_label or "").strip().lower()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO feedback (
                    history_id, model_id, context, prompt, response,
                    predicted_label, corrected_label, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    history_id,
                    model_id,
                    context,
                    prompt,
                    response,
                    clean_pred,
                    clean_corr,
                    notes,
                    now,
                ),
            )
            if history_id is not None:
                self._conn.execute(
                    "UPDATE verify_history SET corrected_label = ? WHERE id = ?",
                    (clean_corr or None, history_id),
                )
            self._conn.commit()
            fb_id = int(cur.lastrowid)
        return {
            "id": fb_id,
            "status": "accepted",
            "corrected_label": clean_corr or None,
            "created_at": now,
        }

    def flag_history_for_review(
        self,
        check_id: int,
        reason: str = "Người dùng gửi duyệt thủ công",
    ) -> dict[str, Any] | None:
        """Mark an existing history record as `needs_review` so it enters the review queue."""
        safe_id = int(check_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT id, decision, decision_reason FROM verify_history WHERE id = ?",
                (safe_id,),
            ).fetchone()
            if row is None:
                return None
            current_decision = (row["decision"] or "auto").strip().lower()
            if current_decision == "auto" or not current_decision:
                self._conn.execute(
                    """
                    UPDATE verify_history
                    SET decision = 'needs_review', decision_reason = ?
                    WHERE id = ?
                    """,
                    (reason, safe_id),
                )
                self._conn.commit()
            elif current_decision != "needs_review":
                self._conn.execute(
                    """
                    UPDATE verify_history
                    SET decision = 'needs_review',
                        decision_reason = CASE
                            WHEN decision_reason IS NULL OR decision_reason = '' THEN ?
                            ELSE decision_reason
                        END
                    WHERE id = ?
                    """,
                    (reason, safe_id),
                )
                self._conn.commit()
        return {
            "ok": True,
            "check_id": safe_id,
            "decision": "needs_review",
        }

    def export_retrain_rows(self, scope: str = "incorrect") -> list[dict[str, Any]]:
        clean_scope = (scope or "incorrect").strip().lower()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    f.id AS feedback_id,
                    f.history_id,
                    f.context,
                    f.prompt,
                    f.response,
                    f.predicted_label,
                    f.corrected_label,
                    f.notes,
                    f.created_at,
                    h.confidence,
                    h.decision
                FROM feedback f
                LEFT JOIN verify_history h ON h.id = f.history_id
                ORDER BY f.id DESC
                """
            ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            pred = (r["predicted_label"] or "").strip().lower()
            corr = (r["corrected_label"] or "").strip().lower()
            is_correct = bool(corr and corr == pred)
            fb_status = "correct" if is_correct else "incorrect"
            if clean_scope == "incorrect" and fb_status != "incorrect":
                continue
            out.append(
                {
                    "check_id": r["history_id"] if r["history_id"] is not None else r["feedback_id"],
                    "context": r["context"] or "",
                    "prompt": r["prompt"] or "",
                    "response": r["response"] or "",
                    "predicted_label": pred,
                    "confidence": round(float(r["confidence"]), 4) if r["confidence"] is not None else "",
                    "decision": r["decision"] or "",
                    "feedback": fb_status,
                    "corrected_label": corr,
                    "created_at": r["created_at"] or "",
                }
            )
        return out

    # ---------- Multi-tenant API Keys, Quota & Metering ----------

    @staticmethod
    def hash_api_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    @staticmethod
    def _serialize_api_key_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "name": row["name"],
            "key_prefix": row["key_prefix"],
            "plan": row["plan"],
            "monthly_quota": int(row["monthly_quota"]),
            "rate_limit_rpm": int(row["rate_limit_rpm"]),
            "used_this_month": int(row["used_this_month"]),
            "usage_month": row["usage_month"],
            "total_requests": int(row["total_requests"]),
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
            "last_used_at": row["last_used_at"],
        }

    def create_api_key(
        self,
        *,
        name: str,
        plan: str = "starter",
        monthly_quota: int = 1000,
        rate_limit_rpm: int = 60,
    ) -> dict[str, Any]:
        raw_key = f"vg_live_{secrets.token_hex(16)}"
        key_prefix = f"{raw_key[:16]}..."
        key_hash = self.hash_api_key(raw_key)
        clean_plan = (plan or "starter").strip().lower()
        if clean_plan not in {"starter", "pro", "enterprise"}:
            clean_plan = "starter"
        safe_quota = max(1, int(monthly_quota))
        safe_rpm = max(1, int(rate_limit_rpm))
        now = _utc_now_iso()
        month = _current_usage_month()

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO api_keys (
                    name, key_prefix, key_hash, plan,
                    monthly_quota, rate_limit_rpm,
                    used_this_month, usage_month, total_requests,
                    is_active, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, 0, 1, ?, NULL)
                """,
                (name.strip(), key_prefix, key_hash, clean_plan, safe_quota, safe_rpm, month, now),
            )
            self._conn.commit()
            key_id = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()

        data = self._serialize_api_key_row(row)
        data["api_key"] = raw_key
        return data

    def list_api_keys(self) -> list[dict[str, Any]]:
        month = _current_usage_month()
        with self._lock:
            self._conn.execute(
                "UPDATE api_keys SET used_this_month = 0, usage_month = ? WHERE usage_month != ?",
                (month, month),
            )
            self._conn.commit()
            rows = self._conn.execute("SELECT * FROM api_keys ORDER BY id DESC").fetchall()
        return [self._serialize_api_key_row(r) for r in rows]

    def toggle_api_key(self, key_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM api_keys WHERE id = ?", (int(key_id),)).fetchone()
            if row is None:
                return None
            new_state = 0 if int(row["is_active"]) == 1 else 1
            self._conn.execute(
                "UPDATE api_keys SET is_active = ? WHERE id = ?",
                (new_state, int(key_id)),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM api_keys WHERE id = ?", (int(key_id),)).fetchone()
        return self._serialize_api_key_row(updated)

    def get_api_key_by_raw(self, raw_key: str) -> dict[str, Any] | None:
        key_hash = self.hash_api_key(raw_key)
        month = _current_usage_month()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
            if row is None:
                return None
            if row["usage_month"] != month:
                self._conn.execute(
                    "UPDATE api_keys SET used_this_month = 0, usage_month = ? WHERE id = ?",
                    (month, int(row["id"])),
                )
                self._conn.commit()
                row = self._conn.execute(
                    "SELECT * FROM api_keys WHERE id = ?",
                    (int(row["id"]),),
                ).fetchone()
        return self._serialize_api_key_row(row)

    def record_api_key_usage(self, key_id: int, units: int = 1) -> dict[str, Any] | None:
        safe_units = max(1, int(units))
        month = _current_usage_month()
        now = _utc_now_iso()
        with self._lock:
            row = self._conn.execute("SELECT * FROM api_keys WHERE id = ?", (int(key_id),)).fetchone()
            if row is None:
                return None
            current_used = 0 if row["usage_month"] != month else int(row["used_this_month"])
            new_used = current_used + safe_units
            new_total = int(row["total_requests"]) + safe_units
            self._conn.execute(
                """
                UPDATE api_keys
                SET used_this_month = ?, usage_month = ?, total_requests = ?, last_used_at = ?
                WHERE id = ?
                """,
                (new_used, month, new_total, now, int(key_id)),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM api_keys WHERE id = ?", (int(key_id),)).fetchone()
        return self._serialize_api_key_row(updated)

    # ---------- User Authentication & Sessions ----------

    @staticmethod
    def hash_password(password: str, *, iterations: int = 120_000) -> str:
        salt = secrets.token_hex(16)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        ).hex()
        return f"pbkdf2_sha256${iterations}${salt}${dk}"

    @staticmethod
    def verify_password(password: str, stored_hash: str) -> bool:
        try:
            algo, iter_str, salt, expected_dk = stored_hash.split("$", 3)
            if algo != "pbkdf2_sha256":
                return False
            iterations = int(iter_str)
            actual_dk = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                salt.encode("utf-8"),
                iterations,
            ).hex()
            return hmac.compare_digest(actual_dk, expected_dk)
        except Exception:
            return False

    @staticmethod
    def compute_initials(full_name: str) -> str:
        parts = [p for p in (full_name or "").strip().split() if p]
        if not parts:
            return "VH"
        if len(parts) == 1:
            return parts[0][:2].upper()
        return (parts[0][0] + parts[-1][0]).upper()

    @classmethod
    def _serialize_user_row(cls, row: sqlite3.Row) -> dict[str, Any]:
        full_name = str(row["full_name"] or "").strip() or "User"
        return {
            "id": int(row["id"]),
            "full_name": full_name,
            "email": str(row["email"]),
            "organization": row["organization"] or "",
            "role": str(row["role"] or "member"),
            "initials": cls.compute_initials(full_name),
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
            "last_login_at": row["last_login_at"],
        }

    def ensure_default_admin(
        self,
        *,
        email: str = "admin@veriground.vn",
        password: str = "VeriGround@2026",
        full_name: str = "Admin",
        organization: str = "Quản trị hệ thống",
    ) -> None:
        clean_email = email.strip().lower()
        now = _utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if existing is not None:
                return
            pw_hash = self.hash_password(password)
            self._conn.execute(
                """
                INSERT INTO users (
                    full_name, email, organization, role, password_hash,
                    is_active, created_at, last_login_at
                ) VALUES (?, ?, ?, 'admin', ?, 1, ?, NULL)
                """,
                (full_name.strip(), clean_email, organization.strip(), pw_hash, now),
            )
            self._conn.commit()

    def create_user(
        self,
        *,
        full_name: str,
        email: str,
        password: str,
        organization: str | None = None,
        role: str = "member",
    ) -> dict[str, Any]:
        clean_name = full_name.strip()
        clean_email = email.strip().lower()
        clean_org = (organization or "").strip() or None
        clean_role = role if role in {"admin", "member"} else "member"
        pw_hash = self.hash_password(password)
        now = _utc_now_iso()

        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if existing is not None:
                raise ValueError("EMAIL_EXISTS")
            cur = self._conn.execute(
                """
                INSERT INTO users (
                    full_name, email, organization, role, password_hash,
                    is_active, created_at, last_login_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, NULL)
                """,
                (clean_name, clean_email, clean_org, clean_role, pw_hash, now),
            )
            self._conn.commit()
            user_id = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._serialize_user_row(row)

    def authenticate_user(self, email: str, password: str) -> dict[str, Any] | None:
        clean_email = (email or "").strip().lower()
        if not clean_email or not password:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if row is None or int(row["is_active"]) != 1:
                return None
            if not self.verify_password(password, str(row["password_hash"])):
                return None
            now = _utc_now_iso()
            self._conn.execute(
                "UPDATE users SET last_login_at = ? WHERE id = ?",
                (now, int(row["id"])),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM users WHERE id = ?", (int(row["id"]),)).fetchone()
        return self._serialize_user_row(updated)

    def create_session(
        self,
        user_id: int,
        *,
        remember_me: bool = False,
        ttl_hours: int = 168,
    ) -> tuple[str, int]:
        raw_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        effective_hours = max(1, int(ttl_hours)) if remember_me else 24
        max_age_seconds = effective_hours * 3600
        now_dt = datetime.now(timezone.utc)
        expires_dt = now_dt + timedelta(hours=effective_hours)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO user_sessions (token_hash, user_id, remember_me, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    token_hash,
                    int(user_id),
                    1 if remember_me else 0,
                    expires_dt.isoformat(),
                    now_dt.isoformat(),
                ),
            )
            self._conn.commit()
        return raw_token, max_age_seconds

    def get_user_by_session_token(self, raw_token: str | None) -> dict[str, Any] | None:
        clean_tok = (raw_token or "").strip()
        if not clean_tok:
            return None
        token_hash = hashlib.sha256(clean_tok.encode("utf-8")).hexdigest()
        now_dt = datetime.now(timezone.utc)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.token_hash, s.expires_at, u.*
                FROM user_sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            try:
                exp_dt = datetime.fromisoformat(str(row["expires_at"]))
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            except Exception:
                exp_dt = now_dt - timedelta(seconds=1)
            if exp_dt <= now_dt or int(row["is_active"]) != 1:
                self._conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))
                self._conn.commit()
                return None
        return self._serialize_user_row(row)

    def delete_session(self, raw_token: str | None) -> None:
        clean_tok = (raw_token or "").strip()
        if not clean_tok:
            return
        token_hash = hashlib.sha256(clean_tok.encode("utf-8")).hexdigest()
        with self._lock:
            self._conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))
            self._conn.commit()

    def update_user_profile(
        self,
        user_id: int,
        *,
        full_name: str,
        organization: str | None = None,
    ) -> dict[str, Any] | None:
        clean_name = full_name.strip()
        clean_org = (organization or "").strip() or None
        with self._lock:
            self._conn.execute(
                "UPDATE users SET full_name = ?, organization = ? WHERE id = ?",
                (clean_name, clean_org, int(user_id)),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
        return self._serialize_user_row(row) if row is not None else None

    def change_user_password(
        self,
        user_id: int,
        *,
        current_password: str,
        new_password: str,
        keep_raw_token: str | None = None,
        revoke_others: bool = True,
    ) -> tuple[bool, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, password_hash FROM users WHERE id = ? AND is_active = 1",
                (int(user_id),),
            ).fetchone()
            if row is None or not self.verify_password(current_password, str(row["password_hash"])):
                return False, 0

            new_hash = self.hash_password(new_password)
            self._conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (new_hash, int(user_id)),
            )
            revoked = 0
            if revoke_others:
                if keep_raw_token:
                    keep_hash = hashlib.sha256(keep_raw_token.strip().encode("utf-8")).hexdigest()
                    cur = self._conn.execute(
                        "DELETE FROM user_sessions WHERE user_id = ? AND token_hash != ?",
                        (int(user_id), keep_hash),
                    )
                else:
                    cur = self._conn.execute(
                        "DELETE FROM user_sessions WHERE user_id = ?",
                        (int(user_id),),
                    )
                revoked = int(cur.rowcount or 0)
            self._conn.commit()
        return True, revoked

    def count_active_sessions(self, user_id: int) -> int:
        now_iso = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                "DELETE FROM user_sessions WHERE user_id = ? AND expires_at <= ?",
                (int(user_id), now_iso),
            )
            self._conn.commit()
            cnt = self._conn.execute(
                "SELECT COUNT(*) FROM user_sessions WHERE user_id = ?",
                (int(user_id),),
            ).fetchone()[0]
        return int(cnt)

    def revoke_user_sessions(
        self,
        user_id: int,
        *,
        keep_raw_token: str | None = None,
    ) -> int:
        with self._lock:
            if keep_raw_token:
                keep_hash = hashlib.sha256(keep_raw_token.strip().encode("utf-8")).hexdigest()
                cur = self._conn.execute(
                    "DELETE FROM user_sessions WHERE user_id = ? AND token_hash != ?",
                    (int(user_id), keep_hash),
                )
            else:
                cur = self._conn.execute(
                    "DELETE FROM user_sessions WHERE user_id = ?",
                    (int(user_id),),
                )
            self._conn.commit()
        return int(cur.rowcount or 0)

    def stats(self) -> dict[str, int]:
        with self._lock:
            h_cnt = self._conn.execute("SELECT COUNT(*) FROM verify_history").fetchone()[0]
            c_cnt = self._conn.execute("SELECT COUNT(*) FROM verify_cache").fetchone()[0]
            f_cnt = self._conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            k_cnt = self._conn.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0]
        return {
            "history_count": int(h_cnt),
            "cache_count": int(c_cnt),
            "feedback_count": int(f_cnt),
            "api_key_count": int(k_cnt),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
