"""Lightweight in-process Prometheus metrics registry for the API Gateway."""
from __future__ import annotations

import threading
from collections import defaultdict


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._verify_total: dict[tuple[str, str], int] = defaultdict(int)
        self._cache_hits_total: int = 0
        self._cache_misses_total: int = 0
        self._rate_limit_rejections_total: int = 0
        self._pii_entities_scrubbed_total: int = 0

    def record_verify(self, verdict: str, cache_hit: bool, pii_scrubbed: int = 0) -> None:
        with self._lock:
            self._verify_total[(verdict, str(cache_hit).lower())] += 1
            if cache_hit:
                self._cache_hits_total += 1
            else:
                self._cache_misses_total += 1
            self._pii_entities_scrubbed_total += max(0, pii_scrubbed)

    def record_rate_limit_rejection(self) -> None:
        with self._lock:
            self._rate_limit_rejections_total += 1

    def render_prometheus(self) -> str:
        lines = [
            "# HELP vihallu_verify_requests_total Total guardrail verify requests.",
            "# TYPE vihallu_verify_requests_total counter",
        ]
        with self._lock:
            for (verdict, cache_hit), count in sorted(self._verify_total.items()):
                lines.append(
                    f'vihallu_verify_requests_total{{verdict="{verdict}",cache_hit="{cache_hit}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP vihallu_cache_hits_total Exact hash cache hits.",
                    "# TYPE vihallu_cache_hits_total counter",
                    f"vihallu_cache_hits_total {self._cache_hits_total}",
                    "# HELP vihallu_cache_misses_total Exact hash cache misses.",
                    "# TYPE vihallu_cache_misses_total counter",
                    f"vihallu_cache_misses_total {self._cache_misses_total}",
                    "# HELP vihallu_rate_limit_rejections_total Requests rejected by rate limiter.",
                    "# TYPE vihallu_rate_limit_rejections_total counter",
                    f"vihallu_rate_limit_rejections_total {self._rate_limit_rejections_total}",
                    "# HELP vihallu_pii_entities_scrubbed_total PII entities redacted prior to persistence.",
                    "# TYPE vihallu_pii_entities_scrubbed_total counter",
                    f"vihallu_pii_entities_scrubbed_total {self._pii_entities_scrubbed_total}",
                ]
            )
        return "\n".join(lines) + "\n"
