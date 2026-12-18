"""Export OpenAPI 3.1 schema from the FastAPI gateway into `contracts/openapi.json`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402


def export_openapi(output_path: Path | None = None) -> Path:
    target = output_path or (ROOT_DIR / "contracts" / "openapi.json")
    app = create_app(
        settings=Settings(
            database_url="sqlite:///:memory:",
            use_local_mock_engine=True,
        )
    )
    schema = app.openapi()
    assert str(schema.get("openapi", "")).startswith("3.1"), (
        f"Expected OpenAPI 3.1.x, got {schema.get('openapi')}"
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(schema, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


if __name__ == "__main__":
    out = export_openapi()
    print(f"Exported OpenAPI 3.1 schema to {out}")
