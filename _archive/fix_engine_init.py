from pathlib import Path

p = Path("engine/src/__init__.py")
s = p.read_text(encoding="utf-8")

server_line = "from engine.src.server import DEFAULT_PORT, app, create_app"
if server_line in s:
    s = s.replace(server_line, "# Lazy-loaded via __getattr__ to keep CLI/training decoupled from FastAPI")

lazy_fn = '''def __getattr__(name: str):
    if name in ("LoadedModelEntry", "ModelRegistry", "RealInferenceEngine"):
        from engine.src import model_registry as _mr
        return getattr(_mr, name)
    if name in ("DEFAULT_PORT", "app", "create_app"):
        from engine.src import server as _srv
        return getattr(_srv, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
'''

idx = s.find("def __getattr__(")
if idx != -1:
    s = s[:idx].rstrip() + "\n\n" + lazy_fn
else:
    s = s.rstrip() + "\n\n" + lazy_fn

p.write_text(s, encoding="utf-8")

import src.models.evidence_aware  # noqa: F401
print("[IMPORT OK] San sang chay B2 Evidence-Aware!")
