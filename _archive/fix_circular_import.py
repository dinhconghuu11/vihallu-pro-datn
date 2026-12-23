from pathlib import Path

p = Path("engine/src/__init__.py")
s = p.read_text(encoding="utf-8")
target = "from engine.src.model_registry import LoadedModelEntry, ModelRegistry, RealInferenceEngine"
lazy_block = """
def __getattr__(name: str):
    if name in ("LoadedModelEntry", "ModelRegistry", "RealInferenceEngine"):
        from engine.src import model_registry as _mr
        return getattr(_mr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
"""

if target in s:
    s = s.replace(target, "# Lazy-loaded via __getattr__ to avoid circular import with src.features.entities")
    if "def __getattr__(" not in s:
        s = s.rstrip() + "\n\n" + lazy_block.lstrip()
    p.write_text(s, encoding="utf-8")
    print("[FIX OK] Da sua circular import trong engine/src/__init__.py")
elif "def __getattr__(" in s:
    print("[OK] engine/src/__init__.py da duoc sua truoc do.")
else:
    raise RuntimeError("Khong tim thay dong import muc tieu trong engine/src/__init__.py")

# Kiem thu import ca 2 chieu
from src.features.entities import EntityFeatureExtractor, extract_entity_features
from engine.src import ModelRegistry
print("[IMPORT TEST OK] Het circular import!")
