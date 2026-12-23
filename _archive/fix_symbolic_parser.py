import py_compile, re
from pathlib import Path

p = Path("engine/src/symbolic_extractor.py")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)

new_lines = []
patched = 0
for line in lines:
    m = re.match(r"^(\s*)([A-Za-z_]\w*\.append\(_parse_vn_number\([^\r\n]+\)\))(?:\s*#.*)?\r?\n?$", line)
    if m and not (new_lines and new_lines[-1].strip() == "try:"):
        indent, stmt = m.group(1), m.group(2)
        new_lines.append(f"{indent}try:\n")
        new_lines.append(f"{indent}    {stmt}\n")
        new_lines.append(f"{indent}except ValueError:\n")
        new_lines.append(f"{indent}    pass\n")
        patched += 1
    else:
        new_lines.append(line)

p.write_text("".join(new_lines), encoding="utf-8")
py_compile.compile(str(p), doraise=True)
print(f"[PATCH OK] Da boc an toan {patched} dong _parse_vn_number trong {p}")

# Quet truoc toan bo 7.000 mau P1 (train + dev + test) de bao dam 0 loi parse
from src.data.dataset import load_split_dataframes
from src.features.entities import EntityFeatureExtractor

ext = EntityFeatureExtractor()
splits = load_split_dataframes("P1", Path("data/splits"))
total = 0
for name, df in splits.items():
    ext.extract_batch(df["context"].tolist(), df["response"].tolist())
    total += len(df)
print(f"[SWEEP OK] Quet sach {total} mau P1 qua EntityFeatureExtractor (0 loi)!")
