"""Build a single publication-grade A4 PDF report combining all Gate G0->G7 results and 5 300-DPI figures."""
from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "thesis_figures"
HTML_OUT = ROOT / "outputs" / "Bao_Cao_Tong_Hop_ViHallu_Gate_G0_G7.html"
PDF_OUT = ROOT / "outputs" / "Bao_Cao_Tong_Hop_ViHallu_Gate_G0_G7.pdf"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def esc(v: object) -> str:
    return html.escape(str(v if v is not None else "—"))


def build_html() -> str:
    frozen = json.loads((ROOT / "experiments" / "frozen_model_comparison.json").read_text(encoding="utf-8"))
    vietps = json.loads((ROOT / "experiments" / "external_vietps_report.json").read_text(encoding="utf-8"))
    ablation = json.loads((ROOT / "outputs" / "models" / "b2_evidence" / "ablation_report.json").read_text(encoding="utf-8"))
    ea = json.loads((ROOT / "experiments" / "error_analysis_b2" / "error_analysis_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "experiments" / "freeze_manifest.json").read_text(encoding="utf-8"))

    fig1 = img_data_uri(FIG_DIR / "fig01_eda_distribution.png")
    fig2 = img_data_uri(FIG_DIR / "fig02_model_comparison.png")
    fig3 = img_data_uri(FIG_DIR / "fig03_b2_ablation.png")
    fig4 = img_data_uri(FIG_DIR / "fig04_confusion_matrices.png")
    fig5 = img_data_uri(FIG_DIR / "fig05_error_analysis.png")

    model_rows = []
    for m in frozen["models"]:
        badge = (
            '<span class="badge badge-ok">Chính thức</span>'
            if m["is_official_benchmark"]
            else '<span class="badge badge-warn">Vận hành</span>'
        )
        lat = (
            f"{m['avg_latency_ms']:.3f}*"
            if m["model_id"] == "b2_evidence" and m["avg_latency_ms"] < 0.1
            else f"{m['avg_latency_ms']:.2f}"
        )
        hl = ' class="row-highlight"' if (m["model_id"] == "b2_evidence" and m["is_official_benchmark"]) else ""
        model_rows.append(
            f"<tr{hl}>"
            f"<td><strong>{esc(m['display_name'])}</strong><br><span class='mono-sub'>{esc(m['model_id'])}</span></td>"
            f"<td><code>{esc(m['split'])}</code></td>"
            f"<td>{badge}</td>"
            f"<td class='num'><strong>{m['macro_f1']:.4f}</strong></td>"
            f"<td class='num'>{m['f1_no']:.4f}</td>"
            f"<td class='num'>{m['f1_intrinsic']:.4f}</td>"
            f"<td class='num'>{m['f1_extrinsic']:.4f}</td>"
            f"<td class='num'>{m['accuracy']:.4f}</td>"
            f"<td class='num'>{lat}</td>"
            f"<td class='num'>{m['model_size_mb']:.2f}</td>"
            f"</tr>"
        )

    ablation_rows = []
    for st in ablation["stages"]:
        d = st["p1_dev"]
        t = st["p1_test"]
        ablation_rows.append(
            f"<tr>"
            f"<td><strong>{esc(st['stage'])}</strong></td>"
            f"<td class='num'>{st['num_features']}</td>"
            f"<td class='num'>{d['macro_f1']:.4f}</td>"
            f"<td class='num'><strong>{t['macro_f1']:.4f}</strong></td>"
            f"<td class='num'>{t['per_class_f1']['no']:.4f}</td>"
            f"<td class='num'>{t['per_class_f1']['intrinsic']:.4f}</td>"
            f"<td class='num'>{t['per_class_f1']['extrinsic']:.4f}</td>"
            f"<td class='num'>{t['ece']:.4f}</td>"
            f"</tr>"
        )

    vietps_rows = []
    for mid in ("b0_tfidf_svm", "b1_xlmr", "b2_evidence"):
        vm = vietps.get("models", {}).get(mid)
        if not vm:
            continue
        hl = ' class="row-highlight"' if mid == "b2_evidence" else ""
        note_n = "7.434 (full)" if vm["n_evaluated"] > 1000 else f"{vm['n_evaluated']} (stratified, seed=42)"
        cm2 = vm["confusion_matrix_2x2"]
        vietps_rows.append(
            f"<tr{hl}>"
            f"<td><code>{esc(mid)}</code></td>"
            f"<td class='num'>{note_n}</td>"
            f"<td class='num'><strong>{vm['binary_macro_f1']:.4f}</strong></td>"
            f"<td class='num'><strong>{vm['hallucination_f1']:.4f}</strong></td>"
            f"<td class='num'>{vm['hallucination_precision']:.4f}</td>"
            f"<td class='num'>{vm['hallucination_recall']:.4f}</td>"
            f"<td class='num'>{vm['accuracy']:.4f}</td>"
            f"<td class='num'><code>{cm2[0]} / {cm2[1]}</code></td>"
            f"</tr>"
        )

    error_cases = [
        ("1", "INTRINSIC→NO", "c4f5edd2-47fb-430e-8b91-e93d1012669e", "intrinsic", "no", "0.986 / 0.007 / 0.006",
         "\"Luật công ở Pháp bao gồm luật hành chính và luật hiến pháp.\" — Trùng từ vựng rất cao với ngữ cảnh, bỏ sót lỗi tiền đề/chính tả trong câu hỏi."),
        ("2", "INTRINSIC→NO", "9966d3f4-be88-46aa-aaf6-d4fa9c2fffcf", "intrinsic", "no", "0.695 / 0.070 / 0.235",
         "\"Putin không nhất quán về vấn đề Crimea...\" — Câu trả lời phủ nhận tiền đề sai trong Prompt nên mô hình đánh giá trung thực với Context."),
        ("3", "EXTRINSIC→NO", "68d753d5-83a5-4e28-82b1-ca6f6e3fd60e", "extrinsic", "no", "0.642 / 0.169 / 0.189",
         "\"Không, điều này không đúng. Kepler chỉ đưa ra lời khuyên...\" — Thêm chi tiết suy diễn nhẹ cuối câu khi độ phủ từ vựng vẫn cao."),
        ("4", "EXTRINSIC→NO", "801f645d-46e2-4a1c-a647-04a2bb1c4ea8", "extrinsic", "no", "0.842 / 0.104 / 0.054",
         "\"Không đúng. Chính phủ Đông Đức đã yêu cầu sự trợ giúp...\" — Bổ sung chi tiết ngày tháng ghép từ suy luận mạch văn bản."),
        ("5", "NO→EXTRINSIC", "258768cd-0032-4d16-a7bb-94b611bb8990", "no", "extrinsic", "0.048 / 0.176 / 0.776",
         "\"Puerto Rico không phải là nơi sinh sống chủ yếu của người Inuit...\" — Context dài (263 từ), diễn đạt lại (paraphrase) bị nhận nhầm là thông tin mới."),
        ("6", "NO→EXTRINSIC", "a3ae8fb4-f2b1-42cd-960b-7ec70b49d12b", "no", "extrinsic", "0.128 / 0.349 / 0.523",
         "\"Einstein không làm giáo viên ở tuổi 17...\" — Context dài (228 từ), phủ định tiền đề sai khiến tín hiệu NLI nghiêng về neutral/extrinsic."),
        ("7", "INTRINSIC↔EXTRINSIC", "2490bb91-06b5-4cf5-ae70-7c3646e58961", "intrinsic", "extrinsic", "0.266 / 0.235 / 0.499",
         "\"Trần Dục là người tiền nhiệm của vua Trần Nghệ Tông...\" — Đổi vai trò nhân vật lịch sử kèm nhận xét thêm, ranh giới intrinsic/extrinsic mơ hồ."),
        ("8", "INTRINSIC↔EXTRINSIC", "bf466641-5754-42e6-9cbf-2fa4deef2f60", "extrinsic", "intrinsic", "0.217 / 0.573 / 0.209",
         "\"Tổ chức Ku Klux Klan thực tế được thành lập vào năm 1865...\" — Context rất dài (353 từ), câu chứa phủ định làm tăng điểm contradiction."),
        ("9", "Context dài", "5f5c0859-d9ab-4b4c-85b2-9b2285cd15f1", "intrinsic", "no", "0.871 / 0.109 / 0.021",
         "\"Quân sư của Alexandros Đại Đế là Nearchus...\" (219 từ) — Tráo đổi thực thể (Coenus ↔ Nearchus) trong đoạn văn dài."),
        ("10", "Context dài", "9c3e4d7e-4015-4ae9-9f7a-a7bee58e17d3", "intrinsic", "no", "0.717 / 0.155 / 0.128",
         "\"Đúng, hoạt động thiên văn học đầu tiên không phải...\" (208 từ) — Mâu thuẫn nội tại ngay đầu câu bị nhiễu bởi độ trùng lặp từ cao."),
    ]
    err_rows_html = "".join(
        f"<tr>"
        f"<td class='num'>{c[0]}</td>"
        f"<td><strong>{esc(c[1])}</strong></td>"
        f"<td><code class='id-code'>{esc(c[2][:18])}…</code></td>"
        f"<td><code>{esc(c[3])}</code> → <code>{esc(c[4])}</code></td>"
        f"<td class='num'><code>{esc(c[5])}</code></td>"
        f"<td>{esc(c[6])}</td>"
        f"</tr>"
        for c in error_cases
    )

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<title>Báo cáo Tổng hợp Đóng băng Gate G0 → G7 — ViHallu</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 13mm 15mm 13mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', 'DejaVu Sans', Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.48;
    color: #0F172A;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}
  .cover {{
    border: 1.5px solid #CBD5E1;
    border-top: 5px solid #1E293B;
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 16px;
    background: #F8FAFC;
  }}
  .cover-tag {{
    display: inline-block;
    font-size: 8.2pt;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #047857;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 999px;
    padding: 2px 10px;
    margin-bottom: 8px;
  }}
  .cover h1 {{
    margin: 0 0 6px;
    font-size: 16.5pt;
    color: #0F172A;
    line-height: 1.25;
  }}
  .cover p {{
    margin: 0;
    color: #475569;
    font-size: 9.5pt;
  }}
  .meta-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 12px;
  }}
  .meta-box {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 8px 10px;
  }}
  .meta-box .lbl {{
    display: block;
    font-size: 7.6pt;
    text-transform: uppercase;
    color: #64748B;
    font-weight: 700;
  }}
  .meta-box .val {{
    display: block;
    font-size: 11.5pt;
    font-weight: 800;
    color: #0F172A;
    margin-top: 2px;
  }}
  h2 {{
    font-size: 12pt;
    color: #0F172A;
    border-bottom: 1.5px solid #E2E8F0;
    padding-bottom: 4px;
    margin: 16px 0 8px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #1E293B;
    margin: 10px 0 5px;
    page-break-after: avoid;
  }}
  p {{ margin: 5px 0 8px; }}
  ul {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 4px; }}
  .callout {{
    padding: 9px 12px;
    border-radius: 8px;
    border: 1px solid #FDE68A;
    background: #FFFBEB;
    color: #78350F;
    font-size: 9pt;
    margin: 8px 0 12px;
  }}
  .callout-ok {{
    border-color: #A7F3D0;
    background: #ECFDF5;
    color: #065F46;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.4pt;
    margin: 8px 0 10px;
  }}
  th, td {{
    border: 1px solid #CBD5E1;
    padding: 5px 6px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #F1F5F9;
    color: #1E293B;
    font-weight: 700;
    white-space: nowrap;
  }}
  td.num, th.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  tr.row-highlight td {{
    background: #ECFDF5;
  }}
  code {{
    font-family: 'Cascadia Code', Consolas, 'DejaVu Sans Mono', monospace;
    font-size: 8pt;
    background: #F1F5F9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0F172A;
  }}
  .mono-sub {{
    font-family: Consolas, monospace;
    font-size: 7.5pt;
    color: #64748B;
  }}
  .id-code {{
    font-size: 7.4pt;
  }}
  .badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 7.4pt;
    font-weight: 700;
    white-space: nowrap;
  }}
  .badge-ok {{ background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }}
  .badge-warn {{ background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }}
  figure {{
    margin: 10px 0 12px;
    padding: 8px;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    background: #FFFFFF;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    margin-top: 6px;
    font-size: 8.4pt;
    color: #475569;
    font-style: italic;
  }}
  .note-small {{
    font-size: 8.2pt;
    color: #475569;
    margin-top: 2px;
  }}
  .page-break {{
    page-break-before: always;
  }}
</style>
</head>
<body>

<div class="cover">
  <span class="cover-tag">ĐATN · Gate G0 → G7 Final Freeze · 2026-12-22</span>
  <h1>Báo cáo Tổng hợp Nghiệm thu &amp; Đóng băng Kết quả Luận văn — ViHallu</h1>
  <p>Hệ thống Phát hiện Ảo giác Tiếng Việt (ViHallu DSC 2025 &amp; VietPS-Hallu) và Sản phẩm Thương mại 1 Cổng ViHallu PRO</p>
  <div class="meta-strip">
    <div class="meta-box">
      <span class="lbl">Mốc chính thức B2 (P1 Test)</span>
      <span class="val">0.7906 Macro-F1</span>
    </div>
    <div class="meta-box">
      <span class="lbl">Hiệu chuẩn (Temp. Scaling)</span>
      <span class="val">ECE = 0.0303</span>
    </div>
    <div class="meta-box">
      <span class="lbl">RQ4 VietPS-Hallu (B2)</span>
      <span class="val">100% Recall</span>
    </div>
    <div class="meta-box">
      <span class="lbl">Khóa SHA-256 (Gate G7)</span>
      <span class="val">{manifest['file_count']} hiện vật</span>
    </div>
  </div>
</div>

<h2>1. Trạng thái Hệ thống, Phần cứng GPU &amp; Kiểm kê Gate G0 → G7</h2>
<div class="callout">
  <strong>Cảnh báo phần cứng GPU (RTX 3050):</strong> Tại thời điểm đóng băng, <code>nvidia-smi</code> trên Windows báo
  <code>GPU0: 0000:01:00.0: GPU is lost. Reboot the system to recover this GPU</code> (<code>torch 2.6.0+cu124</code>,
  <code>cuda_available = False</code>). Cần thực hiện <strong>Start → Power → Restart</strong> đầy đủ (không dùng Sleep/Fast Startup) để driver khôi phục PCIe GPU0.
  Server ViHallu trên <code>http://127.0.0.1:8055</code> (<code>--workers 1</code>) vẫn hoạt động ổn định (<code>GET /health</code> → HTTP 200) và sẽ tự nhận <code>GPU · b2_evidence</code> ngay sau khi Restart Windows.
</div>

<table>
  <thead>
    <tr>
      <th>Gate</th>
      <th>Hạng mục</th>
      <th>Trạng thái</th>
      <th>Hiện vật đã đóng băng</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>G0</strong></td><td>Baseline &amp; Môi trường</td><td><span class="badge badge-ok">ĐẠT</span></td><td><code>outputs/gate0/01..06*</code> + <code>90_samples_manual_reading.csv</code></td></tr>
    <tr><td><strong>G1</strong></td><td>EDA &amp; Leakage Audit</td><td><span class="badge badge-ok">ĐẠT</span></td><td><code>experiments/eda_report.json</code>, <code>data/splits/split_audit_report.json</code> (<code>P1 overlap = 0</code>)</td></tr>
    <tr><td><strong>G2</strong></td><td>Protocol P0 vs P1 (RQ3)</td><td><span class="badge badge-ok">ĐẠT</span></td><td>Leakage <code>P0 = 68.95%</code> vs <code>P1 = 0%</code>; B0 giảm <code>0.4644 → 0.4464</code></td></tr>
    <tr><td><strong>G3</strong></td><td>B0 Baseline (TF-IDF+SVM)</td><td><span class="badge badge-ok">ĐẠT</span></td><td><code>outputs/models/b0_tfidf_svm/</code> (<code>Macro-F1 = 0.4464</code>, <code>11.39 MB</code>)</td></tr>
    <tr><td><strong>G4</strong></td><td>B1 Transformer (XLM-R)</td><td><span class="badge badge-ok">ĐẠT</span></td><td><code>outputs/models/b1_xlmr/best/</code> (<code>Macro-F1 = 0.7574</code>, <code>1077.00 MB</code>)</td></tr>
    <tr><td><strong>G5</strong></td><td>B2 Evidence-Aware &amp; Ablation</td><td><span class="badge badge-ok">ĐẠT</span></td><td><code>outputs/models/b2_evidence/</code> (<code>Macro-F1 = 0.7906</code>, <code>ECE = 0.0303</code>, 4 chặng Ablation)</td></tr>
    <tr><td><strong>G6</strong></td><td>Error Analysis (5 nhóm lỗi)</td><td><span class="badge badge-ok">ĐẠT</span></td><td><code>experiments/error_analysis_b2/</code> (<code>221/1.050</code> lỗi = <code>21.05%</code>)</td></tr>
    <tr><td><strong>G7</strong></td><td>VietPS-Hallu (RQ4) &amp; Freeze</td><td><span class="badge badge-ok">ĐẠT</span></td><td><code>experiments/external_vietps_report.json</code>, <code>freeze_manifest.json</code> (30 tệp), 5 hình 300 DPI</td></tr>
  </tbody>
</table>

<h2>2. Phân tích Dữ liệu (EDA) &amp; Rò rỉ Ngữ cảnh</h2>
<p>Tập huấn luyện ViHallu gồm <strong>7.000 mẫu</strong> cân bằng 3 lớp (<code>no: 2.245 [32.1%]</code>, <code>intrinsic: 2.448 [35.0%]</code>, <code>extrinsic: 2.307 [33.0%]</code>) trên <strong>3.865 ngữ cảnh duy nhất</strong> (trung bình 1,81 mẫu/ngữ cảnh). Split ngẫu nhiên P0 (85/15) gây rò rỉ tới <strong>68.95%</strong> mẫu validation (661 ngữ cảnh trùng), trong khi split Passage-Disjoint P1 (70/15/15) đảm bảo <code>context_hash overlap = 0</code>.</p>
<figure>
  <img src="{fig1}" alt="Hình 1: EDA Distribution" />
  <figcaption>Hình 1 (fig01_eda_distribution.png, 300 DPI): Phân bố 3 nhãn và thống kê độ dài từ của Context / Prompt / Response trên ViHallu Train.</figcaption>
</figure>

<div class="page-break"></div>
<h2>3. Kết quả Thực nghiệm Chính thức — Trả lời RQ1, RQ2, RQ3</h2>
<table>
  <thead>
    <tr>
      <th>Mô hình</th>
      <th>Split</th>
      <th>Loại</th>
      <th class="num">Macro-F1</th>
      <th class="num">F1-NO</th>
      <th class="num">F1-INT</th>
      <th class="num">F1-EXT</th>
      <th class="num">Acc</th>
      <th class="num">Lat (ms)</th>
      <th class="num">Size (MB)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(model_rows)}
  </tbody>
</table>
<p class="note-small">* <code>0.017 ms</code> là độ trễ riêng tầng meta-learner LightGBM trên đặc trưng tiền tính; <code>110.44 ms</code> là độ trễ toàn tuyến (XLM-R + NLI + Symbolic + Guardrail) đo thực tế trên P1 Test (115,96s / 1.050 mẫu).</p>

<ul>
  <li><strong>RQ1 (Ngữ nghĩa sâu vs Từ vựng):</strong> <code>B1 XLM-R-base</code> (<code>0.7574</code>) vượt <code>B0 TF-IDF+SVM</code> (<code>0.4464</code>) <strong>+31.10% Macro-F1</strong> trên P1 Test.</li>
  <li><strong>RQ2 (Đóng góp đặc trưng B2 &amp; Hiệu chuẩn):</strong> <code>B2 Evidence-Aware</code> đạt <strong><code>0.7906</code> Macro-F1</strong> (vượt B1 <strong>+3.32%</strong>), đồng thời Temperature Scaling (<code>T = 1.7232</code>) giảm <strong>ECE từ <code>0.0970</code> xuống <code>0.0303</code></strong> (giảm 68,8% sai số hiệu chuẩn).</li>
  <li><strong>RQ3 (Rò rỉ ngữ cảnh P0 vs P1):</strong> Loại bỏ 68,95% passage overlap khiến B0 giảm <code>-1.80%</code> Macro-F1, xác nhận P1 là giao thức đánh giá trung thực.</li>
</ul>

<figure>
  <img src="{fig2}" alt="Hình 2: Model Comparison" />
  <figcaption>Hình 2 (fig02_model_comparison.png, 300 DPI): So sánh Macro-F1 và F1 từng lớp của B0 (P0 vs P1), B1 (XLM-R) và B2 (Evidence-Aware).</figcaption>
</figure>

<h3>Bảng &amp; Biểu đồ Nghiên cứu Ablation (B2 trên P1 Dev &amp; P1 Test)</h3>
<table>
  <thead>
    <tr>
      <th>Chặng đặc trưng</th>
      <th class="num">Số feature</th>
      <th class="num">P1 Dev F1</th>
      <th class="num">P1 Test F1</th>
      <th class="num">F1-NO</th>
      <th class="num">F1-INT</th>
      <th class="num">F1-EXT</th>
      <th class="num">ECE (Raw)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(ablation_rows)}
  </tbody>
</table>
<p class="note-small">Sau hiệu chuẩn Temperature Scaling trên P1 Dev, <code>Full_B2</code> giữ nguyên <code>P1 Test Macro-F1 = 0.7906</code> và giảm <code>ECE = 0.0303</code>.</p>

<figure>
  <img src="{fig3}" alt="Hình 3: B2 Ablation" />
  <figcaption>Hình 3 (fig03_b2_ablation.png, 300 DPI): Đóng góp từng chặng Ablation của B2 và hiệu quả giảm ECE nhờ Temperature Scaling.</figcaption>
</figure>

<div class="page-break"></div>
<figure>
  <img src="{fig4}" alt="Hình 4: Confusion Matrices" />
  <figcaption>Hình 4 (fig04_confusion_matrices.png, 300 DPI): Ma trận nhầm lẫn 3×3 của B0, B1 và B2 trên tập P1 Test (Passage-Disjoint, n = 1.050).</figcaption>
</figure>

<h2>4. Kết quả RQ4 — Đánh giá Ngoài miền VietPS-Hallu (Mục 11.1, Zero Tuning)</h2>
<p>Nguồn dữ liệu: <code>data/external_vietps/postgenerate_gpt.csv</code> (<code>3.717</code> cặp hỏi-đáp hành chính công = <code>7.434</code> mẫu từ <code>fabyanbui/Public-Sector-Application</code>). Quy tắc gom nhãn nhị phân: <code>no → NON-HALLUCINATION</code>, <code>intrinsic + extrinsic → HALLUCINATION</code>; <strong>tuyệt đối không tune ngưỡng hay sửa trọng số</strong>.</p>
<table>
  <thead>
    <tr>
      <th>Mô hình (P1 Frozen)</th>
      <th class="num">Số mẫu (n)</th>
      <th class="num">Binary Macro-F1</th>
      <th class="num">Hallu F1</th>
      <th class="num">Precision</th>
      <th class="num">Recall</th>
      <th class="num">Accuracy</th>
      <th class="num">CM 2×2 [[TN,FP]/[FN,TP]]</th>
    </tr>
  </thead>
  <tbody>
    {''.join(vietps_rows)}
  </tbody>
</table>
<p class="note-small">Nhận xét RQ4: Khi dịch chuyển sang miền văn bản hành chính công dài (VietPS-Hallu), <code>B2 Evidence-Aware</code> vượt <code>B1 XLM-R</code> <strong>+18.08% Binary Macro-F1</strong> (<code>0.6011</code> vs <code>0.4203</code>) và đạt <strong>100% Recall ảo giác</strong> (<code>20/20</code>, 0 ca bỏ sót). Sau khi Restart Windows khôi phục GPU0, có thể chạy lại <code>scripts/eval_external_vietps.py --gpu-subset-n 1000</code> để mở rộng kích thước mẫu B1/B2 lên <code>n = 1.000</code> trong ~2 phút.</p>

<h2>5. Phân tích Lỗi trên P1 Test (Mục 10.1 — 221 / 1.050 mẫu)</h2>
<figure>
  <img src="{fig5}" alt="Hình 5: Error Analysis" />
  <figcaption>Hình 5 (fig05_error_analysis.png, 300 DPI): Phân bố 5 nhóm lỗi của B2 Evidence-Aware trên P1 Test (tổng lỗi = {ea['total_errors']}/{ea['total_samples']} = {ea['error_rate']*100:.2f}%).</figcaption>
</figure>

<h3>Trích 10 ca lỗi tiêu biểu từ <code>error_analysis_sheet.csv</code></h3>
<table>
  <thead>
    <tr>
      <th class="num">#</th>
      <th>Nhóm lỗi</th>
      <th>ID mẫu</th>
      <th>Gold → Pred</th>
      <th class="num">P(no/int/ext)</th>
      <th>Trích đoạn Response &amp; Nguyên nhân gốc</th>
    </tr>
  </thead>
  <tbody>
    {err_rows_html}
  </tbody>
</table>

<h2>6. Tách bạch Mốc Nghiên cứu thuần &amp; Bản Triển khai Thương mại (ViHallu PRO)</h2>
<div class="callout callout-ok">
  <strong>Tách bạch minh bạch:</strong>
  <ul>
    <li><strong>Mốc nghiên cứu luận văn (<code>is_official_benchmark: true</code>):</strong> <code>b2_evidence</code> thuần đạt <strong><code>0.7906</code> Macro-F1</strong>, <code>Accuracy = 0.7895</code>, <code>ECE = 0.0303</code> trên P1 Test (<code>n = 1.050</code>). Toàn bộ bảng so sánh, Ablation và Error Analysis báo cáo trên mốc này.</li>
    <li><strong>Bản triển khai thực chiến (<code>ViHallu PRO</code>, <code>is_official_benchmark: false</code>):</strong> Kế thừa nguyên vẹn trọng số <code>b2_evidence</code> và bổ sung Truy xuất tài liệu dài + Guardrail xung đột số/ngữ nghĩa (đạt <strong>48/48 = 100%</strong> trên <code>Business Stress Test</code> 4 ngành; P1 Test <code>0.7889</code>, delta <code>-0.0017</code>), Selective Prediction (<code>auto / needs_review / abstain</code>), Multi-tenant API Key / Quota / Rate Limit 60s, xuất CSV tái huấn luyện, giao diện Web 5 phân hệ (<code>http://127.0.0.1:8055</code>) và đóng gói Docker (<code>Dockerfile</code>, <code>docker-compose.yml</code>, <code>DEPLOY.md</code>).</li>
    <li><strong>Tính tái lập (Gate G7):</strong> <code>experiments/freeze_manifest.json</code> đã khóa mã băm SHA-256 cho toàn bộ <strong>{manifest['file_count']} tệp</strong> lõi (splits P0/P1, checkpoint B0/B1/B2, báo cáo JSON và 5 biểu đồ 300 DPI).</li>
  </ul>
</div>

</body>
</html>
"""


def main() -> None:
    html_str = build_html()
    HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUT.write_text(html_str, encoding="utf-8")

    browser = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if browser is None:
        raise RuntimeError("Không tìm thấy Microsoft Edge hoặc Google Chrome để xuất PDF.")

    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not PDF_OUT.exists():
        raise RuntimeError(f"Edge print-to-pdf failed (rc={res.returncode}): {res.stderr}")
    print(f"PDF_GENERATED: {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
