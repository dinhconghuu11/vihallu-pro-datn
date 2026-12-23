"""Generate 5 publication-ready 300-DPI Vietnamese thesis figures in `outputs/thesis_figures/`.

Reads 100% from frozen real JSON artifacts in `experiments/` and `outputs/models/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "thesis_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def fig01_eda_distribution(eda: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: 3-class distribution
    labels = ["Trung thực\n(no)", "Mâu thuẫn\n(intrinsic)", "Thiếu căn cứ\n(extrinsic)"]
    counts = [
        eda["label_counts"]["no"],
        eda["label_counts"]["intrinsic"],
        eda["label_counts"]["extrinsic"],
    ]
    ratios = [
        eda["label_ratios"]["no"] * 100,
        eda["label_ratios"]["intrinsic"] * 100,
        eda["label_ratios"]["extrinsic"] * 100,
    ]
    colors = ["#10B981", "#EF4444", "#F59E0B"]
    bars = axes[0].bar(labels, counts, color=colors, width=0.55, edgecolor="#1E293B", linewidth=0.6)
    axes[0].set_title("Phân bố 3 nhãn trên tập ViHallu Train (n = 7.000)")
    axes[0].set_ylabel("Số lượng mẫu")
    axes[0].set_ylim(0, max(counts) * 1.18)
    axes[0].set_axisbelow(True)
    for bar, cnt, pct in zip(bars, counts, ratios):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 45,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )

    # Right: Word length statistics
    fields = ["Context", "Prompt", "Response"]
    means = [eda["lengths"][k.lower()]["word_mean"] for k in fields]
    medians = [eda["lengths"][k.lower()]["word_median"] for k in fields]
    p95s = [eda["lengths"][k.lower()]["word_p95"] for k in fields]

    x = np.arange(len(fields))
    w = 0.25
    b1 = axes[1].bar(x - w, means, width=w, label="Trung bình (Mean)", color="#2563EB")
    b2 = axes[1].bar(x, medians, width=w, label="Trung vị (Median)", color="#0EA5E9")
    b3 = axes[1].bar(x + w, p95s, width=w, label="Phân vị 95% (P95)", color="#1E293B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fields)
    axes[1].set_ylabel("Số từ (words)")
    axes[1].set_title("Thống kê độ dài văn bản (Context / Prompt / Response)")
    axes[1].set_ylim(0, max(p95s) * 1.2)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5)
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 4,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#0F172A",
            )

    fig.suptitle(
        "Hình 1: Phân bố nhãn và độ dài văn bản ViHallu (Leakage P0 = 68,95% vs P1 = 0%)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    out = OUT_DIR / "fig01_eda_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig02_model_comparison(frozen: dict) -> Path:
    official = [m for m in frozen["models"] if m.get("is_official_benchmark")]
    names = [
        "B0 TF-IDF\n(P0 Val)",
        "B0 TF-IDF\n(P1 Test)",
        "B1 XLM-R\n(P1 Test)",
        "B2 Evidence\n(P1 Test)",
    ]
    macro = [m["macro_f1"] for m in official]
    f_no = [m["f1_no"] for m in official]
    f_int = [m["f1_intrinsic"] for m in official]
    f_ext = [m["f1_extrinsic"] for m in official]

    x = np.arange(len(names))
    w = 0.19
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    b0 = ax.bar(x - 1.5 * w, macro, width=w, label="Macro-F1", color="#1E293B")
    b1 = ax.bar(x - 0.5 * w, f_no, width=w, label="F1-NO", color="#10B981")
    b2 = ax.bar(x + 0.5 * w, f_int, width=w, label="F1-INTRINSIC", color="#EF4444")
    b3 = ax.bar(x + 1.5 * w, f_ext, width=w, label="F1-EXTRINSIC", color="#F59E0B")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Điểm F1")
    ax.set_ylim(0.30, 0.94)
    ax.set_title("So sánh hiệu năng mô hình chính thức: B0 (P0 vs P1), B1 (XLM-R) và B2 (Evidence-aware)")
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    for grp in (b0, b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.008,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=90,
                color="#0F172A",
            )

    out = OUT_DIR / "fig02_model_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig03_b2_ablation(ablation: dict) -> Path:
    stages = ablation["stages"]
    labels = [f"{s['stage']}\n({s['num_features']} feat)" for s in stages]
    dev_f1 = [s["p1_dev"]["macro_f1"] for s in stages]
    test_f1 = [s["p1_test"]["macro_f1"] for s in stages]
    ece_raw = [s["p1_test"]["ece"] for s in stages]
    cal_ece = ablation["calibrated_p1_test"]["ece"]

    fig, ax1 = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(labels))
    l1 = ax1.plot(x, dev_f1, marker="o", linewidth=2.2, color="#64748B", linestyle="--", label="P1 Dev Macro-F1")
    l2 = ax1.plot(x, test_f1, marker="s", linewidth=2.6, color="#2563EB", label="P1 Test Macro-F1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Macro-F1", color="#0F172A")
    ax1.set_ylim(0.72, 0.82)
    ax1.set_title("Nghiên cứu Ablation — Đóng góp từng nhóm đặc trưng của B2 (P1 Dev & P1 Test)")

    for i, (dv, tv) in enumerate(zip(dev_f1, test_f1)):
        ax1.annotate(f"{tv:.4f}", (i, tv), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold", color="#1D4ED8", fontsize=9)
        ax1.annotate(f"{dv:.4f}", (i, dv), textcoords="offset points", xytext=(0, -14), ha="center", color="#475569", fontsize=8.5)

    ax2 = ax1.twinx()
    ax2.grid(False)
    b_ece = ax2.bar(x, ece_raw, width=0.28, alpha=0.22, color="#EF4444", label="ECE trước hiệu chuẩn (P1 Test)")
    ax2.scatter([len(labels) - 1], [cal_ece], color="#10B981", s=95, zorder=5, label=f"ECE sau Temp. Scaling ({cal_ece:.4f})")
    ax2.annotate(
        f"Sau Temp. Scaling\nECE = {cal_ece:.4f}",
        (len(labels) - 1, cal_ece),
        textcoords="offset points",
        xytext=(-62, 10),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#047857",
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.0},
    )
    ax2.set_ylabel("Expected Calibration Error (ECE)", color="#B91C1C")
    ax2.set_ylim(0.0, 0.16)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=8.3, frameon=True, facecolor="#F8FAFC")

    out = OUT_DIR / "fig03_b2_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig04_confusion_matrices(frozen: dict) -> Path:
    p1_models = [
        m for m in frozen["models"]
        if m.get("split") == "P1_test" and m.get("is_official_benchmark")
    ]
    titles = [
        f"B0 TF-IDF + SVM\n(Macro-F1 = {p1_models[0]['macro_f1']:.4f})",
        f"B1 XLM-RoBERTa-base\n(Macro-F1 = {p1_models[1]['macro_f1']:.4f})",
        f"B2 Evidence-Aware\n(Macro-F1 = {p1_models[2]['macro_f1']:.4f})",
    ]
    cls_labels = ["NO", "INTRINSIC", "EXTRINSIC"]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    for ax, m, title in zip(axes, p1_models, titles):
        cm = np.array(m["confusion_matrix"], dtype=int)
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = cm / np.maximum(row_sums, 1) * 100.0
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(cls_labels, fontsize=9)
        ax.set_yticklabels(cls_labels, fontsize=9)
        ax.set_xlabel("Dự đoán (Pred)")
        ax.set_ylabel("Nhãn thật (Gold)")
        ax.set_title(title)
        ax.grid(False)
        for r in range(3):
            for c in range(3):
                val = cm[r, c]
                p = pct[r, c]
                txt_color = "#FFFFFF" if p >= 55 else "#0F172A"
                ax.text(c, r, f"{val}\n({p:.1f}%)", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")

    fig.suptitle("Ma trận nhầm lẫn 3×3 trên tập P1 Test (Passage-Disjoint, n = 1.050)", fontsize=12, fontweight="bold", y=1.03)
    out = OUT_DIR / "fig04_confusion_matrices.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig05_error_analysis(ea: dict) -> Path:
    buckets = ea["bucket_counts"]
    ordered = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)
    name_map = {
        "INTRINSIC<->EXTRINSIC": "Nhầm lẫn INTRINSIC ↔ EXTRINSIC",
        "Context_dai": f"Ngữ cảnh dài (> {ea['long_context_word_threshold_p75']} từ, p75)",
        "INTRINSIC->NO": "Bỏ sót mâu thuẫn (INTRINSIC → NO)",
        "EXTRINSIC->NO": "Bỏ sót bịa thêm (EXTRINSIC → NO)",
        "NO->EXTRINSIC": "Báo động giả (NO → EXTRINSIC)",
    }
    labels = [name_map.get(k, k) for k, _ in ordered][::-1]
    vals = [v for _, v in ordered][::-1]
    colors = ["#2563EB", "#F59E0B", "#EF4444", "#64748B", "#1E293B"][: len(vals)][::-1]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.barh(labels, vals, color=colors, height=0.58, edgecolor="#0F172A", linewidth=0.5)
    ax.set_xlabel("Số lượng mẫu lỗi (một mẫu có thể thuộc đồng thời nhóm Context dài)")
    ax.set_title(
        f"Phân bố 5 nhóm lỗi của B2 Evidence-Aware trên P1 Test "
        f"({ea['total_errors']}/{ea['total_samples']} mẫu = {ea['error_rate']*100:.2f}%)"
    )
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_axisbelow(True)
    for bar, v in zip(bars, vals):
        pct_of_err = (v / ea["total_errors"]) * 100.0
        ax.text(
            v + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{v} ca ({pct_of_err:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    out = OUT_DIR / "fig05_error_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    eda = json.loads((ROOT / "experiments" / "eda_report.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "experiments" / "frozen_model_comparison.json").read_text(encoding="utf-8"))
    ablation = json.loads((ROOT / "outputs" / "models" / "b2_evidence" / "ablation_report.json").read_text(encoding="utf-8"))
    ea = json.loads((ROOT / "experiments" / "error_analysis_b2" / "error_analysis_summary.json").read_text(encoding="utf-8"))

    outs = [
        fig01_eda_distribution(eda),
        fig02_model_comparison(frozen),
        fig03_b2_ablation(ablation),
        fig04_confusion_matrices(frozen),
        fig05_error_analysis(ea),
    ]
    for p in outs:
        print(f"GENERATED: {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
