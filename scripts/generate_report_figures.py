# -*- coding: utf-8 -*-
"""Generate clean, minimalist 400 DPI individual subfigure charts for the CT255 report:
  1. Class-wise EDA boxplots (4 subfigures: eda_t15_nodes, eda_t15_depth, eda_t16_nodes, eda_t16_depth)
  2. Multi-seed stability curves (2 subfigures: seed_stability_t15, seed_stability_t16)
  3. Per-class F1 heatmaps (2 subfigures: f1_heatmap_t15, f1_heatmap_t16)
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import kruskal
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results", "multi_seed")
REP_FIG_DIR = os.path.abspath(os.path.join(ROOT_DIR, "..", "BaoCao_CT255_NghiepVuThongMinh", "figures"))
RES_FIG_DIR = os.path.join(ROOT_DIR, "results", "figures")
OUT_FIG_DIRS = [REP_FIG_DIR, RES_FIG_DIR]

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def fmt_vi(val, dec=0):
    if dec == 0:
        return f"{int(round(val)):,}".replace(",", ".")
    s = f"{val:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def save_both(fig, filename):
    for d in OUT_FIG_DIRS:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, filename), dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {filename}")


def generate_eda_subfigures():
    cls_labels = ["NR", "FR", "TR", "UR"]
    cls_colors = ["#1E3A5F", "#7A0019", "#0F766E", "#B45309"]

    for ds, tag in (("Twitter15", "t15"), ("Twitter16", "t16")):
        csv_path = os.path.join(RESULTS_DIR, f"{ds}_BiGCN-Plus-Clean", "oof_predictions.csv")
        df = pd.read_csv(csv_path)
        gn = [df[df["y_true"] == c]["n_nodes"].to_numpy() for c in range(4)]
        gd = [df[df["y_true"] == c]["max_depth"].to_numpy() for c in range(4)]
        hn, pn = kruskal(*gn)
        hd, pd_ = kruskal(*gd)
        p_n_str = "< 0,00001" if pn < 1e-5 else f"= {fmt_vi(pn, 5)}"

        # Nodes subplot
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        bp = ax.boxplot(
            gn,
            patch_artist=True,
            tick_labels=cls_labels,
            showfliers=True,
            flierprops=dict(marker="o", markersize=2.4, alpha=0.35, markerfacecolor="#64748b", markeredgewidth=0),
            medianprops=dict(color="#0F172A", linewidth=1.8),
            whiskerprops=dict(color="#475569", linewidth=1.1),
            capprops=dict(color="#475569", linewidth=1.1),
        )
        for patch, col in zip(bp["boxes"], cls_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
            patch.set_edgecolor("#1e293b")
            patch.set_linewidth(1.0)
        for idx, arr in enumerate(gn, 1):
            med = np.median(arr)
            ax.text(
                idx,
                med * 1.18,
                f"TV={fmt_vi(med, 0)}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.92),
            )
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: fmt_vi(x, 0) if x >= 1 else ""))
        ax.set_title(f"{ds} — Kích thước cây (|V|) theo 4 nhãn\n(Kruskal–Wallis H = {fmt_vi(hn, 2)}, p {p_n_str})", fontsize=11.0, fontweight="bold")
        ax.set_ylabel("Số nút mỗi cây (nút, thang logarit)", fontsize=10.0)
        ax.set_xlabel("Nhãn phân lớp tin đồn (lớp)", fontsize=10.0)
        ax.tick_params(labelsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", ls="--", alpha=0.35)
        plt.tight_layout()
        save_both(fig, f"eda_{tag}_nodes.png")

        # Depth subplot
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        bp = ax.boxplot(
            gd,
            patch_artist=True,
            tick_labels=cls_labels,
            showfliers=True,
            flierprops=dict(marker="o", markersize=2.6, alpha=0.38, markerfacecolor="#64748b", markeredgewidth=0),
            medianprops=dict(color="#0F172A", linewidth=1.8),
            whiskerprops=dict(color="#475569", linewidth=1.1),
            capprops=dict(color="#475569", linewidth=1.1),
        )
        for patch, col in zip(bp["boxes"], cls_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
            patch.set_edgecolor("#1e293b")
            patch.set_linewidth(1.0)
        for idx, arr in enumerate(gd, 1):
            mean_d = np.mean(arr)
            ax.text(
                idx,
                np.percentile(arr, 75) + 0.50,
                f"TB={fmt_vi(mean_d, 2)}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.92),
            )
        ax.set_ylim(0.5, max(d.max() for d in gd) + 1.8)
        ax.set_title(f"{ds} — Độ sâu cực đại theo 4 nhãn\n(Kruskal–Wallis H = {fmt_vi(hd, 2)}, p = {fmt_vi(pd_, 5)})", fontsize=11.0, fontweight="bold")
        ax.set_ylabel("Độ sâu tối đa của cây (tầng)", fontsize=10.0)
        ax.set_xlabel("Nhãn phân lớp tin đồn (lớp)", fontsize=10.0)
        ax.tick_params(labelsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", ls="--", alpha=0.35)
        plt.tight_layout()
        save_both(fig, f"eda_{tag}_depth.png")


def generate_seed_stability_subfigures():
    models_seed = [
        ("TF-IDF-Ridge", "#64748b", "--", "o"),
        ("GraphSAGE-Single", "#1E3A5F", "-.", "s"),
        ("BiGCN-Base", "#B45309", ":", "^"),
        ("EBGCN", "#6D28D9", "-.", "D"),
        ("RAGCL", "#0F766E", "--", "v"),
        ("BiGCN-Plus-Clean", "#7A0019", "-", "*"),
    ]
    seeds = [42, 43, 44, 45, 46]

    for ds, tag, ylims in (
        ("Twitter15", "t15", (0.804, 0.869)),
        ("Twitter16", "t16", (0.822, 0.884)),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for m, col, ls, mk in models_seed:
            path = os.path.join(RESULTS_DIR, f"{ds}_{m}", "results_multiseed.json")
            d = json.load(open(path, encoding="utf-8"))
            ps = d["summary"]["per_seed"]
            ys = [float(ps[str(s)]["Accuracy"]) for s in seeds]
            sstd = float(d["summary"]["std_across_seeds"]["Accuracy"])
            lw = 2.6 if m == "BiGCN-Plus-Clean" else 1.6
            ms = 9.0 if m == "BiGCN-Plus-Clean" else 5.6
            ax.plot(
                seeds,
                ys,
                color=col,
                linestyle=ls,
                marker=mk,
                linewidth=lw,
                markersize=ms,
                label=f"{m} (σ={fmt_vi(sstd, 5)})",
            )
        ax.set_xticks(seeds)
        ax.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=9.8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: fmt_vi(x, 3)))
        ax.tick_params(axis="y", labelsize=9.5)
        ax.set_title(f"{ds} — Độ ổn định Accuracy qua 5 hạt giống", fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Accuracy trung bình 5 folds (thang [0; 1])", fontsize=10.2)
        ax.set_xlabel("Hạt giống ngẫu nhiên (Seed)", fontsize=10.2)
        ax.set_ylim(*ylims)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(fontsize=8.3, loc="lower left", ncol=2, framealpha=0.95, edgecolor="#CBD5E1")
        plt.tight_layout()
        save_both(fig, f"seed_stability_{tag}.png")


def generate_f1_heatmap_subfigures():
    models_hm = [
        "TF-IDF-Ridge",
        "MLP-BoW",
        "GCN-Single",
        "GraphSAGE-Single",
        "BiGCN-Base",
        "EBGCN",
        "RAGCL",
        "BiGCN-Plus-B12",
        "BiGCN-Plus-Clean",
        "BiGCN-Plus-UserID",
    ]
    models_hm_labels = [
        "BiGCN-Plus-UserID*\n(Chẩn đoán rò rỉ)" if m == "BiGCN-Plus-UserID" else m
        for m in models_hm
    ]
    f1_cols = ["F1-NR", "F1-FR", "F1-TR", "F1-UR"]

    for ds, tag, vmin in (("Twitter15", "t15", 0.70), ("Twitter16", "t16", 0.62)):
        mat = np.zeros((len(models_hm), 4), dtype=float)
        for m_idx, m in enumerate(models_hm):
            path = os.path.join(RESULTS_DIR, f"{ds}_{m}", "results_multiseed.json")
            d = json.load(open(path, encoding="utf-8"))
            mean_d = d["summary"]["mean"]
            for k_idx, col in enumerate(f1_cols):
                mat[m_idx, k_idx] = float(mean_d[col])

        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=0.925)
        ax.set_xticks(range(4))
        ax.set_xticklabels(f1_cols, fontsize=10.2, fontweight="bold")
        ax.set_yticks(range(len(models_hm)))
        ax.set_yticklabels(models_hm_labels, fontsize=9.4, fontweight="bold")
        ax.set_xlabel("Chỉ số F1 theo nhãn lớp (4 lớp)", fontsize=10.2)
        ax.set_ylabel("Mô hình đối sánh (*Cảnh báo rò rỉ User-ID — loại khỏi SOTA)", fontsize=9.6)
        ax.set_title(f"{ds} — Điểm F1 theo 4 lớp (TB 25 lượt)", fontsize=11.5, fontweight="bold", pad=10)

        for i in range(len(models_hm)):
            for j in range(4):
                v = mat[i, j]
                txt_col = "white" if v > (vmin + (0.925 - vmin) * 0.58) else "#0F172A"
                fw = "bold" if models_hm[i] == "BiGCN-Plus-Clean" else "normal"
                ax.text(j, i, fmt_vi(v, 5), ha="center", va="center", color=txt_col, fontsize=9.0, fontweight=fw)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Điểm F1 trung bình (thang [0; 1])", fontsize=9.8)
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: fmt_vi(x, 2)))
        cbar.ax.tick_params(labelsize=9.0)
        plt.tight_layout()
        save_both(fig, f"f1_heatmap_{tag}.png")


def _load_model_json(ds, model):
    path = os.path.join(RESULTS_DIR, f"{ds}_{model}", "results_multiseed.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def generate_growth_progression_subfigures():
    """Plot progressive architecture evolution on Twitter15 and Twitter16."""
    stages = [
        ("GCN-Single", "GCN-1D\n(Cấp 1)"),
        ("GAT-Single", "GAT-1D\n(Cấp 1)"),
        ("GraphSAGE-Single", "SAGE-1D\n(Cấp 1)"),
        ("BiGCN-Base", "BiGCN-Base\n(Cấp 2)"),
        ("BiGCN-Plus-B1Only", "B1-Only\n(+8 cấu trúc)"),
        ("BiGCN-Plus-B12", "B1+B2\n(DualSAGE)"),
        ("BiGCN-Plus-Clean", "Plus-Clean\n(+Auto-LOO)"),
        ("BiGCN-Plus-UserID", "Plus-UserID*\n(Cảnh báo rò rỉ)"),
    ]

    for ds, tag in (("Twitter15", "t15"), ("Twitter16", "t16")):
        accs, stds, f1s = [], [], []
        for m, _ in stages:
            d = _load_model_json(ds, m)
            accs.append(float(d["summary"]["mean"]["Accuracy"]))
            stds.append(float(d["summary"]["std_all_runs"]["Accuracy"]))
            f1s.append(float(d["summary"]["mean"]["Macro-F1"]))

        x = np.arange(len(stages))
        clean_idx = len(stages) - 1  # 0..6 are clean progression; index 7 is UserID leakage diagnostic
        x_clean = x[:clean_idx]
        accs_clean = np.array(accs[:clean_idx])
        stds_clean = np.array(stds[:clean_idx])
        f1s_clean = np.array(f1s[:clean_idx])

        fig, ax = plt.subplots(figsize=(9.0, 4.9))
        ax.fill_between(
            x_clean,
            accs_clean - stds_clean,
            accs_clean + stds_clean,
            color="#93C5FD",
            alpha=0.28,
            label="Vùng ±1 độ lệch chuẩn (lộ trình sạch)",
        )
        ax.plot(x_clean, accs_clean, color="#7A0019", marker="o", lw=2.4, ms=7.2, label="Accuracy trung bình (lộ trình sạch)", zorder=4)
        ax.plot(x_clean, f1s_clean, color="#0F766E", ls="--", marker="s", lw=1.9, ms=5.8, label="Macro-F1 trung bình (lộ trình sạch)", zorder=3)

        # Separate dashed diagnostic bridge to UserID leakage reference (NOT part of clean progression)
        ax.plot(
            [x[clean_idx - 1], x[clean_idx]],
            [accs[clean_idx - 1], accs[clean_idx]],
            color="#D97706",
            ls=":",
            lw=1.7,
            zorder=3,
        )
        ax.errorbar(
            [x[clean_idx]],
            [accs[clean_idx]],
            yerr=[stds[clean_idx]],
            fmt="P",
            color="#D97706",
            ecolor="#D97706",
            elinewidth=1.4,
            capsize=4,
            markersize=9.5,
            markeredgecolor="#78350F",
            label="BiGCN-Plus-UserID* (Chẩn đoán rò rỉ — loại khỏi SOTA)",
            zorder=5,
        )

        # Reference horizontal dashed line at BiGCN-Base
        base_acc = accs[3]
        ax.axhline(base_acc, color="#64748B", ls=":", lw=1.3, alpha=0.85, label=f"Mốc BiGCN-Base ({fmt_vi(base_acc, 5)})")

        for i, (m, _) in enumerate(stages):
            va = "bottom"
            dy = stds[i] + 0.004 if i < len(stages) - 1 else -stds[i] - 0.015
            if i == len(stages) - 1:
                va = "top"
            delta = accs[i] - base_acc
            sign = "+" if delta >= 0 else ""
            lbl = f"{fmt_vi(accs[i], 4)}" + (f"\n({sign}{fmt_vi(delta, 4)})" if i >= 4 else "")
            is_clean_best = i == clean_idx - 1
            is_uid = i == clean_idx
            ax.text(
                x[i],
                accs[i] + dy,
                lbl,
                ha="center",
                va=va,
                fontsize=7.9,
                fontweight="bold" if is_clean_best else "normal",
                color="#7A0019" if is_clean_best else ("#B45309" if is_uid else "#0F172A"),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#F59E0B" if is_uid else "#CBD5E1", lw=0.6 if is_uid else 0.5, alpha=0.90),
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in stages], fontsize=8.6)
        ymin = max(0.60, min(accs) - 0.06)
        ymax = min(0.955, max(accs) + max(stds) + 0.042)
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: fmt_vi(v, 2)))
        ax.set_title(f"{ds} — Tăng trưởng hiệu năng theo lộ trình tiến hóa kiến trúc sạch", fontsize=11.6, fontweight="bold")
        ax.set_xlabel("Các mốc kiến trúc sạch (cấp 1 → cấp 3) và mốc cảnh báo rò rỉ User-ID*", fontsize=10.0)
        ax.set_ylabel("Độ chính xác / Macro-F1 (thang [0; 1])", fontsize=10.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(fontsize=8.0, loc="lower right", framealpha=0.94, edgecolor="#CBD5E1")
        plt.tight_layout()
        save_both(fig, f"growth_progression_{tag}.png")


def generate_boxplot_25runs_subfigures():
    """Plot 25-run (5 seeds x 5 folds) Accuracy distributions via boxplots + jittered points."""
    models_bp = [
        "TF-IDF-Ridge",
        "MLP-BoW",
        "GraphSAGE-Single",
        "BiGCN-Base",
        "EBGCN",
        "RAGCL",
        "BiGCN-Plus-B12",
        "BiGCN-Plus-Clean",
        "BiGCN-Plus-UserID",
    ]
    models_bp_labels = [
        "BiGCN-Plus-UserID*\n(Cảnh báo rò rỉ)" if m == "BiGCN-Plus-UserID" else m
        for m in models_bp
    ]
    colors_bp = [
        "#64748B",
        "#94A3B8",
        "#0891B2",
        "#2563EB",
        "#059669",
        "#7C3AED",
        "#0284C7",
        "#7A0019",
        "#D97706",
    ]

    rng = np.random.default_rng(2025)
    for ds, tag in (("Twitter15", "t15"), ("Twitter16", "t16")):
        series = []
        for m in models_bp:
            d = _load_model_json(ds, m)
            pm = d["primary_eval_mode"]
            vals = [float(r["Accuracy"]) for r in d["per_run_records"] if r["eval_mode"] == pm]
            series.append(np.array(vals))

        fig, ax = plt.subplots(figsize=(9.4, 5.1))
        bp = ax.boxplot(
            series,
            patch_artist=True,
            tick_labels=models_bp_labels,
            showfliers=False,
            medianprops=dict(color="#0F172A", linewidth=2.0),
            whiskerprops=dict(color="#475569", linewidth=1.15),
            capprops=dict(color="#475569", linewidth=1.15),
        )
        for idx_p, (patch, col, m_name) in enumerate(zip(bp["boxes"], colors_bp, models_bp)):
            patch.set_facecolor(col)
            patch.set_alpha(0.68)
            patch.set_edgecolor("#78350F" if m_name == "BiGCN-Plus-UserID" else "#1E293B")
            patch.set_linewidth(1.0)
            if m_name == "BiGCN-Plus-UserID":
                patch.set_hatch("//")

        for idx, (arr, col) in enumerate(zip(series, colors_bp), 1):
            jitter = rng.uniform(-0.16, 0.16, size=len(arr))
            ax.scatter(np.full_like(arr, idx) + jitter, arr, s=16, color=col, alpha=0.82, edgecolors="#0F172A", linewidths=0.35, zorder=4)
            med = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            ax.text(
                idx,
                float(arr.max()) + 0.005,
                f"TV={fmt_vi(med, 3)}\n(IQR={fmt_vi(iqr, 3)})",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if idx == 8 else "normal",
                color="#7A0019" if idx == 8 else ("#B45309" if idx == 9 else "#0F172A"),
            )

        all_vals = np.concatenate(series)
        ax.set_ylim(float(all_vals.min()) - 0.020, min(0.985, float(all_vals.max()) + 0.036))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: fmt_vi(v, 2)))
        ax.set_xticks(range(1, len(models_bp) + 1))
        ax.set_xticklabels(models_bp_labels, rotation=24, ha="right", fontsize=9.0)
        ax.set_title(f"{ds} — Phân phối Accuracy qua 25 lượt chạy độc lập (5 seeds × 5 folds)", fontsize=11.8, fontweight="bold")
        ax.set_xlabel("Mô hình đối sánh (*Cảnh báo rò rỉ User-ID — loại khỏi SOTA)", fontsize=10.0)
        ax.set_ylabel("Độ chính xác từng lượt chạy (thang [0; 1])", fontsize=10.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", ls="--", alpha=0.35)
        plt.tight_layout()
        save_both(fig, f"boxplot_25runs_{tag}.png")


def generate_complexity_pareto_subfigures():
    """Plot sec/epoch vs Accuracy trade-off and Pareto frontier across models."""
    from matplotlib.transforms import Bbox

    models_comp = [
        ("MLP-BoW", "Cấp 1"),
        ("GCN-Single", "Cấp 1"),
        ("GAT-Single", "Cấp 1"),
        ("GraphSAGE-Single", "Cấp 1"),
        ("BiGCN-Base", "Cấp 2"),
        ("BiGCN-Base+", "Cấp 2"),
        ("EBGCN", "Cấp 2"),
        ("RAGCL", "Cấp 2"),
        ("BiGCN-Plus-B1Only", "Cấp 3"),
        ("BiGCN-Plus-B2Only", "Cấp 3"),
        ("BiGCN-Plus-B12", "Cấp 3"),
        ("BiGCN-Plus-Clean", "Đề xuất"),
        ("BiGCN-Plus-UserID", "Cảnh báo rò rỉ User-ID"),
        ("TF-IDF-Ridge", "NLP"),
    ]
    grp_style = {
        "NLP": ("#D97706", "D", 70),
        "Cấp 1": ("#64748B", "o", 68),
        "Cấp 2": ("#2563EB", "s", 74),
        "Cấp 3": ("#0284C7", "^", 82),
        "Đề xuất": ("#7A0019", "*", 190),
        "Cảnh báo rò rỉ User-ID": ("#B45309", "P", 115),
    }

    for ds, tag in (("Twitter15", "t15"), ("Twitter16", "t16")):
        pts = []
        for m, grp in models_comp:
            d = _load_model_json(ds, m)
            pm = d["primary_eval_mode"]
            recs = [r for r in d["per_run_records"] if r["eval_mode"] == pm]
            sec = float(np.mean([r["sec_per_ep"] for r in recs]))
            acc = float(d["summary"]["mean"]["Accuracy"])
            pts.append({"model": m, "group": grp, "sec": sec, "acc": acc})

        # Compute clean Pareto frontier (minimize sec, maximize acc; exclude UserID leakage diagnostic)
        clean_pts = sorted([p for p in pts if p["group"] != "Cảnh báo rò rỉ User-ID"], key=lambda p: (p["sec"], -p["acc"]))
        pareto = []
        best_y = -1.0
        for p in clean_pts:
            if p["acc"] > best_y:
                pareto.append(p)
                best_y = p["acc"]

        fig, ax = plt.subplots(figsize=(9.6, 5.4))
        ax.plot(
            [p["sec"] for p in pareto],
            [p["acc"] for p in pareto],
            color="#7A0019",
            ls="--",
            lw=1.8,
            alpha=0.85,
            label="Biên Pareto nhóm mô hình sạch",
            zorder=2,
        )

        seen_grp = set()
        for p in pts:
            col, mk, sz = grp_style[p["group"]]
            lbl = p["group"] if p["group"] not in seen_grp else None
            seen_grp.add(p["group"])
            ax.scatter(p["sec"], p["acc"], c=col, marker=mk, s=sz, edgecolors="#0F172A", linewidths=0.7, label=lbl, zorder=6 if p["group"] in {"Đề xuất", "Cảnh báo rò rỉ User-ID"} else 5)

        secs = [p["sec"] for p in pts]
        accs = [p["acc"] for p in pts]
        ax.set_xlim(-0.03 if ds == "Twitter16" else -0.05, max(secs) + 0.16 * max(secs))
        ax.set_ylim(max(0.60, min(accs) - 0.03), min(0.945, max(accs) + 0.042))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: fmt_vi(v, 2)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: fmt_vi(v, 2)))
        ax.set_title(f"{ds} — Đánh đổi chi phí tính toán (s/epoch) và độ chính xác trên GPU T4", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Thời gian huấn luyện / trích xuất trung bình mỗi epoch (giây/epoch)", fontsize=10.2)
        ax.set_ylabel("Accuracy trung bình 25 lượt (thang [0; 1])", fontsize=10.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(fontsize=8.2, loc="lower right", ncol=2, framealpha=0.94, edgecolor="#CBD5E1")

        # Curated non-overlapping offsets (dx_pt, dy_pt, ha, va) per dataset
        offset_maps = {
            "Twitter15": {
                "BiGCN-Plus-UserID": (-18, 18, "right", "bottom"),
                "BiGCN-Plus-Clean": (22, 22, "left", "bottom"),
                "BiGCN-Plus-B12": (48, 8, "left", "bottom"),
                "BiGCN-Plus-B2Only": (-24, 24, "right", "bottom"),
                "BiGCN-Plus-B1Only": (54, -14, "left", "top"),
                "BiGCN-Base": (-36, 2, "right", "center"),
                "EBGCN": (32, -38, "left", "top"),
                "GraphSAGE-Single": (2, -36, "center", "top"),
                "BiGCN-Base+": (12, -26, "left", "top"),
                "MLP-BoW": (-10, -28, "right", "top"),
                "GAT-Single": (16, -18, "left", "top"),
                "GCN-Single": (16, -14, "left", "top"),
                "RAGCL": (16, 16, "left", "bottom"),
                "TF-IDF-Ridge": (-14, -22, "right", "top"),
            },
            "Twitter16": {
                "BiGCN-Plus-UserID": (20, 14, "left", "bottom"),
                "BiGCN-Plus-Clean": (32, 4, "left", "bottom"),
                "BiGCN-Plus-B12": (46, -14, "left", "top"),
                "EBGCN": (18, -48, "left", "top"),
                "BiGCN-Plus-B1Only": (-12, 46, "right", "bottom"),
                "BiGCN-Base": (8, -68, "center", "top"),
                "BiGCN-Base+": (-16, -42, "right", "top"),
                "BiGCN-Plus-B2Only": (-18, 22, "right", "bottom"),
                "GraphSAGE-Single": (-8, -22, "center", "top"),
                "MLP-BoW": (2, -46, "left", "top"),
                "GAT-Single": (18, -44, "left", "top"),
                "GCN-Single": (16, 12, "left", "bottom"),
                "RAGCL": (16, -18, "left", "top"),
                "TF-IDF-Ridge": (-14, -22, "right", "top"),
            },
        }
        cur_map = offset_maps[ds]
        for p in pts:
            ox, oy, ha, va = cur_map[p["model"]]
            disp_lbl = "BiGCN-Plus-UserID* (rò rỉ)" if p["group"] == "Cảnh báo rò rỉ User-ID" else p["model"]
            ax.annotate(
                disp_lbl,
                xy=(p["sec"], p["acc"]),
                xytext=(ox, oy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7.8,
                fontweight="bold" if p["group"] == "Đề xuất" else "normal",
                color="#7A0019" if p["group"] == "Đề xuất" else ("#B45309" if p["group"] == "Cảnh báo rò rỉ User-ID" else "#1E293B"),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75, alpha=0.75, shrinkA=0, shrinkB=2.5),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#E2E8F0", lw=0.4, alpha=0.92),
                zorder=4,
            )

        plt.tight_layout()
        save_both(fig, f"complexity_pareto_{tag}.png")


def main():
    global RESULTS_DIR, OUT_FIG_DIRS
    parser = argparse.ArgumentParser(description="Generate 400-DPI CT255 report subfigures")
    parser.add_argument("--results_dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    RESULTS_DIR = args.results_dir
    if args.out_dir:
        OUT_FIG_DIRS = [args.out_dir]
    else:
        OUT_FIG_DIRS = [REP_FIG_DIR, RES_FIG_DIR]

    generate_eda_subfigures()
    generate_seed_stability_subfigures()
    generate_f1_heatmap_subfigures()
    generate_growth_progression_subfigures()
    generate_boxplot_25runs_subfigures()
    generate_complexity_pareto_subfigures()


if __name__ == "__main__":
    main()
