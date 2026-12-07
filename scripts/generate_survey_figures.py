# -*- coding: utf-8 -*-
"""
Generate 400-DPI Vietnamese overview figures for the 87 surveyed papers (2017-2026)
matching Table 2.1, Table 2.2, and Section 2.2.3 in main.tex (eliminating the legacy
87 vs 90 and 26 vs 30 mismatches).
"""
import argparse
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_DIR = os.path.abspath(os.path.join(ROOT_DIR, "..", "BaoCao_CT255_NghiepVuThongMinh", "figures"))

TOTAL_PAPERS = 87

# Exact counts verified directly from Table 2.1, Table 2.2, and Section 2.2.3
YEAR_COUNTS = [
    ("2017", 1),
    ("2021", 1),
    ("2023", 15),
    ("2024", 29),
    ("2025", 38),
    ("2026", 3),
]

METHOD_GROUPS = [
    ("Nhóm 5: Đồ thị dị thể / Động / Tương phản", 30, "#7A0019"),
    ("Nhóm 4: Đồ thị lan truyền / TextGCN / Bi-GCN", 17, "#1E3A5F"),
    ("Nhóm 3: Kiểm chứng tuyên bố & LLM", 16, "#0F766E"),
    ("Nhóm 2: Nội dung văn bản & PLM", 16, "#B45309"),
    ("Nhóm 1: Khảo sát & Bộ chuẩn", 8, "#64748B"),
]

DATASET_GROUPS = [
    ("Twitter15 & Twitter16", 26, "#7A0019"),
    ("Văn bản & Fact-Checking", 20, "#1E3A5F"),
    ("FakeNewsNet / UPFD", 11, "#0F766E"),
    ("Webgraph & đa sự kiện", 9, "#B45309"),
    ("Khảo sát đa bộ chuẩn", 8, "#64748B"),
    ("PHEME / RumorEval / FibVID", 7, "#0284C7"),
    ("Sina Weibo & DRWeibo", 6, "#6D28D9"),
]

LANGUAGE_GROUPS = [
    ("Tiếng Anh", 53, "#1E3A5F"),
    ("Song ngữ Anh–Trung", 19, "#0F766E"),
    ("Đa ngôn ngữ", 12, "#B45309"),
    ("Tiếng Trung", 3, "#6D28D9"),
    ("Tiếng Việt (cây lan truyền)", 0, "#7A0019"),
]


def _fmt_pct(cnt):
    return f"{(100.0 * cnt / TOTAL_PAPERS):.1f}%".replace(".", ",")


def verify_against_tex(tex_path):
    """Parse Table 2.1 in main.tex and verify exact year & 5-group method totals (N=87)."""
    with open(tex_path, "r", encoding="utf-8") as f:
        tex = f.read()

    start = tex.index(r"\label{tab:literature-survey}")
    end = tex.index(r"\label{tab:dataset-grouping}", start)
    tbl = tex[start:end]

    rows = []
    cur_grp = "Nhóm 1"
    for line in tbl.splitlines():
        m_g = re.search(r"Nhóm\s+(\d+)", line)
        if (r"\multicolumn{7}" in line or r"\textbf{Nhóm" in line) and m_g:
            cur_grp = f"Nhóm {m_g.group(1)}"
        m_r = re.match(r"^\s*(\d{1,2})\s*&\s*(.+?)\s*&\s*(.+?)\s*&", line)
        if m_r:
            title = m_r.group(2)
            yrs = re.findall(r"\((\d{4})\)", title)
            assert yrs, f"Missing year in row {m_r.group(1)}: {title}"
            rows.append((int(m_r.group(1)), cur_grp, int(yrs[-1])))

    assert len(rows) == TOTAL_PAPERS, f"Expected {TOTAL_PAPERS} rows in Table 2.1, found {len(rows)}"

    yr_counter = Counter(str(r[2]) for r in rows)
    for yr, cnt in YEAR_COUNTS:
        assert yr_counter[yr] == cnt, f"Year {yr} mismatch: tex={yr_counter[yr]}, script={cnt}"

    grp_counter = Counter(r[1] for r in rows)
    expected_grp_map = {
        "Nhóm 1": 8,
        "Nhóm 2": 16,
        "Nhóm 3": 16,
        "Nhóm 4": 17,
        "Nhóm 5": 30,
    }
    for g, cnt in expected_grp_map.items():
        assert grp_counter[g] == cnt, f"Group {g} mismatch: tex={grp_counter[g]}, script={cnt}"

    assert sum(c for _, c, _ in DATASET_GROUPS) == TOTAL_PAPERS
    assert sum(c for _, c, _ in LANGUAGE_GROUPS) == TOTAL_PAPERS
    print(f"Verified Table 2.1 in {tex_path}: N={len(rows)} papers, years & 5 method groups match 100%.")


def _style_clean_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, ls="--", alpha=0.35)


def plot_distribution_by_year(out_dir):
    years = [y for y, _ in YEAR_COUNTS]
    counts = [c for _, c in YEAR_COUNTS]
    colors = ["#64748B", "#64748B", "#1E3A5F", "#0F766E", "#7A0019", "#B45309"]

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    x = np.arange(len(years))
    bars = ax.bar(x, counts, width=0.58, color=colors, alpha=0.88, edgecolor="#1E293B", linewidth=0.8)

    for bar, c in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            c + 0.8,
            f"{c}\n({_fmt_pct(c)})",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold" if c >= 15 else "normal",
            color="#0F172A",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(years, fontsize=10.0, fontweight="bold")
    ax.set_ylim(0, max(counts) + 7.5)
    ax.set_xlabel("Năm công bố công trình nghiên cứu (2017–2026)", fontsize=10.0)
    ax.set_ylabel("Số lượng công trình (bài)", fontsize=10.0)
    ax.set_title("Phân bố 87 bài báo khảo sát theo năm công bố (2017–2026)", fontsize=11.3, fontweight="bold", pad=10)
    _style_clean_ax(ax, grid_axis="y")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "fig1_distribution_by_year.png")
    fig.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_horizontal_bars(items, title, xlabel, filename, out_dir, figsize=(7.6, 4.4)):
    labels = [x[0] for x in items][::-1]
    counts = [x[1] for x in items][::-1]
    colors = [x[2] for x in items][::-1]

    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(labels))
    bars = ax.barh(y, counts, height=0.60, color=colors, alpha=0.88, edgecolor="#1E293B", linewidth=0.8)

    max_c = max(counts)
    for bar, c, lbl in zip(bars, counts, labels):
        txt = f"{c} ({_fmt_pct(c)})"
        is_zero_vi = c == 0 and "Tiếng Việt" in lbl
        if is_zero_vi:
            txt = "0 (0,0%) — Khoảng trống nghiên cứu"
        ax.text(
            c + max_c * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            ha="left",
            va="center",
            fontsize=8.8,
            fontweight="bold" if (c >= 20 or is_zero_vi) else "normal",
            color="#7A0019" if is_zero_vi else "#0F172A",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.4, fontweight="bold")
    ax.set_xlim(0, max_c * 1.42)
    ax.set_xlabel(xlabel, fontsize=10.0)
    ax.set_title(title, fontsize=11.1, fontweight="bold", pad=10)
    _style_clean_ax(ax, grid_axis="x")
    plt.tight_layout()
    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate synchronized 87-paper survey figures (Figure 2.1)")
    parser.add_argument("--verify_tex", type=str, default=None, help="Optional path to main.tex to verify counts")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    assert sum(c for _, c in YEAR_COUNTS) == TOTAL_PAPERS
    assert sum(c for _, c, _ in METHOD_GROUPS) == TOTAL_PAPERS
    assert sum(c for _, c, _ in DATASET_GROUPS) == TOTAL_PAPERS
    assert sum(c for _, c, _ in LANGUAGE_GROUPS) == TOTAL_PAPERS

    if args.verify_tex:
        verify_against_tex(args.verify_tex)

    os.makedirs(args.out_dir, exist_ok=True)
    plot_distribution_by_year(args.out_dir)
    plot_horizontal_bars(
        METHOD_GROUPS,
        "Phân bố 87 bài báo khảo sát theo 05 nhóm phương pháp",
        "Số lượng bài báo (Tổng N = 87, Đồ thị = 54,0%)",
        "fig2_distribution_by_method.png",
        args.out_dir,
        figsize=(8.2, 4.4),
    )
    plot_horizontal_bars(
        DATASET_GROUPS,
        "Phân bố 87 bài báo khảo sát theo 07 nhóm dữ liệu chuẩn",
        "Số lượng bài báo theo phân nhóm Bảng 2.2 (Tổng N = 87)",
        "fig3_distribution_by_dataset.png",
        args.out_dir,
        figsize=(8.0, 4.7),
    )
    plot_horizontal_bars(
        LANGUAGE_GROUPS,
        "Phân bố 87 bài báo khảo sát theo ngôn ngữ dữ liệu",
        "Số lượng bài báo (Tổng N = 87)",
        "fig4_distribution_by_language.png",
        args.out_dir,
        figsize=(8.0, 4.3),
    )


if __name__ == "__main__":
    main()
