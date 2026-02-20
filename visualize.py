"""
visualize.py
Three charts for PECOTA 2025 projection accuracy analysis.

  1. mae_bar_chart       — MAE by stat (counting + rate, side-by-side subplots)
  2. scatter_grid        — Projected vs actual for HR, AVG, OBP, SLG (2x2 grid)
  3. accuracy_heatmap    — Norm. MAE% by position x age group

All charts saved to charts/.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from data_loader import load_and_merge
from main import EVAL_STATS, RATE_STATS, AGE_BINS, AGE_LABELS

warnings.filterwarnings("ignore")

CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# ── Shared style ─────────────────────────────────────────────────────────── #
sns.set_theme(style="whitegrid", font_scale=1.05)
PALETTE   = sns.color_palette("tab10")
POS_ORDER = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"]
AGE_ORDER = AGE_LABELS


# ── 1. MAE bar chart ─────────────────────────────────────────────────────── #

def mae_bar_chart(df: pd.DataFrame, save: bool = True) -> str:
    """
    Two-panel bar chart: counting-stat MAE (left) and rate-stat MAE (right).
    Bars are coloured by direction — orange = PECOTA under-projected,
    blue = PECOTA over-projected (none in 2025 as it turns out).
    """
    count_stats = [s for s in EVAL_STATS if s not in RATE_STATS]
    rate_stats  = [s for s in EVAL_STATS if s in RATE_STATS]

    def _panel_data(stat_list):
        rows = []
        for stat in stat_list:
            error = df[f"{stat}_actual"] - df[f"{stat}_proj"]
            rows.append({
                "stat":  stat.upper(),
                "mae":   error.abs().mean(),
                "bias":  error.mean(),
            })
        return pd.DataFrame(rows)

    count_df = _panel_data(count_stats)
    rate_df  = _panel_data(rate_stats)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("PECOTA 2025 — Mean Absolute Error by Stat", fontsize=14, fontweight="bold")

    for ax, data, title, y_label in [
        (ax1, count_df, "Counting Stats",  "MAE (raw)"),
        (ax2, rate_df,  "Rate Stats",      "MAE (rate)"),
    ]:
        colours = ["#E07B39" if b > 0 else "#4C7BB0" for b in data["bias"]]
        bars = ax.bar(data["stat"], data["mae"], color=colours, width=0.6, edgecolor="white")

        # Value labels on top of each bar
        for bar, row in zip(bars, data.itertuples()):
            fmt = f"{row.mae:.4f}" if row.mae < 0.1 else f"{row.mae:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + bar.get_height() * 0.02,
                fmt, ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

        ax.set_title(title, fontsize=12)
        ax.set_ylabel(y_label)
        ax.set_xlabel("Stat")
        ax.yaxis.set_major_formatter(
            mticker.FormatStrFormatter("%.4f") if rate_df is data else mticker.FormatStrFormatter("%.1f")
        )
        ax.set_axisbelow(True)

    # Legend
    from matplotlib.patches import Patch
    fig.legend(
        handles=[Patch(color="#E07B39", label="PECOTA under-projected"),
                 Patch(color="#4C7BB0", label="PECOTA over-projected")],
        loc="lower center", ncol=2, frameon=False, fontsize=10,
    )
    fig.subplots_adjust(bottom=0.15)

    path = os.path.join(CHARTS_DIR, "mae_by_stat.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return path


# ── 2. Projected vs actual scatter grid ──────────────────────────────────── #

def scatter_grid(df: pd.DataFrame, save: bool = True) -> str:
    """
    2x2 grid: projected vs actual for HR, AVG, OBP, SLG.
    Points coloured by position. Perfect-accuracy diagonal in red.
    Top 5 biggest outliers labelled by last name.
    """
    SCATTER_STATS = [("hr", "HR"), ("avg", "AVG"), ("obp", "OBP"), ("slg", "SLG")]
    pos_list   = sorted(df["pos"].dropna().unique())
    pos_colour = {p: PALETTE[i % len(PALETTE)] for i, p in enumerate(pos_list)}

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.suptitle("PECOTA 2025 — Projected vs Actual", fontsize=14, fontweight="bold")

    for ax, (stat, label) in zip(axes.flat, SCATTER_STATS):
        proj_col   = f"{stat}_proj"
        actual_col = f"{stat}_actual"
        is_rate    = stat in RATE_STATS

        # Per-position scatter
        for pos in pos_list:
            sub = df[df["pos"] == pos]
            ax.scatter(
                sub[proj_col], sub[actual_col],
                color=pos_colour[pos], label=pos,
                alpha=0.75, s=55, edgecolors="white", linewidths=0.4,
            )

        # Perfect-accuracy diagonal
        lo = min(df[proj_col].min(), df[actual_col].min()) * 0.97
        hi = max(df[proj_col].max(), df[actual_col].max()) * 1.03
        ax.plot([lo, hi], [lo, hi], color="crimson", linestyle="--",
                linewidth=1.4, label="Perfect accuracy", zorder=1)

        # Pearson r
        r = df[[proj_col, actual_col]].dropna().corr().iloc[0, 1]
        ax.text(0.04, 0.95, f"r = {r:.3f}", transform=ax.transAxes,
                fontsize=10, va="top", color="#333333")

        # Annotate the 5 biggest absolute-error outliers
        tmp = df.copy()
        tmp["_ae"] = (tmp[actual_col] - tmp[proj_col]).abs()
        top5 = tmp.nlargest(5, "_ae")
        for _, row in top5.iterrows():
            last = row["name"].split()[-1]
            ax.annotate(
                last,
                xy=(row[proj_col], row[actual_col]),
                xytext=(4, 4), textcoords="offset points",
                fontsize=7.5, color="#333333",
            )

        fmt = "%.3f" if is_rate else "%.0f"
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter(fmt))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(fmt))
        ax.set_xlabel(f"Projected {label}")
        ax.set_ylabel(f"Actual {label}")
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    # Single shared legend for positions
    handles, labels = axes.flat[0].get_legend_handles_labels()
    pos_h = [(h, l) for h, l in zip(handles, labels) if l in pos_list]
    fig.legend(
        [h for h, _ in pos_h], [l for _, l in pos_h],
        title="Position", loc="lower center", ncol=len(pos_list),
        frameon=False, fontsize=9, title_fontsize=9,
    )
    fig.subplots_adjust(hspace=0.35, wspace=0.28, bottom=0.1)

    path = os.path.join(CHARTS_DIR, "scatter_proj_vs_actual.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return path


# ── 3. Accuracy heatmap — position x age group ───────────────────────────── #

def accuracy_heatmap(df: pd.DataFrame, save: bool = True) -> str:
    """
    Heatmap of composite Norm. MAE% (avg % error across all 9 stats)
    broken down by position (rows) and age group (columns).
    Grey cells = no qualified players in that combination.
    """
    df = df.copy()
    df["age_group"] = pd.cut(
        df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False
    )

    # Build Norm.MAE% for every position × age_group cell
    records = []
    for (pos, age_grp), gdf in df.groupby(["pos", "age_group"], observed=True):
        if len(gdf) == 0:
            continue
        norm_maes = []
        for stat in EVAL_STATS:
            proj_col   = f"{stat}_proj"
            actual_col = f"{stat}_actual"
            if proj_col not in gdf or actual_col not in gdf:
                continue
            mae        = (gdf[actual_col] - gdf[proj_col]).abs().mean()
            mean_act   = gdf[actual_col].mean()
            if mean_act:
                norm_maes.append(mae / abs(mean_act) * 100)
        if norm_maes:
            records.append({"pos": pos, "age_group": str(age_grp),
                            "norm_mae": np.mean(norm_maes)})

    heat_df = pd.DataFrame(records)
    matrix  = (
        heat_df.pivot(index="pos", columns="age_group", values="norm_mae")
               .reindex(index=POS_ORDER, columns=AGE_ORDER)
    )

    # Annotation: show value + N in each cell
    counts = pd.crosstab(df["pos"], df["age_group"].astype(str))
    counts = counts.reindex(index=POS_ORDER, columns=AGE_ORDER, fill_value=0)

    annot = matrix.copy().astype(object)
    for pos in matrix.index:
        for age in matrix.columns:
            val = matrix.loc[pos, age]
            n   = counts.loc[pos, age] if (pos in counts.index and age in counts.columns) else 0
            annot.loc[pos, age] = f"{val:.1f}%\nn={n}" if pd.notna(val) else "—"

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.suptitle(
        "PECOTA 2025 Accuracy by Position & Age Group\n"
        "Norm. MAE% = avg % error across 9 stats (lower = more accurate)",
        fontsize=12, fontweight="bold",
    )

    sns.heatmap(
        matrix,
        annot=annot, fmt="",
        cmap="YlOrRd",
        linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Norm. MAE%", "shrink": 0.8},
        ax=ax,
        mask=matrix.isna(),
    )

    # Grey out empty cells
    empty_mask = matrix.isna()
    sns.heatmap(
        empty_mask.astype(float),
        annot=[[("—" if empty_mask.loc[r, c] else "") for c in matrix.columns]
               for r in matrix.index],
        fmt="", cmap=["#CCCCCC"], alpha=0.6,
        linewidths=0.6, linecolor="white",
        cbar=False, ax=ax,
        mask=~empty_mask,
    )

    ax.set_xlabel("Age Group", fontsize=11)
    ax.set_ylabel("Position", fontsize=11)
    ax.tick_params(left=False, bottom=False)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)

    path = os.path.join(CHARTS_DIR, "accuracy_heatmap.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    return path


# ── Entry point ──────────────────────────────────────────────────────────── #

def main():
    df = load_and_merge()
    print(f"\nGenerating charts -> {CHARTS_DIR}/\n")
    mae_bar_chart(df)
    scatter_grid(df)
    accuracy_heatmap(df)
    print("\nDone.")


if __name__ == "__main__":
    main()
