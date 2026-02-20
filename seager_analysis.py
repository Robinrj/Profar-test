"""
seager_analysis.py
Merges seager.csv with the main projections + actuals dataframe, then runs
a correlation analysis to test two hypotheses about *higher* SEAGER scores:

  H1 (Accuracy)      — Do higher-SEAGER hitters produce larger absolute errors?
                        i.e., are elite contact/damage profiles systematically
                        harder for PECOTA to pin down?

  H2 (Outperformance) — Do higher-SEAGER hitters beat their PECOTA projections
                         by more than lower-SEAGER hitters do?
                         i.e., does PECOTA undervalue elite batted-ball quality?

All errors are *normalised* (divided by the population mean of that stat's
actuals) so counting stats and rate stats are comparable on the same scale.

Outputs
-------
  - Printed correlation table (Pearson r + p-value, per stat and composite)
  - charts/seager_vs_outperformance.png  — scatter with regression line
  - charts/seager_correlations.png       — horizontal bar chart of per-stat r values
"""

import os
import unicodedata
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

from data_loader import load_and_merge
from main import EVAL_STATS, RATE_STATS

warnings.filterwarnings("ignore")

SEAGER_PATH = "data/seager.csv"
CHARTS_DIR  = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)


# ── Helpers ──────────────────────────────────────────────────────────────── #

def _normalize_name(s: str) -> str:
    s = s.replace("\ufffd", "")
    s = unicodedata.normalize("NFD", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()


# ── Load & merge ─────────────────────────────────────────────────────────── #

def load_seager(path: str = SEAGER_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["_name_key"] = df["Name"].astype(str).apply(_normalize_name)
    return df


def merge_seager(main_df: pd.DataFrame, seager_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join seager_df onto main_df on normalised player name.
    Returns only the rows that matched (inner join result), keeping all
    columns from main_df plus SEAGER and the supporting metrics.
    """
    main = main_df.copy()
    main["_name_key"] = main["name"].astype(str).apply(_normalize_name)

    seager_cols = ["_name_key", "SEAGER", "Damage/BBE (%)", "90th Pctile EV",
                   "Max EV", "Pulled FB (%)", "Selectivity (%)",
                   "Hittable Pitch Take (%)", "Chase (%)", "Z-Contact (%)",
                   "Whiff vs. Secondaries (%)", "Contact Over Expected (%)"]
    seager_keep = [c for c in seager_cols if c in seager_df.columns]

    merged = main.merge(seager_df[seager_keep], on="_name_key", how="inner")
    merged = merged.drop(columns=["_name_key"])

    unmatched = set(seager_df["_name_key"]) - set(main["_name_key"])
    if unmatched:
        orig = seager_df[seager_df["_name_key"].isin(unmatched)]["Name"].tolist()
        print(f"  Seager rows not matched to main df: {orig}")

    print(f"  Seager players matched: {len(merged)} / {len(seager_df)}")
    return merged


# ── Composite error scores ────────────────────────────────────────────────── #

def add_composite_errors(df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each player add:
      - {stat}_norm_error  : (actual - proj) / population mean(actual)
      - composite_outperf  : mean of all normalised signed errors  (+ = beat projection)
      - composite_mae      : mean of all normalised absolute errors (lower = more accurate)

    ref_df is the full 145-player frame used to compute population means,
    so normalisation isn't biased by the 25-player SEAGER subset.
    """
    df = df.copy()
    norm_errors = []

    for stat in EVAL_STATS:
        proj_col   = f"{stat}_proj"
        actual_col = f"{stat}_actual"
        if proj_col not in df.columns or actual_col not in df.columns:
            continue

        pop_mean = ref_df[actual_col].mean()
        if pop_mean == 0:
            continue

        col = f"{stat}_norm_error"
        df[col] = (df[actual_col] - df[proj_col]) / abs(pop_mean)
        norm_errors.append(col)

    df["composite_outperf"] = df[norm_errors].mean(axis=1)
    df["composite_mae"]     = df[norm_errors].abs().mean(axis=1)
    return df


# ── Correlation analysis ──────────────────────────────────────────────────── #

def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pearson r and p-value between SEAGER and:
      - composite_outperf  (H2)
      - composite_mae      (H1)
      - each stat's normalised error

    Returns a DataFrame of results.
    """
    targets = {
        "Composite Outperf.": "composite_outperf",
        "Composite MAE":      "composite_mae",
    }
    for stat in EVAL_STATS:
        col = f"{stat}_norm_error"
        if col in df.columns:
            targets[f"{stat.upper()} error"] = col

    rows = []
    x = df["SEAGER"].values

    for label, col in targets.items():
        y = df[col].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 3:
            continue
        r, p = stats.pearsonr(x[mask], y[mask])
        rho, p_sp = stats.spearmanr(x[mask], y[mask])
        rows.append({
            "Metric":      label,
            "Pearson r":   r,
            "p-value":     p,
            "Spearman rho": rho,
            "p (Spearman)": p_sp,
            "N":           int(mask.sum()),
            "Significant": "Yes" if p < 0.05 else "No",
        })

    return pd.DataFrame(rows)


def print_correlation_results(results: pd.DataFrame) -> None:
    w = 80
    print()
    print("SEAGER Score vs. PECOTA Projection Error — Correlation Analysis")
    print("=" * w)
    print(f"  n = {results['N'].iloc[0]} players  |  "
          f"Positive r = higher SEAGER -> larger value of metric")
    print(f"  Significance threshold: p < 0.05")
    print("-" * w)
    print(f"  {'Metric':<26} {'Pearson r':>10} {'p-value':>10} "
          f"{'Spearman r':>12} {'p':>10}  {'Sig':>4}")
    print("-" * w)

    for _, row in results.iterrows():
        sig = "*" if row["Significant"] == "Yes" else " "
        print(f"  {row['Metric']:<26} {row['Pearson r']:>10.3f} "
              f"{row['p-value']:>10.3f} {row['Spearman rho']:>12.3f} "
              f"{row['p (Spearman)']:>10.3f}  {sig:>4}")

    print("-" * w)

    # Plain-English summary
    comp = results[results["Metric"] == "Composite Outperf."].iloc[0]
    mae  = results[results["Metric"] == "Composite MAE"].iloc[0]

    print()
    print("  Summary (framed around higher SEAGER scores):")

    # H1: accuracy
    h1_dir  = "larger" if mae["Pearson r"] > 0 else "smaller"
    h1_sig  = "sig." if mae["Significant"] == "Yes" else "not sig."
    h1_str  = "harder" if mae["Pearson r"] > 0 else "easier"
    print(f"  H1 (Accuracy)       r={mae['Pearson r']:+.3f}, p={mae['p-value']:.3f} : "
          f"higher-SEAGER hitters had {h1_dir} absolute errors "
          f"-> {h1_str} for PECOTA to project ({h1_sig}).")

    # H2: outperformance
    h2_dir  = "beat" if comp["Pearson r"] > 0 else "fell short of"
    h2_sig  = "sig." if comp["Significant"] == "Yes" else "not sig."
    h2_str  = "moderate" if abs(comp["Pearson r"]) > 0.3 else "weak"
    print(f"  H2 (Outperformance) r={comp['Pearson r']:+.3f}, p={comp['p-value']:.3f} : "
          f"higher-SEAGER hitters {h2_dir} their PECOTA projections more "
          f"({h2_str} effect, {h2_sig}).")
    print()


# ── Charts ───────────────────────────────────────────────────────────────── #

def seager_scatter(df: pd.DataFrame, save: bool = True) -> str:
    """
    SEAGER score vs composite outperformance, one point per player.
    Regression line + 95% CI band. Players labelled by last name.
    """
    x   = df["SEAGER"]
    y   = df["composite_outperf"]
    r, p = stats.pearsonr(x, y)

    fig, ax = plt.subplots(figsize=(10, 7))

    # Regression band via seaborn
    sns.regplot(x=x, y=y, ax=ax, scatter=False,
                line_kws={"color": "crimson", "linewidth": 1.5},
                ci=95, color="crimson")

    # Scatter coloured by outperformance direction
    colours = ["#E07B39" if v > 0 else "#4C7BB0" for v in y]
    ax.scatter(x, y, c=colours, s=80, zorder=5, edgecolors="white", linewidths=0.5)

    # Label every player
    for _, row in df.iterrows():
        last = row["name"].split()[-1]
        ax.annotate(
            last,
            xy=(row["SEAGER"], row["composite_outperf"]),
            xytext=(5, 4), textcoords="offset points",
            fontsize=8, color="#222222",
        )

    ax.axhline(0, color="#888888", linewidth=0.9, linestyle="--")
    ax.set_xlabel("SEAGER Score", fontsize=12)
    ax.set_ylabel("Composite Outperformance\n(mean normalised error across 9 stats)", fontsize=11)
    ax.set_title(
        f"SEAGER Score vs. PECOTA Outperformance (n={len(df)})\n"
        f"Pearson r = {r:+.3f}  |  p = {p:.3f}",
        fontsize=12, fontweight="bold",
    )

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#E07B39", label="Beat projection"),
                        Patch(color="#4C7BB0", label="Missed projection")],
              frameon=False, fontsize=9)

    path = os.path.join(CHARTS_DIR, "seager_vs_outperformance.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


def seager_correlations_bar(results: pd.DataFrame, save: bool = True) -> str:
    """
    Horizontal bar chart of Pearson r for each stat's signed error vs SEAGER.
    Bars coloured by sign; significant results marked with *.
    """
    # Keep per-stat rows only
    stat_rows = results[results["Metric"].str.endswith("error")].copy()
    stat_rows["label"] = stat_rows.apply(
        lambda r: r["Metric"].replace(" error", "") + ("*" if r["Significant"] == "Yes" else ""),
        axis=1,
    )
    stat_rows = stat_rows.sort_values("Pearson r")

    colours = ["#E07B39" if r > 0 else "#4C7BB0" for r in stat_rows["Pearson r"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(stat_rows["label"], stat_rows["Pearson r"],
                   color=colours, edgecolor="white", height=0.6)

    for bar, (_, row) in zip(bars, stat_rows.iterrows()):
        val = row["Pearson r"]
        ax.text(
            val + (0.01 if val >= 0 else -0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center", ha="left" if val >= 0 else "right",
            fontsize=9,
        )

    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_xlabel("Pearson r  (SEAGER vs. normalised signed error)", fontsize=10)
    ax.set_title(
        "SEAGER Correlation with Per-Stat Projection Error\n"
        "Positive = higher SEAGER -> beat projection more  |  * p < 0.05",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlim(-0.6, 0.6)

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#E07B39", label="Outperformed projection"),
                        Patch(color="#4C7BB0", label="Underperformed projection")],
              frameon=False, fontsize=9, loc="lower right")

    path = os.path.join(CHARTS_DIR, "seager_correlations.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


def seager_facet_scatter(df: pd.DataFrame, results: pd.DataFrame, save: bool = True) -> str:
    """
    3x3 grid: SEAGER score vs normalised signed error for each of the 9 stats.
    Each panel includes a regression line + 95% CI, the Pearson r annotated
    in the corner, a zero-error reference line, and last-name labels for the
    3 biggest absolute outliers. Panels are ordered strongest-to-weakest |r|.
    """
    # Order panels by absolute Pearson r (strongest relationship first)
    stat_r = (
        results[results["Metric"].str.endswith("error")]
        .assign(stat=lambda d: d["Metric"].str.replace(" error", "", regex=False).str.lower())
        .set_index("stat")[["Pearson r", "p-value", "Significant"]]
    )
    ordered_stats = stat_r["Pearson r"].abs().sort_values(ascending=False).index.tolist()

    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    fig.suptitle(
        "SEAGER Score vs. Per-Stat PECOTA Projection Error\n"
        "Positive error = actual > projected  |  panels ordered by |r|",
        fontsize=13, fontweight="bold",
    )

    for ax, stat in zip(axes.flat, ordered_stats):
        col      = f"{stat}_norm_error"
        r        = stat_r.loc[stat, "Pearson r"]
        p        = stat_r.loc[stat, "p-value"]
        sig      = stat_r.loc[stat, "Significant"] == "Yes"

        x = df["SEAGER"]
        y = df[col]

        # Regression band
        sns.regplot(x=x, y=y, ax=ax, scatter=False, ci=95,
                    line_kws={"color": "crimson", "linewidth": 1.4},
                    color="crimson")

        # Scatter coloured by over/under performance
        colours = ["#E07B39" if v > 0 else "#4C7BB0" for v in y]
        ax.scatter(x, y, c=colours, s=55, zorder=5,
                   edgecolors="white", linewidths=0.4)

        # Zero line
        ax.axhline(0, color="#888888", linewidth=0.8, linestyle="--", zorder=1)

        # Label 3 biggest outliers by last name
        tmp = df.copy()
        tmp["_ae"] = y.abs()
        for _, row in tmp.nlargest(3, "_ae").iterrows():
            last = row["name"].split()[-1]
            ax.annotate(last, xy=(row["SEAGER"], row[col]),
                        xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color="#222222")

        # r annotation — bold if significant
        r_txt = f"r = {r:+.3f}" + ("*" if sig else "")
        ax.text(0.05, 0.95, r_txt, transform=ax.transAxes,
                fontsize=9, va="top",
                fontweight="bold" if sig else "normal",
                color="crimson" if sig else "#444444")

        ax.set_title(stat.upper(), fontsize=11, fontweight="bold")
        ax.set_xlabel("SEAGER", fontsize=9)
        ax.set_ylabel("Norm. error", fontsize=9)
        ax.tick_params(labelsize=8)

    fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.88)

    # Shared legend
    from matplotlib.patches import Patch
    fig.legend(
        handles=[Patch(color="#E07B39", label="Beat projection"),
                 Patch(color="#4C7BB0", label="Missed projection"),],
        loc="lower center", ncol=2, frameon=False, fontsize=10,
        bbox_to_anchor=(0.5, 0.01),
    )

    path = os.path.join(CHARTS_DIR, "seager_facet_scatter.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
    return path


# ── Entry point ──────────────────────────────────────────────────────────── #

def main():
    # Full 145-player frame for population means
    full_df   = load_and_merge()
    seager_df = load_seager()

    print("\nMerging SEAGER data...")
    merged = merge_seager(full_df, seager_df)

    print("Computing composite error scores...")
    merged = add_composite_errors(merged, ref_df=full_df)

    print("\nTop 10 by SEAGER score:")
    cols = ["name", "SEAGER", "composite_outperf", "composite_mae",
            "hr_proj", "hr_actual", "slg_proj", "slg_actual"]
    print(merged.nlargest(10, "SEAGER")[cols].to_string(index=False))

    results = correlation_analysis(merged)
    print_correlation_results(results)

    out_path = "data/seager_merged.csv"
    merged.to_csv(out_path, index=False)
    print(f"Saved: {out_path}  ({len(merged)} rows, {len(merged.columns)} columns)")

    print("Generating charts...")
    seager_scatter(merged)
    seager_correlations_bar(results)
    seager_facet_scatter(merged, results)
    print("Done.")

    return merged, results


if __name__ == "__main__":
    main()
