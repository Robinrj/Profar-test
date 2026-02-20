import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_and_merge

DATA_DIR = "data"


def compute_accuracy(df: pd.DataFrame, projected_col: str, actual_col: str) -> pd.DataFrame:
    df = df.copy()
    df["error"] = df[actual_col] - df[projected_col]
    df["abs_error"] = df["error"].abs()
    df["pct_error"] = df["error"] / df[actual_col].replace(0, np.nan) * 100
    return df


def summary_stats(df: pd.DataFrame) -> dict:
    return {
        "mae": df["abs_error"].mean(),
        "rmse": np.sqrt((df["error"] ** 2).mean()),
        "bias": df["error"].mean(),
        "median_abs_error": df["abs_error"].median(),
    }


def plot_error_distribution(df: pd.DataFrame, stat: str, output_path: str = None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"PECOTA Projection Error — {stat}")

    sns.histplot(df["error"], bins=30, kde=True, ax=axes[0])
    axes[0].axvline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Error (Actual − Projected)")
    axes[0].set_title("Error Distribution")

    sns.scatterplot(data=df, x="projected", y="actual", alpha=0.5, ax=axes[1])
    lims = [
        min(df["projected"].min(), df["actual"].min()),
        max(df["projected"].max(), df["actual"].max()),
    ]
    axes[1].plot(lims, lims, "r--", label="Perfect Accuracy")
    axes[1].set_xlabel("Projected")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Projected vs. Actual")
    axes[1].legend()

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Plot saved to {output_path}")
    else:
        plt.show()


EVAL_STATS = ["hr", "rbi", "bb", "sb", "r", "avg", "obp", "slg", "babip"]

# Stats reported as decimals — format to 4 dp instead of 1
RATE_STATS = {"avg", "obp", "slg", "babip"}


def mae_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate MAE and mean error (bias) for each stat in EVAL_STATS.

    Parameters
    ----------
    df : pd.DataFrame
        Merged dataframe from load_and_merge(), containing
        {stat}_proj and {stat}_actual columns.

    Returns
    -------
    pd.DataFrame
        One row per stat with columns:
          Stat, MAE, Bias (mean signed error, + = PECOTA underestimated),
          and a plain-English Over/Under label.
    """
    rows = []
    for stat in EVAL_STATS:
        proj_col   = f"{stat}_proj"
        actual_col = f"{stat}_actual"
        if proj_col not in df.columns or actual_col not in df.columns:
            continue

        error = df[actual_col] - df[proj_col]
        mae   = error.abs().mean()
        bias  = error.mean()
        direction = "Under" if bias > 0 else "Over"   # PECOTA under/over-estimated

        rows.append({
            "Stat":      stat.upper(),
            "MAE":       mae,
            "Bias":      bias,
            "Direction": f"PECOTA {direction}",
        })

    return pd.DataFrame(rows).set_index("Stat")


def print_mae_summary(df: pd.DataFrame) -> None:
    """Print a formatted MAE summary table to stdout."""
    summary = mae_summary(df)

    header = f"{'Stat':<8}  {'MAE':>8}  {'Bias':>8}  {'':>20}"
    print()
    print("PECOTA 2025 Projection Accuracy")
    print("=" * 52)
    print(f"{'Stat':<8}  {'MAE':>8}  {'Bias':>8}  {'':>20}")
    print("-" * 52)

    for stat, row in summary.iterrows():
        is_rate = stat.lower() in RATE_STATS
        fmt     = ".4f" if is_rate else ".1f"
        mae_s   = format(row["MAE"],  fmt)
        bias_s  = ("+" if row["Bias"] >= 0 else "") + format(row["Bias"], fmt)
        print(f"{stat:<8}  {mae_s:>8}  {bias_s:>8}  {row['Direction']}")

    print("-" * 52)
    print("Bias = mean(actual - projected). Positive = PECOTA underestimated.")
    print()


# ── Projection misses ────────────────────────────────────────────────────── #

def top_misses(df: pd.DataFrame, stat: str, n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return the n biggest outperformers and underperformers for a single stat.

    Parameters
    ----------
    df   : merged DataFrame from load_and_merge()
    stat : lowercase stat name, e.g. 'hr'
    n    : number of players to return in each direction

    Returns
    -------
    (overperformed, underperformed) — each a DataFrame with columns:
      Player, Pos, Team, Projected, Actual, Diff
    sorted by abs(Diff) descending.
    """
    proj_col   = f"{stat}_proj"
    actual_col = f"{stat}_actual"

    tmp = df[["name", "pos", "team_actual", proj_col, actual_col]].copy()
    tmp.columns = ["Player", "Pos", "Team", "Projected", "Actual"]
    tmp["Diff"] = tmp["Actual"] - tmp["Projected"]

    over  = tmp[tmp["Diff"] > 0].nlargest(n,  "Diff").reset_index(drop=True)
    under = tmp[tmp["Diff"] < 0].nsmallest(n, "Diff").reset_index(drop=True)

    over.index  += 1
    under.index += 1

    return over, under


def print_top_misses(df: pd.DataFrame, stats: list = None, n: int = 20) -> None:
    """
    Print top-n outperformers and underperformers for each stat.

    Parameters
    ----------
    df    : merged DataFrame from load_and_merge()
    stats : list of stat names to print; defaults to EVAL_STATS
    n     : number of players per direction
    """
    if stats is None:
        stats = EVAL_STATS

    for stat in stats:
        proj_col   = f"{stat}_proj"
        actual_col = f"{stat}_actual"
        if proj_col not in df.columns or actual_col not in df.columns:
            continue

        is_rate = stat in RATE_STATS
        fmt     = ".4f" if is_rate else ".0f"
        diff_fmt = "+.4f" if is_rate else "+.0f"

        over, under = top_misses(df, stat, n)

        label = stat.upper()
        w = 67
        print()
        print(f"{'=' * w}")
        print(f"  Top {n} Projection Misses : {label}")
        print(f"{'=' * w}")

        for title, group in [("Outperformed  (actual > projected)", over),
                              ("Underperformed (actual < projected)", under)]:
            print(f"\n  {title}")
            print(f"  {'':>3}  {'Player':<22} {'Pos':<4} {'Team':<5} "
                  f"{'Proj':>8} {'Actual':>8} {'Diff':>9}")
            print(f"  {'-' * 62}")
            for rank, row in group.iterrows():
                proj_s   = format(row["Projected"], fmt)
                actual_s = format(row["Actual"],    fmt)
                diff_s   = format(row["Diff"],      diff_fmt)
                pos      = str(row["Pos"]) if pd.notna(row["Pos"]) else "—"
                print(f"  {rank:>3}. {row['Player']:<22} {pos:<4} {row['Team']:<5} "
                      f"{proj_s:>8} {actual_s:>8} {diff_s:>9}")

    print()


# ── Breakdown helpers ────────────────────────────────────────────────────── #

AGE_BINS   = [0,  25,  30,  35, 200]
AGE_LABELS = ["Under 25", "25-29", "30-34", "35+"]

COUNT_STATS = [s for s in EVAL_STATS if s not in RATE_STATS]   # HR RBI BB SB R
RATE_STATS_LIST = [s for s in EVAL_STATS if s in RATE_STATS]   # AVG OBP SLG BABIP


def _add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_group"] = pd.cut(
        df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False
    )
    return df


def mae_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Compute per-stat MAE for every level of group_col, plus a composite
    Norm.MAE score (average of each stat's MAE / mean-actual) that makes
    counting stats and rate stats comparable on a single scale.

    Returns a DataFrame indexed by group with columns:
      N, HR, RBI, BB, SB, R, AVG, OBP, SLG, BABIP, Norm.MAE%
    """
    rows = []
    for group_val, gdf in df.groupby(group_col, observed=True):
        row = {"Group": str(group_val), "N": len(gdf)}
        norm_maes = []

        for stat in EVAL_STATS:
            proj_col   = f"{stat}_proj"
            actual_col = f"{stat}_actual"
            if proj_col not in gdf.columns or actual_col not in gdf.columns:
                continue

            error      = gdf[actual_col] - gdf[proj_col]
            mae        = error.abs().mean()
            mean_actual = gdf[actual_col].mean()
            norm_mae   = mae / abs(mean_actual) if mean_actual else np.nan

            row[stat.upper()] = mae
            norm_maes.append(norm_mae)

        row["Norm.MAE%"] = np.nanmean(norm_maes) * 100
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("Group")


def _print_group_table(summary: pd.DataFrame, title: str) -> None:
    """Print a breakdown table with best/worst groups highlighted."""
    w = 79
    print()
    print(title)
    print("=" * w)
    print(
        f"  Norm.MAE% = average % error across all 9 stats (MAE / mean actual).\n"
        f"  Lower is more accurate."
    )
    print("-" * w)

    # Header
    count_hdrs = "  ".join(f"{s.upper():>5}" for s in COUNT_STATS)
    rate_hdrs  = "  ".join(f"{s.upper():>6}" for s in RATE_STATS_LIST)
    print(f"{'Group':<12} {'N':>3}  {count_hdrs}  {rate_hdrs}  {'Norm.MAE%':>9}")
    print("-" * w)

    for group, row in summary.iterrows():
        count_vals = "  ".join(
            f"{row[s.upper()]:>5.1f}" if s.upper() in row.index else f"{'n/a':>5}"
            for s in COUNT_STATS
        )
        rate_vals = "  ".join(
            f"{row[s.upper()]:>6.4f}" if s.upper() in row.index else f"{'n/a':>6}"
            for s in RATE_STATS_LIST
        )
        print(
            f"{str(group):<12} {int(row['N']):>3}  "
            f"{count_vals}  {rate_vals}  {row['Norm.MAE%']:>8.1f}%"
        )

    print("-" * w)

    best  = summary["Norm.MAE%"].idxmin()
    worst = summary["Norm.MAE%"].idxmax()
    print(f"  Most accurate : {best:<12} ({summary.loc[best,  'Norm.MAE%']:.1f}% avg error)")
    print(f"  Least accurate: {worst:<12} ({summary.loc[worst, 'Norm.MAE%']:.1f}% avg error)")
    print()


def print_position_breakdown(df: pd.DataFrame) -> None:
    summary = mae_by_group(df, "pos")
    _print_group_table(summary, "PECOTA 2025 Accuracy by Position")


def print_age_breakdown(df: pd.DataFrame) -> None:
    df = _add_age_group(df)
    summary = mae_by_group(df, "age_group")
    _print_group_table(summary, "PECOTA 2025 Accuracy by Age Group")


# ── System comparison ────────────────────────────────────────────────────── #

def system_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare MAE across all projection systems for every stat in EVAL_STATS,
    then produce an overall accuracy ranking using normalised MAE.

    Parameters
    ----------
    df : long-form merged DataFrame from load_and_merge() containing a
         `source` column and {stat}_proj / {stat}_actual columns.

    Returns
    -------
    stat_table : pd.DataFrame
        One row per stat. Columns: MAE for each source, Winner, Margin,
        and Norm.MAE for each source (used for ranking).

    ranking : pd.DataFrame
        One row per source, sorted best to worst by composite Norm.MAE%.
        Columns: Norm.MAE%, Stat_Wins, Avg_Margin.
    """
    sources = df["source"].unique().tolist()

    # ── Per-stat MAE ────────────────────────────────────────────────────── #
    stat_rows = []
    norm_mae_accum = {s: [] for s in sources}   # for overall ranking

    for stat in EVAL_STATS:
        proj_col   = f"{stat}_proj"
        actual_col = f"{stat}_actual"

        row   = {"Stat": stat.upper()}
        maes  = {}

        for source in sources:
            sub = df[df["source"] == source]
            if proj_col not in sub.columns or actual_col not in sub.columns:
                continue
            mae = (sub[actual_col] - sub[proj_col]).abs().mean()
            maes[source] = mae
            row[source]  = mae

            # Normalise for overall ranking (MAE / pop mean of actual)
            mean_actual = sub[actual_col].mean()
            if mean_actual:
                norm_mae_accum[source].append(mae / abs(mean_actual))

        if not maes:
            continue

        winner       = min(maes, key=maes.get)
        best_mae     = maes[winner]
        second_best  = sorted(maes.values())[1] if len(maes) > 1 else best_mae
        row["Winner"] = winner
        row["Margin"] = best_mae - second_best   # negative = winner beat 2nd by this much
        stat_rows.append(row)

    stat_table = pd.DataFrame(stat_rows).set_index("Stat")

    # ── Overall ranking ──────────────────────────────────────────────────── #
    ranking_rows = []
    win_counts   = stat_table["Winner"].value_counts().to_dict()

    for source in sources:
        norms = norm_mae_accum.get(source, [])
        composite = np.nanmean(norms) * 100 if norms else np.nan

        # Average margin when this source won
        won_stats  = stat_table[stat_table["Winner"] == source]
        avg_margin = won_stats["Margin"].mean() if not won_stats.empty else 0.0

        ranking_rows.append({
            "Source":     source,
            "Norm.MAE%":  composite,
            "Stat Wins":  win_counts.get(source, 0),
            "Avg Margin": avg_margin,
        })

    ranking = (
        pd.DataFrame(ranking_rows)
        .set_index("Source")
        .sort_values("Norm.MAE%")
    )
    ranking.index.name = "Source"

    return stat_table, ranking


def print_system_comparison(df: pd.DataFrame) -> None:
    """
    Print a side-by-side MAE comparison table for all projection systems
    and an overall accuracy ranking.
    """
    stat_table, ranking = system_comparison(df)
    sources = [s for s in df["source"].unique() if s in stat_table.columns]
    n = len(df[df["source"] == sources[0]])   # players per source

    w = 78
    print()
    print("2025 Projection System Comparison — MAE by Stat")
    print(f"n = {n} qualified hitters (>= 502 PA)")
    print("=" * w)

    # Header
    src_hdrs = "  ".join(f"{s:>10}" for s in sources)
    print(f"{'Stat':<8}  {src_hdrs}  {'Winner':<10}  {'Margin':>8}")
    print("-" * w)

    for stat, row in stat_table.iterrows():
        is_rate = stat.lower() in RATE_STATS
        fmt     = ".4f" if is_rate else ".1f"

        mae_cols = "  ".join(
            f"{row[s]:>10{fmt}}" if s in row.index and pd.notna(row[s])
            else f"{'n/a':>10}"
            for s in sources
        )
        winner   = row["Winner"]
        margin   = row["Margin"]
        margin_s = format(margin, fmt)

        # Bold the winning system with an asterisk
        winner_s = f"{winner}*"
        print(f"{stat:<8}  {mae_cols}  {winner_s:<10}  {margin_s:>8}")

    print("-" * w)
    print(f"  * = most accurate system for this stat.  "
          f"Margin = winner MAE minus second-best MAE.")
    print()

    # ── Overall ranking ────────────────────────────────────────────────── #
    print("Overall Accuracy Ranking  (Norm.MAE% = avg % error across all stats)")
    print("=" * w)
    print(f"  {'Rank':<6} {'System':<12} {'Norm.MAE%':>10}  "
          f"{'Stat Wins':>10}  {'Avg Win Margin':>14}")
    print("-" * w)

    for rank, (source, row) in enumerate(ranking.iterrows(), 1):
        is_rate_fmt  = ".2f"
        medal        = ["1st", "2nd", "3rd"][rank - 1] if rank <= 3 else f"{rank}th"
        norm_s       = f"{row['Norm.MAE%']:.2f}%"
        wins_s       = str(int(row["Stat Wins"]))
        margin_s     = format(row["Avg Margin"], ".4f") if abs(row["Avg Margin"]) < 0.1 \
                       else format(row["Avg Margin"], ".2f")
        print(f"  {medal:<6} {source:<12} {norm_s:>10}  {wins_s:>10}  {margin_s:>14}")

    print("-" * w)

    best   = ranking.index[0]
    second = ranking.index[1]
    gap    = ranking.loc[second, "Norm.MAE%"] - ranking.loc[best, "Norm.MAE%"]
    print(f"  {best} leads {second} by {gap:.2f} percentage points overall.")
    print()


# ── System disagreements ─────────────────────────────────────────────────── #

def find_disagreements(
    df: pd.DataFrame,
    stat: str,
    n: int = 10,
) -> pd.DataFrame:
    """
    Find the n players where projection systems disagreed most for a stat.

    Spread = max projection - min projection across all sources.
    Closest = whichever system's projection was nearest to the actual result.

    Parameters
    ----------
    df   : long-form merged DataFrame from load_and_merge().
    stat : lowercase stat name, e.g. 'hr'.
    n    : number of top disagreements to return.

    Returns
    -------
    pd.DataFrame with columns:
        name, <source>... (one per system), spread, actual, closest,
        closest_error, consensus (mean projection across systems)
    """
    sources    = df["source"].unique().tolist()
    proj_col   = f"{stat}_proj"
    actual_col = f"{stat}_actual"

    # Pivot projections wide: one row per player, one col per source
    wide = df.pivot_table(
        index="name", columns="source", values=proj_col, aggfunc="first"
    )
    wide.columns.name = None

    # Pull actuals from any single source (they're the same across all rows)
    act = (
        df[df["source"] == sources[0]][["name", actual_col, "pos", "team_actual"]]
        .set_index("name")
    )
    wide = wide.join(act, how="inner")

    # Drop players missing a projection from any source (can't fairly compare)
    wide = wide.dropna(subset=sources)

    if wide.empty:
        return pd.DataFrame()

    # Spread and consensus
    wide["spread"]    = wide[sources].max(axis=1) - wide[sources].min(axis=1)
    wide["consensus"] = wide[sources].mean(axis=1)

    # Which system was closest to actual?
    def _closest(row):
        errors = {s: abs(row[s] - row[actual_col]) for s in sources if pd.notna(row[s])}
        return min(errors, key=errors.get) if errors else None

    def _closest_error(row):
        errors = {s: row[s] - row[actual_col] for s in sources if pd.notna(row[s])}
        winner = min(errors, key=lambda s: abs(errors[s])) if errors else None
        return errors[winner] if winner else np.nan

    wide["closest"]       = wide.apply(_closest, axis=1)
    wide["closest_error"] = wide.apply(_closest_error, axis=1)
    wide[actual_col]      = wide[actual_col]

    result = (
        wide.nlargest(n, "spread")
        .reset_index()
        .rename(columns={actual_col: "actual", "team_actual": "team"})
    )

    col_order = ["name", "pos", "team"] + sources + ["consensus", "spread", "actual",
                                                       "closest", "closest_error"]
    return result[[c for c in col_order if c in result.columns]]


def print_disagreements(
    df: pd.DataFrame,
    stats: list = None,
    n: int = 10,
) -> None:
    """
    Print the most contested projections for each stat, then a summary
    showing which system was most accurate on disagreement cases.

    Parameters
    ----------
    df    : long-form merged DataFrame from load_and_merge().
    stats : list of stat names; defaults to EVAL_STATS.
    n     : number of players to show per stat.
    """
    if stats is None:
        stats = EVAL_STATS

    sources     = df["source"].unique().tolist()
    win_totals  = {s: 0 for s in sources}
    all_results = []

    for stat in stats:
        result = find_disagreements(df, stat, n=n)
        if result.empty:
            continue

        is_rate  = stat in RATE_STATS
        fmt      = ".4f" if is_rate else ".1f"
        err_fmt  = "+.4f" if is_rate else "+.1f"
        label    = stat.upper()

        w = 82
        print()
        print(f"{'=' * w}")
        print(f"  Most Contested Projections : {label}  "
              f"(top {n} by spread across {len(sources)} systems)")
        print(f"  Spread = max projection minus min projection")
        print(f"{'=' * w}")

        src_hdrs = "  ".join(f"{s:>9}" for s in sources)
        print(f"  {'Player':<22} {'Pos':<4} {src_hdrs}  "
              f"{'Consens':>8}  {'Spread':>7}  {'Actual':>7}  {'Closest':<10}  {'Err':>7}")
        print(f"  {'-' * 78}")

        for _, row in result.iterrows():
            src_vals = "  ".join(
                f"{row[s]:>9{fmt}}" if pd.notna(row.get(s)) else f"{'n/a':>9}"
                for s in sources
            )
            pos      = str(row["pos"]) if pd.notna(row.get("pos")) else "-"
            closest  = row["closest"]
            err      = row["closest_error"]
            err_s    = format(err, err_fmt) if pd.notna(err) else "n/a"
            winner_s = f"{closest}*"

            print(f"  {row['name']:<22} {pos:<4} {src_vals}  "
                  f"{row['consensus']:>8{fmt}}  {row['spread']:>7{fmt}}  "
                  f"{row['actual']:>7{fmt}}  {winner_s:<10}  {err_s:>7}")

            if closest in win_totals:
                win_totals[closest] += 1

        # Per-stat winner tally
        stat_wins = result["closest"].value_counts().to_dict()
        tally = "  |  ".join(f"{s}: {stat_wins.get(s, 0)}" for s in sources)
        print(f"  {'-' * 78}")
        print(f"  Wins on contested cases:  {tally}")

        all_results.append(result.assign(stat=label))

    # ── Cross-stat summary ───────────────────────────────────────────────── #
    w = 60
    print()
    print("=" * w)
    print("  Disagreement Case Summary — Wins Across All Stats")
    print("=" * w)
    print(f"  {'System':<12} {'Wins':>6}  {'Win %':>7}")
    print(f"  {'-' * 30}")

    total_cases = sum(win_totals.values())
    ranked = sorted(win_totals.items(), key=lambda x: x[1], reverse=True)
    for source, wins in ranked:
        pct = wins / total_cases * 100 if total_cases else 0
        print(f"  {source:<12} {wins:>6}  {pct:>6.1f}%")

    print(f"  {'-' * 30}")
    print(f"  Total contested cases: {total_cases}  "
          f"({n} players x {len(stats)} stats)")
    print()


# ── Entry point ──────────────────────────────────────────────────────────── #

def main():
    all_df = load_and_merge()
    print_system_comparison(all_df)

    for source in all_df["source"].unique():
        df = all_df[all_df["source"] == source].copy()
        print(f"\n{'#' * 60}")
        print(f"  {source}")
        print(f"{'#' * 60}")
        print_mae_summary(df)
        print_position_breakdown(df)
        print_age_breakdown(df)
        print_top_misses(df)


if __name__ == "__main__":
    main()
