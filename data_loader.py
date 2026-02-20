"""
data_loader.py
Loads one or more projection sources and merges each against the actuals CSV,
returning a single long-form DataFrame with one row per (player, source).

Projection sources are declared in PROJECTION_SOURCES. Add or remove entries
there to control which files are loaded — no other changes needed.

Merge strategy (per source, in priority order):
  1. mlbid  — numeric MLBAM ID; most reliable.
  2. name   — normalized (ascii, lowercase, stripped) fallback for rows
              where the mlbid lookup failed during fetch_actuals.py.

Note: accented characters in projections.csv are stored as Unicode replacement
characters (U+FFFD) due to an upstream encoding issue in the source xlsx.
The mlbid-first strategy avoids silent drops for players like José Ramírez.
"""

import os
import unicodedata
import pandas as pd
from player_matcher import match_players, print_review_report, save_review_report

# ── Source registry ───────────────────────────────────────────────────────── #
# Keys become the value of the `source` column in the merged DataFrame.
# Add or remove entries here to change which files are loaded.

PROJECTION_SOURCES = {
    "PECOTA":  "data/projections.csv",
    "ZiPS":    "data/zproject.csv",
    "Steamer": "data/sproject.csv",
}

ACTUALS_PATH = "data/actuals_2025.csv"

# ── Column definitions ────────────────────────────────────────────────────── #

# Stats present in all sources and in actuals; get _proj / _actual suffixes
STAT_COLS = [
    "g", "pa", "ab", "r", "h",
    "b1", "b2", "b3", "hr", "tb",
    "rbi", "bb", "hbp", "so", "sb", "cs",
    "avg", "obp", "slg", "babip",
]

# Metadata carried from projections (source-specific columns missing from
# ZiPS/Steamer are silently skipped via the `if c in proj.columns` guard)
PROJ_META = [
    "mlbid", "bpid", "name", "pos", "team",
    "age", "bats", "throws", "season",
    "drc_plus", "brr", "drp", "vorp", "warp",   # PECOTA-only; NaN elsewhere
]

# Metadata carried from actuals
ACTUALS_META = [
    "mlbid", "fg_id", "name", "team", "season", "pos",
]

# Canonical final column order
_ID_COLS      = ["source", "name", "mlbid", "fg_id", "bpid"]
_META_COLS    = ["pos", "bats", "throws", "age", "season",
                 "team_proj", "team_actual"]
_PECOTA_ONLY  = ["drc_plus", "brr", "drp", "vorp", "warp"]


# ── Helpers ───────────────────────────────────────────────────────────────── #

# Column rename map applied after lowercasing all headers.
# Handles ZiPS / Steamer naming conventions (MLBAMID, 1B/2B/3B, PlayerId).
_COL_RENAMES = {
    "mlbamid":  "mlbid",
    "playerid": "fg_id",
    "1b":       "b1",
    "2b":       "b2",
    "3b":       "b3",
}


def _normalize_name(s: str) -> str:
    """Lowercase, strip whitespace, remove accents and replacement chars."""
    s = s.replace("\ufffd", "")
    s = unicodedata.normalize("NFD", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase all column headers then apply source-specific renames."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns=_COL_RENAMES)
    # Derive tb if missing (ZiPS/Steamer don't include it)
    if "tb" not in df.columns and all(c in df.columns for c in ("b1", "b2", "b3", "hr")):
        df["tb"] = df["b1"] + 2 * df["b2"] + 3 * df["b3"] + 4 * df["hr"]
    return df


def _prepare_actuals(path: str) -> pd.DataFrame:
    act = pd.read_csv(path)
    act_keep = [c for c in ACTUALS_META + STAT_COLS if c in act.columns]
    act = act[act_keep].copy()
    act["mlbid"]     = pd.to_numeric(act["mlbid"], errors="coerce")
    act["_name_key"] = act["name"].astype(str).apply(_normalize_name)
    return act


def _prepare_proj(proj_raw: pd.DataFrame) -> pd.DataFrame:
    proj_raw = _normalize_columns(proj_raw)
    proj_keep = [c for c in PROJ_META + STAT_COLS if c in proj_raw.columns]
    proj = proj_raw[proj_keep].copy()
    if "mlbid" in proj.columns:
        proj["mlbid"] = pd.to_numeric(proj["mlbid"], errors="coerce")
    else:
        proj["mlbid"] = pd.NA   # fall back to name matching entirely
    proj["_name_key"] = proj["name"].astype(str).apply(_normalize_name)
    return proj


def _merge_single_source(
    proj: pd.DataFrame,
    act: pd.DataFrame,
    source_label: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match one source's projections against actuals via player_matcher,
    then tidy column names for the rest of the pipeline.

    Stat columns in STAT_COLS are renamed with _proj / _actual suffixes
    before matching so they survive the dict-union inside match_players.

    Returns (merged, flagged).
    """
    # Apply suffixes to stat cols only — leave join keys (name, mlbid) bare
    proj_m = proj.rename(columns={c: f"{c}_proj"   for c in STAT_COLS if c in proj.columns})
    act_m  = act.rename( columns={c: f"{c}_actual" for c in STAT_COLS if c in act.columns})

    # Suffix team so we can distinguish projected vs actual team
    if "team" in proj_m.columns:
        proj_m = proj_m.rename(columns={"team": "team_proj"})
    if "team" in act_m.columns:
        act_m  = act_m.rename(columns={"team": "team_actual"})

    matched, flagged = match_players(
        proj_m, act_m,
        proj_name_col="name", act_name_col="name",
        proj_id_col="mlbid",  act_id_col="mlbid",
        source_label=source_label,
    )

    if matched.empty:
        return matched, flagged

    # Resolve any remaining duplicate plain columns (name, season, mlbid)
    for col in ("name", "season", "mlbid"):
        for suf in ("_x", "_y"):
            twin = f"{col}{suf}"
            if twin in matched.columns and col not in matched.columns:
                matched.rename(columns={twin: col}, inplace=True)
        for suf_a, suf_b in (("_x", "_y"),):
            ca, cb = f"{col}{suf_a}", f"{col}{suf_b}"
            if ca in matched.columns and cb in matched.columns:
                matched[col] = matched[ca].combine_first(matched[cb])
                matched.drop(columns=[ca, cb], inplace=True)

    matched.drop(
        columns=["_norm", "_id", "_norm_x", "_norm_y", "_id_x", "_id_y"],
        errors="ignore", inplace=True,
    )
    return matched, flagged


def _order_columns(df: pd.DataFrame) -> pd.DataFrame:
    stat_proj   = [f"{s}_proj"   for s in STAT_COLS if f"{s}_proj"   in df.columns]
    stat_actual = [f"{s}_actual" for s in STAT_COLS if f"{s}_actual" in df.columns]
    ordered = (
        [c for c in _ID_COLS     if c in df.columns]
        + [c for c in _META_COLS   if c in df.columns]
        + stat_proj
        + stat_actual
        + [c for c in _PECOTA_ONLY if c in df.columns]
    )
    return df[ordered]


# ── Public API ────────────────────────────────────────────────────────────── #

def load_projections(
    sources: dict = PROJECTION_SOURCES,
) -> pd.DataFrame:
    """
    Load every projection source listed in `sources`, attach a `source`
    column to each, and return a single combined long-form DataFrame.

    Parameters
    ----------
    sources : dict
        Mapping of {label: file_path}. Defaults to PROJECTION_SOURCES.

    Returns
    -------
    pd.DataFrame
        All projection rows stacked vertically with a `source` column.
        Columns vary by source; missing columns will be NaN.
    """
    frames = []
    for label, path in sources.items():
        if not os.path.exists(path):
            print(f"  Warning: {path} not found — skipping {label}")
            continue
        df = pd.read_csv(path)
        df["source"] = label
        frames.append(df)
        print(f"  {label:<8}: {len(df):>5} players  ({path})")

    if not frames:
        raise FileNotFoundError("No projection files found. Check PROJECTION_SOURCES paths.")

    return pd.concat(frames, ignore_index=True)


def load_and_merge(
    sources: dict       = PROJECTION_SOURCES,
    actuals_path: str   = ACTUALS_PATH,
) -> pd.DataFrame:
    """
    Load all projection sources, merge each against actuals, and return a
    long-form DataFrame with one row per (player, source).

    Parameters
    ----------
    sources : dict
        Mapping of {label: file_path}. Defaults to PROJECTION_SOURCES.
    actuals_path : str
        Path to the Fangraphs actuals CSV.

    Returns
    -------
    pd.DataFrame
        Columns:
          source, name, mlbid, fg_id, bpid
          pos, bats, throws, age, season, team_proj, team_actual
          {stat}_proj, {stat}_actual   for each stat in STAT_COLS
          drc_plus, brr, drp, vorp, warp   (PECOTA rows only; NaN elsewhere)
    """
    print("Loading actuals...")
    act = _prepare_actuals(actuals_path)
    print(f"  Actuals : {len(act):>5} qualified hitters (>= 502 PA)")

    print("Loading projections...")
    all_sources  = []
    all_flagged  = []

    for label, path in sources.items():
        if not os.path.exists(path):
            print(f"  Warning: {path} not found — skipping {label}")
            continue

        proj_raw          = pd.read_csv(path)
        proj              = _prepare_proj(proj_raw)
        merged, flagged   = _merge_single_source(proj, act, source_label=label)
        merged["source"]  = label

        all_sources.append(merged)
        all_flagged.append(flagged)

    if not all_sources:
        raise FileNotFoundError("No projection files found. Check PROJECTION_SOURCES paths.")

    combined = pd.concat(all_sources, ignore_index=True)

    # Backfill pos and age for sources that don't carry those columns
    # (ZiPS / Steamer projections don't include pos or age).
    # Build an mlbid → value map from whichever rows already have the data,
    # then fill the gaps across all sources.
    for _col in ("pos", "age"):
        if _col not in combined.columns:
            continue
        _ref = (
            combined[combined[_col].notna()][["mlbid", _col]]
            .dropna(subset=["mlbid"])
            .drop_duplicates("mlbid")
            .set_index("mlbid")[_col]
            .to_dict()
        )
        _missing = combined[_col].isna()
        combined.loc[_missing, _col] = combined.loc[_missing, "mlbid"].map(_ref)

    combined        = _order_columns(combined)
    all_flags_df    = pd.concat(all_flagged, ignore_index=True)

    total_rows = len(combined)
    n_sources  = combined["source"].nunique()
    print(f"\n  Combined: {total_rows} rows ({n_sources} sources x ~{total_rows // n_sources} players)")

    if not all_flags_df.empty:
        print()
        print_review_report(all_flags_df)
        save_review_report(all_flags_df)

    return combined


if __name__ == "__main__":
    df = load_and_merge()
    print(f"\nShape  : {df.shape}")
    print(f"Sources: {df['source'].value_counts().to_dict()}")
    print()
    print(df[["source", "name", "hr_proj", "hr_actual",
              "avg_proj", "avg_actual"]].head(12).to_string(index=False))
