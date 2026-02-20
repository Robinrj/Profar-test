"""
fetch_actuals.py
Pulls 2025 final batting stats for all qualified hitters from Fangraphs
via pybaseball, then renames columns to match the PECOTA projections file.

Output columns mirror projections.csv:
  name, team, season, pos, g, pa, ab, r, h, b1, b2, b3, hr, tb,
  rbi, bb, hbp, so, sb, cs, avg, obp, slg, babip, fg_id, mlbid
"""

import pandas as pd
from pybaseball import batting_stats, playerid_reverse_lookup
from pybaseball import cache

cache.enable()

SEASON = 2025
MIN_PA = 502          # standard qualifier: 3.1 PA × 162 games
OUTPUT = "data/actuals_2025.csv"

# Fangraphs column → PECOTA column name
RENAME_MAP = {
    "Name":   "name",
    "Team":   "team",
    "G":      "g",
    "PA":     "pa",
    "AB":     "ab",
    "R":      "r",
    "H":      "h",
    "1B":     "b1",
    "2B":     "b2",
    "3B":     "b3",
    "HR":     "hr",
    "RBI":    "rbi",
    "BB":     "bb",
    "HBP":    "hbp",
    "SO":     "so",
    "SB":     "sb",
    "CS":     "cs",
    "AVG":    "avg",
    "OBP":    "obp",
    "SLG":    "slg",
    "BABIP":  "babip",
    "IDfg":   "fg_id",
}

# Final column order to match projections.csv
FINAL_COLS = [
    "name", "team", "season", "pos",
    "g", "pa", "ab", "r", "h", "b1", "b2", "b3", "hr", "tb",
    "rbi", "bb", "hbp", "so", "sb", "cs",
    "avg", "obp", "slg", "babip",
    "fg_id", "mlbid",
]


def fetch_position(fg_id_series: pd.Series) -> pd.Series:
    """
    Fangraphs standard batting leaderboard doesn't include position.
    Pull the splits leaderboard which has Pos, or fall back to None.
    """
    try:
        from pybaseball import batting_stats_bref
        # bref has positions but different IDs — skip for now, return empty
        return pd.Series(dtype=str)
    except Exception:
        return pd.Series(dtype=str)


def map_mlbam_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add mlbid (MLBAM) by reverse-looking up Fangraphs IDs."""
    try:
        fg_ids = df["fg_id"].dropna().astype(int).tolist()
        lookup = playerid_reverse_lookup(fg_ids, key_type="fangraphs")
        lookup = lookup[["key_fangraphs", "key_mlbam"]].rename(
            columns={"key_fangraphs": "fg_id", "key_mlbam": "mlbid"}
        )
        lookup["fg_id"] = lookup["fg_id"].astype(int)
        df["fg_id"] = df["fg_id"].astype(int)
        df = df.merge(lookup, on="fg_id", how="left")
        print(f"  MLBAM IDs matched: {df['mlbid'].notna().sum()} / {len(df)}")
    except Exception as e:
        print(f"  Warning: MLBAM ID lookup failed ({e}). Setting mlbid to NaN.")
        df["mlbid"] = pd.NA
    return df


def main():
    print(f"Fetching {SEASON} Fangraphs batting stats (min PA={MIN_PA}) ...")
    raw = batting_stats(SEASON, qual=MIN_PA)
    print(f"  Rows returned: {len(raw)}")
    print(f"  Raw columns: {raw.columns.tolist()}")

    # Keep only columns we care about (skip missing ones gracefully)
    keep = {k: v for k, v in RENAME_MAP.items() if k in raw.columns}
    df = raw[list(keep.keys())].rename(columns=keep)

    # Derive total bases (Fangraphs doesn't expose TB directly)
    df["tb"] = df["b1"] + 2 * df["b2"] + 3 * df["b3"] + 4 * df["hr"]

    # Add season constant
    df["season"] = SEASON

    # Add position (Fangraphs standard board omits it; fill with NaN)
    df["pos"] = pd.NA

    # Map to MLBAM IDs
    df = map_mlbam_ids(df)

    # Reorder columns, include only those that exist
    final = [c for c in FINAL_COLS if c in df.columns]
    df = df[final]

    df.to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(df)} qualified hitters: {OUTPUT}")
    print(df.head(5).to_string())


if __name__ == "__main__":
    main()
