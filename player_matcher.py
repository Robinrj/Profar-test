"""
player_matcher.py
Matches players across projection systems and actuals using a three-pass
strategy, falling back to fuzzy string matching for near-duplicates.

Pass 1 — MLBAM ID      : exact numeric join; fastest and most reliable.
Pass 2 — Exact name    : normalized (ASCII, lowercase, stripped) equality.
Pass 3 — Fuzzy name    : rapidfuzz token_sort_ratio on normalized names;
                          handles punctuation, suffix, and word-order diffs.

Confidence thresholds (configurable):
  AUTO_THRESHOLD   (default 90) : auto-accept the fuzzy match.
  REVIEW_THRESHOLD (default 75) : accept but flag for manual review.
  < REVIEW_THRESHOLD             : do not match; always flag for review.

Returns
-------
matched : pd.DataFrame
    One row per matched player with extra columns:
      match_method  — "mlbid" | "exact_name" | "fuzzy"
      match_score   — 100 for ID/exact matches, fuzzy score (0-100) otherwise
      needs_review  — True for fuzzy matches below AUTO_THRESHOLD

flagged : pd.DataFrame
    Players that need a human eye:
      - Low-confidence fuzzy matches (REVIEW_THRESHOLD <= score < AUTO_THRESHOLD)
      - Unmatched actuals players (score < REVIEW_THRESHOLD or no candidate found)
"""

import unicodedata
import warnings
from typing import Optional

import pandas as pd
from rapidfuzz import fuzz, process

AUTO_THRESHOLD   = 90   # fuzzy score: auto-accept
REVIEW_THRESHOLD = 75   # fuzzy score: accept but flag; below = unmatched


# ── Name normalisation ────────────────────────────────────────────────────── #

_STRIP_TOKENS = {"jr", "sr", "ii", "iii", "iv"}   # suffixes kept but normalised

def normalize(s: str) -> str:
    """
    Canonical form used for all name comparisons:
      - replace Unicode replacement chars (xlsx encoding artefact)
      - decompose accents -> ASCII
      - remove punctuation (apostrophes, periods, hyphens)
      - collapse whitespace
      - lowercase
    Keeps suffixes (Jr., Sr., II) so they participate in token_sort_ratio.
    """
    s = str(s).replace("\ufffd", "")
    s = unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode("ascii")
    # Remove punctuation that commonly differs across sources
    for ch in (".", "'", "-", ","):
        s = s.replace(ch, "")
    return " ".join(s.lower().split())   # collapse whitespace


# ── Core matching logic ───────────────────────────────────────────────────── #

def _build_name_index(df: pd.DataFrame, name_col: str) -> dict[str, int]:
    """Return {normalised_name: original_row_index}."""
    return {normalize(n): i for i, n in df[name_col].items()}


def match_players(
    proj: pd.DataFrame,
    act: pd.DataFrame,
    proj_name_col:  str = "name",
    act_name_col:   str = "name",
    proj_id_col:    str = "mlbid",
    act_id_col:     str = "mlbid",
    auto_threshold:   int = AUTO_THRESHOLD,
    review_threshold: int = REVIEW_THRESHOLD,
    source_label: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match every row in `act` to the best row in `proj`.

    Parameters
    ----------
    proj, act          : DataFrames to match.
    proj_name_col      : name column in proj.
    act_name_col       : name column in act.
    proj_id_col        : MLBAM ID column in proj (may be all-NaN for some sources).
    act_id_col         : MLBAM ID column in act.
    auto_threshold     : fuzzy score >= this -> auto-accept.
    review_threshold   : fuzzy score >= this -> accept + flag; below -> unmatched.
    source_label       : shown in diagnostic output.

    Returns
    -------
    (matched, flagged)
    """
    prefix = f"[{source_label}] " if source_label else ""

    # Work on copies with normalised name keys
    proj = proj.copy()
    act  = act.copy()
    proj["_norm"] = proj[proj_name_col].apply(normalize)
    act["_norm"]  = act[act_name_col].apply(normalize)

    proj_id = pd.to_numeric(proj.get(proj_id_col, pd.Series(dtype=float)),
                            errors="coerce")
    act_id  = pd.to_numeric(act.get(act_id_col,  pd.Series(dtype=float)),
                            errors="coerce")
    proj["_id"] = proj_id.values
    act["_id"]  = act_id.values

    # Build lookup structures
    id_to_proj_idx   = {v: i for i, v in proj["_id"].items() if pd.notna(v)}
    norm_to_proj_idx = _build_name_index(proj, proj_name_col)
    proj_norms       = proj["_norm"].tolist()

    matched_rows: list[dict] = []
    flagged_rows: list[dict] = []

    for act_idx, act_row in act.iterrows():
        result = _match_one(
            act_row, proj,
            id_to_proj_idx, norm_to_proj_idx, proj_norms,
            auto_threshold, review_threshold,
        )
        if result["match_method"] == "unmatched":
            flagged_rows.append({
                "act_name":   act_row[act_name_col],
                "best_guess": result.get("best_guess", ""),
                "score":      result.get("score", 0),
                "status":     "unmatched",
                "source":     source_label,
            })
        else:
            proj_row = proj.loc[result["proj_idx"]].to_dict()
            merged   = {**act_row.to_dict(), **proj_row}
            merged["match_method"] = result["match_method"]
            merged["match_score"]  = result["score"]
            merged["needs_review"] = result["needs_review"]
            matched_rows.append(merged)

            if result["needs_review"]:
                flagged_rows.append({
                    "act_name":   act_row[act_name_col],
                    "best_guess": proj.loc[result["proj_idx"], proj_name_col],
                    "score":      result["score"],
                    "status":     "low_confidence",
                    "source":     source_label,
                })

    matched = pd.DataFrame(matched_rows)
    flagged = pd.DataFrame(flagged_rows) if flagged_rows else pd.DataFrame(
        columns=["act_name", "best_guess", "score", "status", "source"]
    )

    # Drop internal keys
    for df in (matched, flagged):
        df.drop(columns=["_norm", "_id"], errors="ignore", inplace=True)

    _report(prefix, act, matched, flagged, auto_threshold, review_threshold)
    return matched, flagged


def _match_one(
    act_row: pd.Series,
    proj: pd.DataFrame,
    id_to_proj_idx: dict,
    norm_to_proj_idx: dict,
    proj_norms: list[str],
    auto_threshold: int,
    review_threshold: int,
) -> dict:
    """Try all three passes for a single actuals player."""

    # Pass 1: MLBAM ID
    act_id = act_row["_id"]
    if pd.notna(act_id) and act_id in id_to_proj_idx:
        return {
            "proj_idx":    id_to_proj_idx[act_id],
            "match_method": "mlbid",
            "score":        100,
            "needs_review": False,
        }

    # Pass 2: exact normalised name
    act_norm = act_row["_norm"]
    if act_norm in norm_to_proj_idx:
        return {
            "proj_idx":     norm_to_proj_idx[act_norm],
            "match_method": "exact_name",
            "score":        100,
            "needs_review": False,
        }

    # Pass 3: fuzzy matching
    result = process.extractOne(
        act_norm,
        proj_norms,
        scorer=fuzz.token_sort_ratio,
        score_cutoff=review_threshold - 1,   # returns None if below
    )

    if result is None:
        return {
            "match_method": "unmatched",
            "best_guess":   "",
            "score":        0,
        }

    best_norm, score, proj_list_idx = result
    proj_idx = proj.index[proj_list_idx]

    return {
        "proj_idx":     proj_idx,
        "match_method": "fuzzy",
        "score":        score,
        "needs_review": score < auto_threshold,
        "best_guess":   proj.loc[proj_idx, proj.columns[0]],
    }


def _report(prefix, act, matched, flagged, auto_thr, review_thr):
    total      = len(act)
    n_matched  = len(matched)
    n_mlbid    = (matched["match_method"] == "mlbid").sum()       if not matched.empty else 0
    n_exact    = (matched["match_method"] == "exact_name").sum()  if not matched.empty else 0
    n_fuzzy    = (matched["match_method"] == "fuzzy").sum()       if not matched.empty else 0
    n_review   = matched["needs_review"].sum()                    if not matched.empty else 0
    n_unmatched = (flagged["status"] == "unmatched").sum()        if not flagged.empty else 0

    print(f"{prefix}Match results  ({total} actuals players)")
    print(f"  Matched      : {n_matched:>3}  "
          f"(mlbid={n_mlbid}, exact_name={n_exact}, fuzzy={n_fuzzy})")
    if n_review:
        print(f"  Needs review : {n_review:>3}  (fuzzy score {review_thr}-{auto_thr-1})")
    if n_unmatched:
        print(f"  Unmatched    : {n_unmatched:>3}  (score < {review_thr})")


# ── Review report ─────────────────────────────────────────────────────────── #

def print_review_report(flagged: pd.DataFrame) -> None:
    """Print a readable summary of all flagged / unmatched players."""
    if flagged.empty:
        print("No players flagged — all matches are high confidence.")
        return

    w = 72
    print()
    print("Player Match Review Report")
    print("=" * w)

    low_conf = flagged[flagged["status"] == "low_confidence"]
    unmatched = flagged[flagged["status"] == "unmatched"]

    if not low_conf.empty:
        print(f"\n  LOW CONFIDENCE FUZZY MATCHES  "
              f"(score {REVIEW_THRESHOLD}-{AUTO_THRESHOLD - 1} — verify these)")
        print(f"  {'Source':<10} {'Actuals Name':<28} {'Matched To':<28} {'Score':>5}")
        print(f"  {'-' * 68}")
        for _, row in low_conf.sort_values("score").iterrows():
            print(f"  {str(row['source']):<10} {str(row['act_name']):<28} "
                  f"{str(row['best_guess']):<28} {row['score']:>5.0f}")

    if not unmatched.empty:
        print(f"\n  UNMATCHED PLAYERS  (score < {REVIEW_THRESHOLD} — manual lookup needed)")
        print(f"  {'Source':<10} {'Actuals Name':<28} {'Best Guess':<28} {'Score':>5}")
        print(f"  {'-' * 68}")
        for _, row in unmatched.sort_values("score", ascending=False).iterrows():
            print(f"  {str(row['source']):<10} {str(row['act_name']):<28} "
                  f"{str(row['best_guess']):<28} {row['score']:>5.0f}")

    print()


def save_review_report(flagged: pd.DataFrame, path: str = "data/match_review.csv") -> None:
    """Save the flagged players to a CSV for manual inspection."""
    flagged.to_csv(path, index=False)
    print(f"Review report saved: {path}  ({len(flagged)} players flagged)")


# ── Demo ──────────────────────────────────────────────────────────────────── #

def _demo_fuzzy_edge_cases():
    """
    Show how the matcher handles common cross-system name variations.
    Useful for verifying the fuzzy logic without loading real data.
    """
    candidates = [
        "fernando tatis jr",
        "cj abrams",
        "kebryan hayes",
        "michael harris ii",
        "bobby witt jr",
        "ha seong kim",
    ]
    queries = [
        "fernando tatis jr.",        # trailing period
        "c.j. abrams",               # initials with dots
        "ke'bryan hayes",            # apostrophe
        "michael harris",            # missing suffix
        "bob witt jr",               # nickname
        "ha-seong kim",              # hyphen
    ]
    print("\nFuzzy edge-case demo (token_sort_ratio):")
    print(f"  {'Query':<28} {'Best match':<28} {'Score':>5}")
    print(f"  {'-' * 65}")
    for q in queries:
        qn = normalize(q)
        cn = [normalize(c) for c in candidates]
        res = process.extractOne(qn, cn, scorer=fuzz.token_sort_ratio)
        if res:
            _, score, idx = res
            print(f"  {q:<28} {candidates[idx]:<28} {score:>5}")


if __name__ == "__main__":
    _demo_fuzzy_edge_cases()

    from data_loader import PROJECTION_SOURCES, ACTUALS_PATH, _normalize_columns, PROJ_META, STAT_COLS, ACTUALS_META

    print("\n\nRunning full match across all projection sources...\n")
    act_raw = pd.read_csv(ACTUALS_PATH)
    act_keep = [c for c in ACTUALS_META + STAT_COLS if c in act_raw.columns]
    act = act_raw[act_keep].copy()
    act["mlbid"] = pd.to_numeric(act["mlbid"], errors="coerce")

    all_flagged = []
    import os
    for label, path in PROJECTION_SOURCES.items():
        if not os.path.exists(path):
            print(f"Skipping {label} ({path} not found)")
            continue
        proj_raw = _normalize_columns(pd.read_csv(path))
        proj_keep = [c for c in PROJ_META + STAT_COLS if c in proj_raw.columns]
        proj = proj_raw[proj_keep].copy()
        if "mlbid" in proj.columns:
            proj["mlbid"] = pd.to_numeric(proj["mlbid"], errors="coerce")
        else:
            proj["mlbid"] = pd.NA

        _, flagged = match_players(proj, act, source_label=label)
        all_flagged.append(flagged)

    combined_flagged = pd.concat(all_flagged, ignore_index=True)
    print_review_report(combined_flagged)
    if not combined_flagged.empty:
        save_review_report(combined_flagged)
