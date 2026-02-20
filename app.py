"""
app.py
PROFAR — PRojection Optimizer For Actual Results
Streamlit UI for the PECOTA accuracy tracker project.

Launch:
    streamlit run app.py
"""

import os
import datetime
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_and_merge
from main import (
    system_comparison,
    find_disagreements,
    mae_by_group,
    top_misses,
    EVAL_STATS,
    RATE_STATS,
    AGE_LABELS,
    _add_age_group,
)

warnings.filterwarnings("ignore")

# ── Page config (must be first Streamlit call) ────────────────────────────── #

st.set_page_config(
    page_title="PROFAR",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Light retro CSS (robinjenkins.net palette + early-2000s structure) ──────── #

st.markdown("""
<style>
/* ── Background ── */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMainBlockContainer"],
.main .block-container {
    background-color: #f6f8fa !important;
    color: #24292e !important;
}

/* ── Body font ── */
body, p, div, td, th, li, label,
.stMarkdown, .stText, .stCaption,
[data-testid="stMarkdownContainer"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif !important;
    color: #24292e !important;
}

/* ── Preserve icon fonts — must come after the broad rule above ── */
/* Streamlit uses Material Symbols Rounded for expander arrows, tab icons, etc.
   Overriding span font-family globally breaks these, causing icon names like
   "arrow_right" to render as plain text instead of icon glyphs. */
span.material-symbols-rounded,
span.material-symbols-outlined,
span[class*="material-symbols"] {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
    color: inherit !important;
}

/* ── Headings ── */
h1 {
    font-family: 'Comic Sans MS', 'Comic Sans', cursive !important;
    color: #003366 !important;
    text-shadow: 2px 2px #c8d1da !important;
    text-transform: uppercase !important;
    letter-spacing: 3px !important;
    margin-bottom: 4px !important;
}
h2 {
    font-family: 'Comic Sans MS', 'Comic Sans', cursive !important;
    color: #0366d6 !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    border-left: 6px solid #0366d6 !important;
    padding-left: 10px !important;
}
h3 {
    font-family: 'Comic Sans MS', 'Comic Sans', cursive !important;
    color: #003366 !important;
    letter-spacing: 1px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background-color: #ffffff !important;
    border-right: 4px ridge #0366d6 !important;
}
[data-testid="stSidebar"] * {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif !important;
    color: #24292e !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #003366 !important;
    font-family: 'Comic Sans MS', cursive !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #e1e4e8 !important;
    border: 3px outset #c8d1da !important;
    gap: 3px !important;
    padding: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    background-color: #d1d5da !important;
    border: 2px outset #c8d1da !important;
    color: #24292e !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif !important;
    font-weight: bold !important;
    text-transform: uppercase !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
}
.stTabs [aria-selected="true"] {
    background-color: #0366d6 !important;
    color: #ffffff !important;
    border: 2px inset #024ea7 !important;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: #b3c4e0 !important;
    color: #003366 !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 3px ridge #0366d6 !important;
    padding: 8px !important;
    border-radius: 0px !important;
}
[data-testid="stMetricValue"] {
    color: #003366 !important;
    font-size: 1.5em !important;
}
[data-testid="stMetricLabel"] {
    color: #586069 !important;
    text-transform: uppercase !important;
    font-size: 0.7em !important;
    letter-spacing: 1px !important;
}
[data-testid="stMetricDelta"] {
    color: #28a745 !important;
}

/* ── Dividers ── */
hr {
    border: none !important;
    border-top: 3px groove #0366d6 !important;
    background: transparent !important;
}

/* ── Info / Warning / Success boxes ── */
[data-testid="stAlertContainer"],
.stAlert {
    border-radius: 0px !important;
}
.stInfo > div {
    background-color: #f1f8ff !important;
    border: 2px solid #0366d6 !important;
    color: #24292e !important;
}
.stWarning > div {
    background-color: #fffbdd !important;
    border: 2px solid #ffd33d !important;
    color: #24292e !important;
}
.stSuccess > div {
    background-color: #dcffe4 !important;
    border: 2px solid #28a745 !important;
    color: #24292e !important;
}
.stError > div {
    background-color: #ffeef0 !important;
    border: 2px solid #d73a49 !important;
    color: #24292e !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"],
[data-testid="stDataFrameResizable"] {
    border: 3px ridge #0366d6 !important;
    border-radius: 0px !important;
}

/* ── Text input ── */
.stTextInput > div > div > input {
    background-color: #ffffff !important;
    color: #24292e !important;
    border: 2px inset #d1d5da !important;
    border-radius: 0px !important;
}
.stTextInput > div > div > input:focus {
    border-color: #0366d6 !important;
    box-shadow: 0 0 4px #0366d6 !important;
}

/* ── Selectbox / Multiselect ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background-color: #ffffff !important;
    border: 2px inset #d1d5da !important;
    border-radius: 0px !important;
    color: #24292e !important;
}

/* ── Radio buttons ── */
[data-testid="stRadio"] label {
    color: #24292e !important;
}

/* ── Caption / small text ── */
.stCaption, [data-testid="stCaptionContainer"],
small, .caption {
    color: #586069 !important;
    font-size: 0.80em !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    border: 2px ridge #0366d6 !important;
    border-radius: 0px !important;
    background-color: #ffffff !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 14px; background-color: #f6f8fa; }
::-webkit-scrollbar-track { background-color: #e1e4e8; border: 1px inset #c8d1da; }
::-webkit-scrollbar-thumb { background-color: #0366d6; border: 2px outset #024ea7; }

/* ── Baseball decoration strip ── */
.baseball-strip {
    background-color: #003366;
    border-top: 2px solid #0366d6;
    border-bottom: 2px solid #0366d6;
    padding: 5px 16px;
    margin-bottom: 12px;
    font-size: 16px;
    letter-spacing: 6px;
    color: #ffffff;
    text-align: center;
}

/* ── Page header block ── */
.profar-header {
    padding: 8px 0 4px 0;
    margin-bottom: 0;
}
.profar-subtitle {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    color: #586069;
    font-size: 13px;
    margin-top: 2px;
    margin-bottom: 6px;
}
.profar-filterline {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    color: #586069;
    font-size: 12px;
    padding: 4px 8px;
    background: #ffffff;
    border: 1px solid #e1e4e8;
    border-radius: 0;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# ── Data loading ─────────────────────────────────────────────────────────── #

@st.cache_data
def get_data() -> pd.DataFrame:
    """
    Load and merge all projection sources against 2025 actuals.
    Cached by st.cache_data so the CSVs are read from disk only once per
    session — subsequent interactions return the in-memory copy instantly.
    """
    return load_and_merge()


# ── Cached analysis wrappers ──────────────────────────────────────────────── #

@st.cache_data
def _cached_system_comparison(df: pd.DataFrame):
    return system_comparison(df)


@st.cache_data
def _cached_find_disagreements(df: pd.DataFrame, stat: str, n: int = 50):
    return find_disagreements(df, stat, n=n)


@st.cache_data
def _cached_mae_by_group(df: pd.DataFrame, group_col: str):
    return mae_by_group(df, group_col)


@st.cache_data
def _cached_top_misses(df: pd.DataFrame, stat: str, n: int = 15):
    return top_misses(df, stat, n=n)


df_all = get_data()

# ── Sidebar — filters only ────────────────────────────────────────────────── #

with st.sidebar:
    st.title("⚾ PROFAR")
    st.caption("PRojection Optimizer For Actual Results")
    st.divider()
    st.subheader("Filters")

    all_sources   = sorted(df_all["source"].unique().tolist())
    all_positions = sorted(df_all["pos"].dropna().unique().tolist())
    min_age = int(df_all["age"].dropna().min())
    max_age = int(df_all["age"].dropna().max())

    selected_sources = st.multiselect(
        "Projection Systems",
        options=all_sources,
        default=all_sources,
    )

    selected_positions = st.multiselect(
        "Position",
        options=all_positions,
        default=all_positions,
    )

    age_range = st.slider(
        "Age Range",
        min_value=min_age,
        max_value=max_age,
        value=(min_age, max_age),
    )

    stat_options = [s.upper() for s in EVAL_STATS]
    selected_stat_upper = st.selectbox("Stat to Analyze", stat_options)
    selected_stat = selected_stat_upper.lower()

    st.divider()
    act_path = "data/actuals_2025.csv"
    last_updated = (
        datetime.datetime.fromtimestamp(os.path.getmtime(act_path)).strftime("%b %d, %Y")
        if os.path.exists(act_path) else "Unknown"
    )
    st.caption("Data: PECOTA · ZiPS · Steamer")
    st.caption(f"Season: 2025  |  Updated: {last_updated}")


# ── Helper functions ──────────────────────────────────────────────────────── #

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Apply sidebar source / position / age filters.

    ZiPS and Steamer don't carry pos or age in their projection files, so
    those columns are NaN for non-PECOTA rows.  We preserve NaN rows so that
    filtering by position or age never silently drops whole projection systems.
    """
    if selected_sources:
        df = df[df["source"].isin(selected_sources)]
    if selected_positions:
        df = df[df["pos"].isin(selected_positions) | df["pos"].isna()]
    df = df[
        ((df["age"] >= age_range[0]) & (df["age"] <= age_range[1]))
        | df["age"].isna()
    ]
    return df.copy()


def _is_rate(stat_name: str) -> bool:
    return stat_name.lower() in RATE_STATS


def _auto_fmt(val) -> str:
    """Format for Styler.format() — detects rate vs. counting stat by magnitude."""
    if pd.isna(val):
        return "—"
    if abs(val) < 0.15:   # likely a rate stat (AVG ≈ 0.011 MAE, etc.)
        return f"{val:.4f}"
    return f"{val:.2f}"


def _fmt(val, stat_name: str = "") -> str:
    if pd.isna(val):
        return "—"
    if stat_name and _is_rate(stat_name):
        return f"{val:.4f}"
    if not stat_name and abs(val) < 0.15:
        return f"{val:.4f}"
    return f"{val:.2f}"


# ── Apply global filter ───────────────────────────────────────────────────── #

df = apply_filters(df_all)

# ── App header ────────────────────────────────────────────────────────────── #

# Static baseball decoration strip
st.markdown(
    '<div class="baseball-strip">⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾ &nbsp; ⚾</div>',
    unsafe_allow_html=True,
)

# Logo + title
logo_col, title_col = st.columns([1, 9])
with logo_col:
    if os.path.exists("profar.jpg"):
        st.image("profar.jpg", width=68)
with title_col:
    st.title("PROFAR")
    st.markdown(
        '<p class="profar-subtitle">'
        "PRojection Optimizer For Actual Results &nbsp;|&nbsp; 2025 MLB Projection Accuracy"
        "</p>",
        unsafe_allow_html=True,
    )

n_players = df["name"].nunique() if not df.empty else 0
pos_label  = (
    "All positions" if len(selected_positions) == len(all_positions)
    else ", ".join(selected_positions)
)
src_label = ", ".join(selected_sources) if selected_sources else "none selected"
st.markdown(
    f'<div class="profar-filterline">'
    f"<b style='color:#0366d6'>{src_label}</b>"
    f" &nbsp;|&nbsp; {pos_label}"
    f" &nbsp;|&nbsp; Age {age_range[0]}&ndash;{age_range[1]}"
    f" &nbsp;|&nbsp; {n_players} players"
    f"</div>",
    unsafe_allow_html=True,
)
st.divider()

# ── Top navigation ────────────────────────────────────────────────────────── #

tabs = st.tabs([
    "Overview",
    "System Comparison",
    "Player Lookup",
    "Disagreements",
    "Position & Age",
    "Top Misses",
    "Glossary",
])


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 0 — Overview
# ═══════════════════════════════════════════════════════════════════════════

with tabs[0]:
    st.header("Overview")

    if df.empty or not selected_sources:
        st.warning("No data matches the current filters. Adjust the sidebar.")
    else:
        active_sources = [s for s in selected_sources if s in df["source"].unique()]

        # ── Metric cards ──────────────────────────────────────────────────── #
        st.subheader("Overall Accuracy — Norm. MAE%")
        st.caption("Lower = more accurate. Normalized MAE = avg(MAE / mean actual) across all 9 stats.")

        metric_cols = st.columns(min(len(active_sources), 4))
        for i, source in enumerate(active_sources):
            sub = df[df["source"] == source]
            norm_maes = []
            for stat in EVAL_STATS:
                p, a = f"{stat}_proj", f"{stat}_actual"
                if p in sub.columns and a in sub.columns:
                    mae = (sub[a] - sub[p]).abs().mean()
                    m   = sub[a].mean()
                    if m:
                        norm_maes.append(mae / abs(m))
            composite = np.nanmean(norm_maes) * 100 if norm_maes else np.nan
            with metric_cols[i % 4]:
                st.metric(source, f"{composite:.1f}%")

        st.markdown("---")

        # ── MAE comparison table with conditional color formatting ─────────── #
        st.subheader("MAE by Stat — All Systems")
        st.caption(
            "Green = low MAE (most accurate), Red = high MAE (least accurate), "
            "compared across systems per stat row."
        )

        mae_dict = {}
        for source in active_sources:
            sub = df[df["source"] == source]
            col_data = {}
            for stat in EVAL_STATS:
                p, a = f"{stat}_proj", f"{stat}_actual"
                if p in sub.columns and a in sub.columns:
                    col_data[stat.upper()] = (sub[a] - sub[p]).abs().mean()
            mae_dict[source] = col_data

        if mae_dict:
            mae_df = pd.DataFrame(mae_dict)   # rows = stats, cols = sources

            if len(active_sources) > 1:
                mae_df["Best System"] = mae_df[active_sources].idxmin(axis=1)

            styled_mae = (
                mae_df[active_sources]
                .style
                .format(_auto_fmt)
                .background_gradient(cmap="RdYlGn_r", axis=1)
            )
            st.dataframe(styled_mae, use_container_width=True)

            if len(active_sources) > 1:
                st.caption(
                    "**Best per stat:** "
                    + "  |  ".join(
                        f"{stat}: **{row['Best System']}**"
                        for stat, row in mae_df.iterrows()
                    )
                )

        # ── Normalized MAE bar chart (advanced) ───────────────────────────── #
        with st.expander("Advanced: Normalized MAE Bar Chart"):
            palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
            x     = np.arange(len(EVAL_STATS))
            n_src = len(active_sources)
            width = 0.75 / max(n_src, 1)

            fig0, ax0 = plt.subplots(figsize=(10, 4))
            for i, source in enumerate(active_sources):
                sub = df[df["source"] == source]
                norm_pct = []
                for stat in EVAL_STATS:
                    p, a = f"{stat}_proj", f"{stat}_actual"
                    if p in sub.columns and a in sub.columns:
                        mae = (sub[a] - sub[p]).abs().mean()
                        m   = sub[a].mean()
                        norm_pct.append(mae / abs(m) * 100 if m else 0)
                    else:
                        norm_pct.append(0)
                offset = (i - n_src / 2 + 0.5) * width
                ax0.bar(x + offset, norm_pct, width * 0.9,
                        label=source, color=palette[i % len(palette)], alpha=0.85)

            ax0.set_xticks(x)
            ax0.set_xticklabels([s.upper() for s in EVAL_STATS])
            ax0.set_ylabel("MAE / Mean Actual (%)")
            ax0.set_title("Normalized MAE by Stat and Projection System")
            ax0.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}%"))
            ax0.legend()
            plt.tight_layout()
            st.pyplot(fig0)
            plt.close(fig0)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1 — System Comparison
# ═══════════════════════════════════════════════════════════════════════════

with tabs[1]:
    st.header("System Comparison")

    if df.empty or not selected_sources:
        st.warning("No data matches the current filters. Adjust the sidebar.")
    else:
        active_sources = [s for s in selected_sources if s in df["source"].unique()]

        if len(active_sources) < 2:
            st.info("Select at least 2 projection systems in the sidebar to compare.")
        else:
            stat_table, ranking = _cached_system_comparison(df)

            # ── Overall ranking ──────────────────────────────────────────── #
            st.subheader("Overall Accuracy Ranking")
            medals = ["🥇", "🥈", "🥉", "4th"]
            rank_cols = st.columns(min(len(active_sources), 4))
            for i, (source, row) in enumerate(ranking.iterrows()):
                medal = medals[i] if i < len(medals) else f"{i+1}th"
                with rank_cols[i % 4]:
                    st.metric(f"{medal} {source}", f"{row['Norm.MAE%']:.2f}%")
                    st.caption(f"{int(row['Stat Wins'])} stat wins")

            st.markdown("---")

            # ── Per-stat MAE table ────────────────────────────────────────── #
            st.subheader("MAE by Stat — Side by Side")
            st.caption("Green = best system for that stat, Red = worst.")
            display_rows = []
            for stat, row in stat_table.iterrows():
                d_row = {"Stat": stat}
                for source in active_sources:
                    if source in row.index:
                        d_row[source] = row[source]
                d_row["Winner"] = row.get("Winner", "")
                display_rows.append(d_row)

            disp_df = pd.DataFrame(display_rows).set_index("Stat")
            num_cols = [c for c in active_sources if c in disp_df.columns]
            styled_comp = (
                disp_df[num_cols]
                .style
                .format(_auto_fmt)
                .background_gradient(cmap="RdYlGn_r", axis=1)
            )
            st.dataframe(styled_comp, use_container_width=True)
            if "Winner" in disp_df.columns:
                winners = disp_df["Winner"].to_dict()
                st.caption(
                    "**Winners:** "
                    + "  |  ".join(f"{stat}: **{sys}**" for stat, sys in winners.items())
                )

            # ── Plotly interactive scatter (advanced) ─────────────────────── #
            with st.expander(f"Advanced: Projected vs. Actual Scatter — {selected_stat.upper()}"):
                scatter_source = st.selectbox(
                    "System to plot", active_sources, key="scatter_sys"
                )

                sub_sc  = df[df["source"] == scatter_source]
                p_sc    = f"{selected_stat}_proj"
                a_sc    = f"{selected_stat}_actual"
                plot_df = sub_sc[["name", "pos", p_sc, a_sc]].dropna().copy()
                plot_df["Error"] = plot_df[a_sc] - plot_df[p_sc]

                if plot_df.empty:
                    st.info("Not enough data for scatter plot with current filters.")
                else:
                    val_fmt = ":.4f" if _is_rate(selected_stat) else ":.1f"
                    err_fmt = ":+.4f" if _is_rate(selected_stat) else ":+.2f"

                    fig_sc = px.scatter(
                        plot_df,
                        x=p_sc, y=a_sc,
                        hover_name="name",
                        hover_data={
                            "pos": True,
                            p_sc: val_fmt,
                            a_sc: val_fmt,
                            "Error": err_fmt,
                        },
                        color="Error",
                        color_continuous_scale="RdYlGn",
                        color_continuous_midpoint=0,
                        labels={
                            p_sc: f"Projected {selected_stat.upper()}",
                            a_sc: f"Actual {selected_stat.upper()}",
                            "Error": "Error (Actual − Proj)",
                        },
                        title=(
                            f"{scatter_source}: Projected vs. Actual {selected_stat.upper()}"
                            f"  (n={len(plot_df)} players)"
                        ),
                    )
                    lo = min(plot_df[p_sc].min(), plot_df[a_sc].min())
                    hi = max(plot_df[p_sc].max(), plot_df[a_sc].max())
                    fig_sc.add_trace(go.Scatter(
                        x=[lo, hi], y=[lo, hi],
                        mode="lines",
                        line=dict(color="black", dash="dash", width=1),
                        name="Perfect accuracy",
                        showlegend=True,
                    ))
                    fig_sc.update_layout(height=520)
                    st.plotly_chart(fig_sc, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2 — Player Lookup
# ═══════════════════════════════════════════════════════════════════════════

with tabs[2]:
    st.header("Player Lookup")
    st.caption(
        "Search for any qualified hitter (502+ PA). "
        "Source filter applies; position/age filters do not — you're looking up a specific player."
    )

    search = st.text_input(
        "Player name", placeholder="e.g. Judge, Betts, Ohtani, Raleigh..."
    )

    if not search:
        st.info("Type a player's last name (or partial name) to load their projection profile.")
    else:
        search_pool = df_all.copy()
        if selected_sources:
            search_pool = search_pool[search_pool["source"].isin(selected_sources)]

        mask    = search_pool["name"].str.contains(search, case=False, na=False)
        matches = sorted(search_pool[mask]["name"].unique().tolist())

        if not matches:
            st.warning(f"No players found matching '{search}'.")
        else:
            selected_player = (
                st.selectbox("Select player", matches)
                if len(matches) > 1
                else matches[0]
            )

            player_df = search_pool[search_pool["name"] == selected_player].copy()

            if player_df.empty:
                st.warning("Player found in data but not visible with the current system filter.")
            else:
                sources_present = [s for s in all_sources if s in player_df["source"].unique()]

                # ── Build profile rows ─────────────────────────────────────── #
                rows = []
                for stat in EVAL_STATS:
                    p_key, a_key = f"{stat}_proj", f"{stat}_actual"
                    is_rt  = _is_rate(stat)
                    row    = {"Stat": stat.upper()}
                    act_v  = None
                    best_sys, best_abs_err = None, np.inf

                    for src in sources_present:
                        sub_r = player_df[player_df["source"] == src]
                        if sub_r.empty:
                            continue
                        if p_key in sub_r.columns:
                            pv = sub_r[p_key].iloc[0]
                            row[f"{src} Proj"] = (
                                round(float(pv), 4) if is_rt and pd.notna(pv)
                                else (round(float(pv), 1) if pd.notna(pv) else np.nan)
                            )
                        if a_key in sub_r.columns and act_v is None:
                            act_v = sub_r[a_key].iloc[0]

                    if pd.notna(act_v):
                        row["Actual"] = round(float(act_v), 4) if is_rt else round(float(act_v), 1)
                        for src in sources_present:
                            proj_v = row.get(f"{src} Proj")
                            if proj_v is not None and pd.notna(proj_v):
                                err = float(act_v) - float(proj_v)
                                row[f"{src} Err"] = round(err, 4) if is_rt else round(err, 1)
                                if abs(err) < abs(best_abs_err):
                                    best_abs_err = err
                                    best_sys = src

                    row["Best System"] = best_sys if best_sys else "—"
                    rows.append(row)

                # ── Emoji indicators ──────────────────────────────────────── #
                _ref_src = df_all["source"].iloc[0]
                _pop     = df_all[df_all["source"] == _ref_src]

                _spread_norms  = []
                _sys_mae_norms = {src: [] for src in sources_present}

                for row in rows:
                    stat  = row["Stat"].lower()
                    a_key = f"{stat}_actual"
                    pop_mean = _pop[a_key].mean() if a_key in _pop.columns else None
                    if not pop_mean:
                        continue

                    proj_vals = [
                        row[f"{src} Proj"] for src in sources_present
                        if pd.notna(row.get(f"{src} Proj"))
                    ]
                    if len(proj_vals) >= 2:
                        _spread_norms.append(
                            (max(proj_vals) - min(proj_vals)) / abs(pop_mean)
                        )

                    act_v = row.get("Actual")
                    if pd.notna(act_v):
                        for src in sources_present:
                            pv = row.get(f"{src} Proj")
                            if pv is not None and pd.notna(pv):
                                _sys_mae_norms[src].append(
                                    abs(float(act_v) - float(pv)) / abs(pop_mean)
                                )

                avg_spread    = float(np.mean(_spread_norms)) if _spread_norms else 0.0
                sys_composite = {
                    src: float(np.mean(v))
                    for src, v in _sys_mae_norms.items() if v
                }

                HIGH_DISAGREEMENT = 0.15
                ALL_FAILED        = 0.20

                show_yelling = avg_spread > HIGH_DISAGREEMENT and len(sources_present) >= 2
                show_alarm   = bool(sys_composite) and all(
                    v > ALL_FAILED for v in sys_composite.values()
                )

                name_display = selected_player
                if show_yelling:
                    name_display = "🗣️ " + name_display
                if show_alarm:
                    name_display += " 🚨"

                # ── Player card header ────────────────────────────────────── #
                first  = player_df.iloc[0]
                pos    = str(first.get("pos", "—"))        if pd.notna(first.get("pos"))        else "—"
                age    = str(int(first["age"]))             if pd.notna(first.get("age"))        else "—"
                team   = str(first.get("team_actual", "—")) if pd.notna(first.get("team_actual")) else "—"
                pa_act = first.get("pa_actual")
                bats   = str(first.get("bats", "—"))       if pd.notna(first.get("bats"))       else "—"

                st.subheader(name_display)
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Position", pos)
                c2.metric("Age",      age)
                c3.metric("Team",     team)
                c4.metric("PA (Actual)", f"{int(pa_act)}" if pd.notna(pa_act) else "—")
                c5.metric("Bats",     bats)

                if show_yelling or show_alarm:
                    legend_parts = []
                    if show_yelling:
                        legend_parts.append(
                            f"🗣️ Systems disagreed significantly "
                            f"(avg spread {avg_spread:.0%} of population mean)"
                        )
                    if show_alarm:
                        legend_parts.append(
                            f"🚨 All systems missed — composite MAE: "
                            + ", ".join(f"{src} {v:.0%}" for src, v in sys_composite.items())
                        )
                    st.caption("  |  ".join(legend_parts))

                st.markdown("---")

                # ── Key stats at a glance (front-and-center) ──────────────── #
                KEY_STATS = ["hr", "avg", "obp", "slg", "rbi", "sb"]
                key_rows  = [r for r in rows if r["Stat"].lower() in KEY_STATS]
                if key_rows:
                    st.subheader("Key Stats at a Glance")
                    st.dataframe(
                        pd.DataFrame(key_rows).set_index("Stat"),
                        use_container_width=True,
                    )

                # ── Full profile table (advanced) ─────────────────────────── #
                with st.expander("Full Projection Profile — All Stats & Systems"):
                    profile_df = pd.DataFrame(rows).set_index("Stat")
                    st.dataframe(profile_df, use_container_width=True)
                    st.caption(
                        "Error = Actual − Projected. Positive = player outperformed.  "
                        "Best System = system with smallest absolute error for each stat."
                    )

                st.info(
                    "Historical trend analysis requires multi-year data. "
                    "Only 2025 projections are currently loaded."
                )


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3 — Disagreements
# ═══════════════════════════════════════════════════════════════════════════

with tabs[3]:
    st.header("System Disagreements")
    st.caption(
        f"Players where projection systems diverged most on **{selected_stat.upper()}**. "
        "Spread = max projection − min projection across systems."
    )

    if df.empty or not selected_sources:
        st.warning("No data matches the current filters. Adjust the sidebar.")
    else:
        active_sources = [s for s in selected_sources if s in df["source"].unique()]

        if len(active_sources) < 2:
            st.info("Select at least 2 projection systems in the sidebar to find disagreements.")
        else:
            result = _cached_find_disagreements(df, selected_stat, n=50)

            if result.empty:
                st.info("No disagreement data available with current filters.")
            else:
                max_spread = float(result["spread"].max())
                step = 0.001 if _is_rate(selected_stat) else 0.5
                min_spread = st.slider(
                    "Minimum spread",
                    min_value=0.0,
                    max_value=round(max_spread, 3),
                    value=0.0,
                    step=step,
                    format="%.4f" if _is_rate(selected_stat) else "%.1f",
                    key="spread_slider",
                )

                filtered_result = result[result["spread"] >= min_spread]

                if filtered_result.empty:
                    st.warning("No players have a spread ≥ the minimum. Lower the slider.")
                else:
                    st.markdown(
                        f"**{len(filtered_result)} players** with spread ≥ "
                        f"{_fmt(min_spread, selected_stat)} on {selected_stat.upper()}"
                    )

                    # ── Ranked table ─────────────────────────────────────── #
                    def _spread_fmt(val):
                        if pd.isna(val): return "—"
                        return f"{val:.4f}" if _is_rate(selected_stat) else f"{val:.1f}"

                    disp_res = filtered_result.copy()
                    for col in active_sources + ["consensus", "spread", "actual"]:
                        if col in disp_res.columns:
                            disp_res[col] = disp_res[col].apply(_spread_fmt)
                    if "closest_error" in disp_res.columns:
                        disp_res["closest_error"] = disp_res["closest_error"].apply(
                            lambda v: (f"{v:+.4f}" if _is_rate(selected_stat) else f"{v:+.1f}")
                            if pd.notna(v) else "—"
                        )

                    st.dataframe(disp_res, use_container_width=True, hide_index=True)

                    # ── Who was right? ────────────────────────────────────── #
                    st.subheader("Who Was Right?")
                    win_counts = filtered_result["closest"].value_counts()
                    total = len(filtered_result)
                    win_cols = st.columns(len(active_sources))
                    for i, source in enumerate(active_sources):
                        wins = win_counts.get(source, 0)
                        with win_cols[i]:
                            st.metric(source, f"{wins} wins",
                                      f"{wins/total*100:.0f}% of contested cases")

                    # ── Spread bar chart (advanced) ───────────────────────── #
                    with st.expander("Advanced: Spread Chart (Top 15)"):
                        top_n = filtered_result.head(15)
                        pal   = dict(zip(active_sources,
                                        ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]))
                        bar_colors = [pal.get(r, "#999") for r in top_n["closest"]]

                        fig_dis, ax_dis = plt.subplots(
                            figsize=(10, max(3, len(top_n) * 0.45))
                        )
                        ax_dis.barh(top_n["name"], top_n["spread"],
                                    color=bar_colors, alpha=0.85)
                        ax_dis.set_xlabel(f"Spread ({selected_stat.upper()})")
                        ax_dis.set_title(
                            f"Top Disagreements: {selected_stat.upper()}  "
                            f"(bar color = winning system)"
                        )
                        ax_dis.invert_yaxis()
                        patches = [mpatches.Patch(color=pal[s], label=s)
                                   for s in active_sources if s in pal]
                        ax_dis.legend(handles=patches, loc="lower right")
                        plt.tight_layout()
                        st.pyplot(fig_dis)
                        plt.close(fig_dis)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4 — Position & Age Breakdown
# ═══════════════════════════════════════════════════════════════════════════

with tabs[4]:
    st.header("Position & Age Breakdown")

    if df.empty or not selected_sources:
        st.warning("No data matches the current filters. Adjust the sidebar.")
    else:
        active_sources = [s for s in selected_sources if s in df["source"].unique()]

        bias_source = st.radio(
            "System", active_sources, horizontal=True, key="bias_sys"
        )
        sub_bias = _add_age_group(df[df["source"] == bias_source].copy())

        # ── Directional bias heatmap ──────────────────────────────────────── #
        st.subheader(f"Directional Bias Heatmap — {selected_stat.upper()}")
        st.caption(
            "Cell = avg normalized directional error (actual − projected) / population mean. "
            "Blue = system overestimated (proj > actual).  "
            "Red = system underestimated (actual > proj).  "
            "White = accurate."
        )

        p_b = f"{selected_stat}_proj"
        a_b = f"{selected_stat}_actual"

        if p_b not in sub_bias.columns or a_b not in sub_bias.columns:
            st.info(f"Bias data not available for {selected_stat.upper()}.")
        else:
            pop_mean = df[a_b].mean()
            if pop_mean:
                sub_bias["_bias"] = (sub_bias[a_b] - sub_bias[p_b]) / abs(pop_mean)
            else:
                sub_bias["_bias"] = np.nan

            pivot = (
                sub_bias.groupby(["pos", "age_group"], observed=True)["_bias"]
                .mean()
                .unstack("age_group")
            )
            pivot = pivot[[g for g in AGE_LABELS if g in pivot.columns]]

            pos_counts = sub_bias.groupby("pos")["name"].count()
            pivot = pivot[pivot.index.isin(pos_counts[pos_counts >= 2].index)]

            if pivot.empty:
                st.info("Not enough data for the bias heatmap with current filters.")
            else:
                vals = pivot.values[~np.isnan(pivot.values)]
                max_abs = max(np.abs(vals).max() if len(vals) else 0, 0.05)

                fig_hm, ax_hm = plt.subplots(figsize=(10, max(3, len(pivot) * 0.6)))
                sns.heatmap(
                    pivot,
                    annot=True, fmt=".2f",
                    cmap="RdBu_r",
                    center=0,
                    vmin=-max_abs, vmax=max_abs,
                    ax=ax_hm,
                    cbar_kws={"label": "Avg Norm. Error (+ = system underestimated)"},
                    linewidths=0.5, linecolor="white",
                    mask=pivot.isna(),
                )
                ax_hm.set_title(
                    f"{bias_source} Directional Bias: {selected_stat.upper()} "
                    f"(Position × Age Group)"
                )
                ax_hm.set_xlabel("Age Group")
                ax_hm.set_ylabel("Position")
                plt.tight_layout()
                st.pyplot(fig_hm)
                plt.close(fig_hm)

        st.markdown("---")

        # ── MAE breakdown tables (advanced) ──────────────────────────────── #
        with st.expander("Advanced: MAE by Position"):
            for source in active_sources:
                sub = df[df["source"] == source]
                pos_summary = _cached_mae_by_group(sub, "pos")
                if not pos_summary.empty:
                    st.subheader(source)
                    styled_pos = pos_summary.style.background_gradient(
                        cmap="YlOrRd", subset=["Norm.MAE%"]
                    ).format(_auto_fmt, subset=[
                        c for c in pos_summary.columns if c not in ("N", "Norm.MAE%")
                    ]).format("{:.1f}%", subset=["Norm.MAE%"])
                    st.dataframe(styled_pos, use_container_width=True)

        with st.expander("Advanced: MAE by Age Group"):
            for source in active_sources:
                sub = _add_age_group(df[df["source"] == source])
                age_summary = _cached_mae_by_group(sub, "age_group")
                if not age_summary.empty:
                    st.subheader(source)
                    styled_age = age_summary.style.background_gradient(
                        cmap="YlOrRd", subset=["Norm.MAE%"]
                    ).format("{:.1f}%", subset=["Norm.MAE%"])
                    st.dataframe(styled_age, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 5 — Top Misses
# ═══════════════════════════════════════════════════════════════════════════

with tabs[5]:
    st.header("Top Misses")
    st.caption(
        f"Biggest outperformers and underperformers for **{selected_stat.upper()}** "
        "relative to the selected projection system."
    )

    if df.empty or not selected_sources:
        st.warning("No data matches the current filters. Adjust the sidebar.")
    else:
        active_sources = [s for s in selected_sources if s in df["source"].unique()]
        miss_source = st.radio(
            "System", active_sources, horizontal=True, key="miss_sys"
        )
        n_show = st.slider("Players to show per side", 5, 30, 15, key="miss_n")

        sub_miss = df[df["source"] == miss_source]
        over, under = _cached_top_misses(sub_miss, selected_stat, n=n_show)

        is_rt    = _is_rate(selected_stat)
        val_fmt  = "{:.4f}" if is_rt else "{:.1f}"
        diff_fmt = "{:+.4f}" if is_rt else "{:+.1f}"
        fmt_dict = {"Projected": val_fmt, "Actual": val_fmt, "Diff": diff_fmt}

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Outperformers")
            st.caption("Actual > Projected")
            st.dataframe(
                over.style.format(fmt_dict) if not over.empty else over,
                use_container_width=True,
            )
        with col2:
            st.subheader("Underperformers")
            st.caption("Actual < Projected")
            st.dataframe(
                under.style.format(fmt_dict) if not under.empty else under,
                use_container_width=True,
            )

        # ── Bar chart (advanced) ──────────────────────────────────────────── #
        with st.expander("Advanced: Top Misses Bar Chart"):
            n_chart = min(10, len(over), len(under))
            if n_chart > 0:
                fig_miss, (ax_o, ax_u) = plt.subplots(
                    1, 2, figsize=(12, max(4, n_chart * 0.45))
                )

                top_over  = over.head(n_chart)
                ax_o.barh(top_over["Player"], top_over["Diff"],
                          color="#2ca02c", alpha=0.85)
                ax_o.set_xlabel("Actual − Projected")
                ax_o.set_title(f"Outperformers: {selected_stat.upper()} ({miss_source})")
                ax_o.invert_yaxis()

                top_under = under.head(n_chart)
                ax_u.barh(top_under["Player"], top_under["Diff"].abs(),
                          color="#d62728", alpha=0.85)
                ax_u.set_xlabel("Projected − Actual (shortfall)")
                ax_u.set_title(f"Underperformers: {selected_stat.upper()} ({miss_source})")
                ax_u.invert_yaxis()

                plt.tight_layout()
                st.pyplot(fig_miss)
                plt.close(fig_miss)
            else:
                st.info("Not enough data for the chart with current filters.")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 6 — Glossary
# ═══════════════════════════════════════════════════════════════════════════

with tabs[6]:
    st.header("Glossary")
    st.caption("Plain-English definitions of terms used throughout PROFAR.")

    st.subheader("Accuracy Terms")

    glossary_accuracy = [
        ("MAE — Mean Absolute Error",
         "The average gap between what a system predicted and what actually happened. "
         "If a system predicted 30 home runs and a player hit 25, the error is 5. "
         "Lower MAE = more accurate."),
        ("Normalized MAE%",
         "MAE expressed as a percentage of the typical value for that stat. "
         "This lets us compare accuracy fairly across stats of very different scales "
         "(e.g. batting average ~0.270 vs. strikeouts ~120). "
         "Lower % = more accurate."),
        ("Directional Error / Bias",
         "Whether a system tends to predict too high or too low. "
         "Positive bias means the system underestimated (players did better than predicted). "
         "Negative bias means the system overestimated (players fell short of predictions)."),
        ("Spread",
         "The difference between the highest and lowest projection for the same player "
         "across all systems. A large spread means the systems strongly disagreed."),
        ("Composite MAE%",
         "A single summary score combining MAE% across all tracked stats for one system. "
         "Think of it as an overall report card grade — lower is better."),
    ]

    for term, definition in glossary_accuracy:
        with st.expander(term):
            st.write(definition)

    st.subheader("Projection Systems")

    glossary_systems = [
        ("PECOTA",
         "Baseball Prospectus's projection system. Uses historical player comparisons "
         "(comparable players) to forecast future performance. It is the only system here "
         "that also provides advanced metrics like WARP and DRC+."),
        ("ZiPS",
         "Dan Szymborski's projection system, published by FanGraphs. "
         "Uses a weighted average of recent seasons with adjustments for aging and park factors."),
        ("Steamer",
         "A projection system developed by Jared Cross and Dash Davidson, also on FanGraphs. "
         "Similar approach to ZiPS — weighted recent performance with aging curves."),
    ]

    for term, definition in glossary_systems:
        with st.expander(term):
            st.write(definition)

    st.subheader("Baseball Stats")

    glossary_stats = [
        ("G — Games",            "Number of games the player appeared in."),
        ("PA — Plate Appearances", "Total trips to the plate (at-bats + walks + hit by pitch + sacrifice flies/bunts)."),
        ("AB — At-Bats",         "Plate appearances that resulted in a hit or an out (excludes walks, HBP, sacrifices)."),
        ("R — Runs",             "Times the player scored a run."),
        ("H — Hits",             "Total base hits (singles + doubles + triples + home runs)."),
        ("HR — Home Runs",       "Balls hit over the fence. One of the most-predicted stats."),
        ("RBI — Runs Batted In", "Runs that scored as a direct result of the player's at-bat."),
        ("BB — Walks",           "Times the batter received four balls and took first base."),
        ("SO — Strikeouts",      "Times the batter struck out."),
        ("SB — Stolen Bases",    "Times the player successfully stole a base."),
        ("CS — Caught Stealing", "Times the player was thrown out attempting to steal a base."),
        ("AVG — Batting Average","Hits divided by at-bats. A classic measure of contact ability. League average is around .250."),
        ("OBP — On-Base Percentage",
         "How often a batter reaches base (hits + walks + HBP) divided by plate appearances. "
         "A better measure of offensive value than AVG. League average is around .320."),
        ("SLG — Slugging Percentage",
         "Total bases divided by at-bats. Rewards extra-base hits more than AVG. "
         "A home run counts as 4 bases. League average is around .410."),
        ("BABIP — Batting Average on Balls In Play",
         "Batting average on balls that were put in play (not home runs or strikeouts). "
         "High or low BABIP can indicate luck, and tends to regress toward .300 over time."),
        ("TB — Total Bases",     "Total bases from hits: 1B = 1, 2B = 2, 3B = 3, HR = 4."),
        ("1B/2B/3B",             "Singles, doubles, and triples."),
    ]

    for term, definition in glossary_stats:
        with st.expander(term):
            st.write(definition)

    st.subheader("Emoji Indicators (Player Lookup)")
    st.markdown("""
| Emoji | Meaning |
|-------|---------|
| 🗣️ | The projection systems disagreed significantly on this player — their forecasts were far apart from each other. |
| 🚨 | Every projection system missed badly — all had a composite error above 20% of the population average for this player. |
""")


# ═══════════════════════════════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("""<hr style='border-top:3px groove #0366d6;'>""", unsafe_allow_html=True)
st.markdown(
    f"""
    <div style='text-align:center;
                font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
                color:#586069; font-size:12px; padding: 6px 0 10px 0;'>
        ⚾ &nbsp; <b style='color:#003366'>PROFAR</b>
        &nbsp;::&nbsp; PRojection Optimizer For Actual Results
        &nbsp;::&nbsp; Season 2025
        &nbsp;::&nbsp; Data: PECOTA &middot; ZiPS &middot; Steamer
        &nbsp;::&nbsp; Last update: {last_updated}
        &nbsp; ⚾
        <br>
        <span style='font-size:10px; color:#959da5;'>
            &copy; 2025 PROFAR &nbsp;|&nbsp;
            Optimized for Internet Explorer 6.0 &nbsp;|&nbsp;
            800&times;600 or higher recommended
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
