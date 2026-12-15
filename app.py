"""Automate & Visualize Your Data — Streamlit dashboard.

Upload any CSV (or pick a bundled sample) and the app profiles the columns
automatically and renders the chart types from Kaggle's Data Visualization
course (seaborn): line, bar, heatmap, scatter, regplot, lmplot, swarmplot,
histplot, kdeplot and jointplot.
"""

from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
# Friendly names for the bundled files (Kaggle "data-for-datavis" + seaborn flights),
# in the order they appear in the picker. Any other CSV dropped into data/ is
# listed after these under its file name.
SAMPLE_LABELS = {
    "insurance.csv": "Medical insurance costs",
    "spotify.csv": "Spotify daily streams of top songs (2017–18)",
    "museum_visitors.csv": "Los Angeles museum visitors per month",
    "fifa.csv": "FIFA world rankings over time",
    "flight_delays.csv": "Average airline arrival delay by month",
    "ign_scores.csv": "IGN review scores by platform & genre",
    "candy.csv": "Halloween candy power ranking",
    "iris.csv": "Iris flower measurements",
    "cancer.csv": "Breast cancer tumor measurements",
    "flights.csv": "Monthly airline passengers 1949–1960",
    "iris_setosa.csv": "Iris flowers: setosa only",
    "iris_versicolor.csv": "Iris flowers: versicolor only",
    "iris_virginica.csv": "Iris flowers: virginica only",
    "cancer_b.csv": "Breast cancer: benign tumors only",
    "cancer_m.csv": "Breast cancer: malignant tumors only",
}


def discover_samples() -> dict[str, str]:
    """Map picker label -> file name for every CSV in data/."""
    files = {p.name for p in DATA_DIR.glob("*.csv")}
    ordered = [f for f in SAMPLE_LABELS if f in files] + sorted(files - SAMPLE_LABELS.keys())
    return {(f"{SAMPLE_LABELS[f]} ({f})" if f in SAMPLE_LABELS else f): f for f in ordered}


SAMPLES = discover_samples()
MAX_CATEGORIES = 12        # max distinct values for a column to count as categorical
MAX_HUE_GROUPS = 3         # hue groups shown in point charts before folding to "Other"
MAX_LABEL_ROWS = 40       # max rows/values for a column to be used as bar or heatmap labels
SWARM_SAMPLE = 800         # swarmplot gets slow and unreadable beyond this
# Validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#9c9c9c"

st.set_page_config(page_title="Automate & Visualize Your Data",
                   page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid", palette=PALETTE,
              rc={"axes.edgecolor": "#cccccc", "grid.color": "#ececec",
                  "axes.titleweight": "bold", "figure.dpi": 110})


# --------------------------------------------------------------------------
# Data loading & profiling
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(raw: bytes, sep: str | None) -> pd.DataFrame:
    """Read CSV bytes, sniffing the delimiter, then auto-parse date-like columns."""
    df = pd.read_csv(BytesIO(raw), sep=sep, engine="python",
                     encoding_errors="replace")
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            sample = df[col].dropna().astype(str).str.strip().head(50)
            # European decimals: "1200,5" -> 1200.5
            if not sample.empty and sample.str.fullmatch(r"-?\d+(,\d+)?").all():
                df[col] = pd.to_numeric(df[col].astype(str).str.strip()
                                        .str.replace(",", ".", regex=False),
                                        errors="coerce")
                continue
            # dates must contain digits ("Jan" alone is a category, not a date)
            if (sample.empty or sample.str.fullmatch(r"-?\d+(\.\d+)?").all()
                    or not sample.str.contains(r"\d").all()):
                continue
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9:
                df[col] = parsed
    return df


def profile(df: pd.DataFrame) -> dict[str, list[str]]:
    """Split columns into numeric / categorical / datetime (row-ID columns are skipped)."""
    ids = {c for c in df.columns
           if c.lower() == "id" and df[c].nunique() == len(df)}
    dt = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    num = [c for c in df.select_dtypes("number").columns if c not in dt and c not in ids]
    cat = [c for c in df.columns
           if c not in dt and c not in ids
           # numeric columns count only if their values repeat (not one value per row)
           and (c not in num or df[c].nunique() <= min(MAX_CATEGORIES, len(df) // 2))
           and 1 < df[c].nunique() <= MAX_CATEGORIES]
    # numeric columns with few distinct values (e.g. "children") are both
    return {"numeric": num, "categorical": cat, "datetime": dt}


def fold_groups(s: pd.Series, keep: int = MAX_HUE_GROUPS) -> pd.Series:
    """Keep the `keep` most frequent groups; fold the rest into 'Other'."""
    s = s.astype(str)
    top = s.value_counts().index[:keep]
    return s.where(s.isin(top), "Other")


def hue_palette(values: pd.Series) -> dict[str, str]:
    """Color follows the entity (fixed slot order), 'Other' is gray."""
    groups = [g for g in sorted(values.unique()) if g != "Other"]
    pal = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}
    if "Other" in set(values):
        pal["Other"] = OTHER_COLOR
    return pal


def best_category(df: pd.DataFrame, cats: list[str], target: str) -> str | None:
    """Category whose group means differ most for `target` (spread / std)."""
    std = df[target].std()
    scores = {}
    for c in cats:
        if c == target or not std:
            continue
        means = df.groupby(df[c].astype(str))[target].mean()
        scores[c] = (means.max() - means.min()) / std
    return max(scores, key=scores.get) if scores else None


@contextmanager
def safe(what: str):
    """Show a warning instead of crashing the page when one chart can't be drawn."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001 — any plotting error on unknown data
        plt.close("all")
        st.warning(f"Could not draw {what} for this data: {exc}")


def show(fig) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def uniq(items: list[str]) -> list[str]:
    """Drop duplicate column names while keeping order."""
    return list(dict.fromkeys(items))


def none_opt(cols: list[str]) -> list[str]:
    return ["(none)"] + cols


# --------------------------------------------------------------------------
# Sidebar — data source
# --------------------------------------------------------------------------
st.sidebar.title("📊 Data source")
uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv", "txt"])
sample_name = st.sidebar.selectbox("…or use a sample dataset", list(SAMPLES),
                                   disabled=uploaded is not None)
sep_choice = st.sidebar.selectbox("Delimiter", ["Auto-detect", ",", ";", "\\t", "|"])
sep = None if sep_choice == "Auto-detect" else sep_choice.replace("\\t", "\t")

try:
    if uploaded is not None:
        df = load_csv(uploaded.getvalue(), sep)
        source = uploaded.name
    else:
        df = load_csv((DATA_DIR / SAMPLES[sample_name]).read_bytes(), sep)
        source = SAMPLES[sample_name]
except Exception as exc:  # noqa: BLE001 — show any parse error to the user
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

if df.empty or df.shape[1] < 1:
    st.warning("The file has no rows or columns.")
    st.stop()

cols = profile(df)

# Optional row filter on one categorical column
st.sidebar.divider()
st.sidebar.subheader("Filter")
filter_col = st.sidebar.selectbox("Filter by column", none_opt(cols["categorical"]))
if filter_col != "(none)":
    options = sorted(df[filter_col].dropna().astype(str).unique())
    picked = st.sidebar.multiselect("Keep values", options, default=options)
    df = df[df[filter_col].astype(str).isin(picked)]
    if df.empty:
        st.warning("The filter removed every row.")
        st.stop()

st.sidebar.divider()
st.sidebar.download_button("⬇️ Download current data (CSV)",
                           df.to_csv(index=False).encode(), file_name="data.csv")

# --------------------------------------------------------------------------
# Header & KPIs
# --------------------------------------------------------------------------
st.title("Automate & Visualize Your Data")
st.caption(f"Source: **{source}** · charts follow the Kaggle *Data Visualization* course (seaborn)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Rows", f"{len(df):,}")
k2.metric("Columns", df.shape[1])
k3.metric("Numeric / Categorical / Date",
          f"{len(cols['numeric'])} / {len(cols['categorical'])} / {len(cols['datetime'])}")
k4.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

tabs = st.tabs(["⚡ Auto dashboard", "🔎 Overview", "📈 Trends", "📊 Relationships",
                "📉 Distributions", "🧩 Categories", "🔥 Heatmap"])
num, cat, dts = cols["numeric"], cols["categorical"], cols["datetime"]
TARGET = num[-1] if num else None                      # usually the outcome column
BEST_CAT = best_category(df, cat, TARGET) if TARGET else None
# Row-label columns of "wide" tables, e.g. Month in flight_delays.csv or Platform in
# ign_scores.csv: the first column when it has one distinct value per row (short tables
# only), plus any text column with too many values to count as a category.
first = df.columns[0]
LABELS = uniq(([first] if first not in dts and len(df) <= MAX_LABEL_ROWS
               and df[first].nunique() == len(df) else [])
              + [c for c in df.columns if c not in num + dts + cat
                 and df[c].nunique() <= MAX_LABEL_ROWS])


# --------------------------------------------------------------------------
# 1. Auto dashboard — generated with no input from the user
# --------------------------------------------------------------------------
with tabs[0], safe("the auto dashboard"):
    st.subheader("Automatically generated charts")
    st.caption("Picked from the column types the app detected. Use the other tabs to choose columns yourself.")
    auto = []

    if dts and num:
        def _line():
            d = df.sort_values(dts[0])
            ys = num[:3]
            fig, ax = plt.subplots(figsize=(7, 3.6))
            for i, y in enumerate(ys):
                sns.lineplot(data=d, x=dts[0], y=y, ax=ax, label=y,
                             color=PALETTE[i], linewidth=2, errorbar=None)
            ax.set_title(f"{', '.join(ys)} over {dts[0]}")
            ax.set_ylabel("")
            if len(ys) == 1:
                ax.get_legend().remove()
            return fig
        auto.append(_line)

    if len(num) >= 2:
        corr = df[num].corr(numeric_only=True).abs()
        pairs = corr.where(~pd.DataFrame(
            [[i >= j for j in range(len(num))] for i in range(len(num))],
            index=num, columns=num)).stack().dropna()
        if not pairs.empty:
            x_, y_ = pairs.idxmax()

            def _reg(x_=x_, y_=y_):
                fig, ax = plt.subplots(figsize=(7, 3.6))
                sns.regplot(data=df, x=x_, y=y_, ax=ax, color=PALETTE[0],
                            scatter_kws={"s": 14, "alpha": 0.5},
                            line_kws={"color": PALETTE[1], "linewidth": 2})
                ax.set_title(f"Strongest link: {x_} vs {y_} (r = {df[x_].corr(df[y_]):.2f})")
                return fig
            auto.append(_reg)

    if num:
        target = num[-1]

        def _hist(target=target):
            fig, ax = plt.subplots(figsize=(7, 3.6))
            sns.histplot(data=df, x=target, kde=True, ax=ax, color=PALETTE[0])
            ax.set_title(f"Distribution of {target}")
            return fig
        auto.append(_hist)

        if cat:
            c0 = best_category(df, cat, target)
            if c0:
                def _bar(c0=c0, target=target):
                    order = df.groupby(c0)[target].mean().sort_values(ascending=False).index
                    fig, ax = plt.subplots(figsize=(7, 3.6))
                    sns.barplot(data=df, x=c0, y=target, order=order, ax=ax,
                                color=PALETTE[0], errorbar=None)
                    ax.set_title(f"Average {target} by {c0}")
                    ax.tick_params(axis="x", rotation=30 if df[c0].nunique() > 5 else 0)
                    return fig
                auto.append(_bar)

    if len(num) >= 2:
        def _corr():
            fig, ax = plt.subplots(figsize=(7, 3.6))
            sns.heatmap(df[num].corr(numeric_only=True), annot=len(num) <= 8,
                        fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                        linewidths=1, linecolor="white", ax=ax)
            ax.set_title("Correlation between numeric columns")
            return fig
        auto.append(_corr)

    if not auto:
        st.info("No numeric columns found — try the Overview tab.")
    for i in range(0, len(auto), 2):
        c1, c2 = st.columns(2)
        for slot, fn in zip((c1, c2), auto[i:i + 2]):
            with slot, safe("this chart"):
                show(fn())


# --------------------------------------------------------------------------
# 2. Overview
# --------------------------------------------------------------------------
with tabs[1], safe("the overview"):
    st.subheader("Data preview")
    st.dataframe(df.head(100), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Column profile")
        prof = pd.DataFrame({
            "type": ["date" if c in dts else "numeric" if c in num else "text/category"
                     for c in df.columns],
            "dtype": df.dtypes.astype(str).values,
            "unique": df.nunique().values,
            "missing": df.isna().sum().values,
            "missing %": (df.isna().mean() * 100).round(1).values,
        }, index=df.columns)
        st.dataframe(prof, width="stretch")
    with c2:
        st.subheader("Summary statistics")
        if num:
            st.dataframe(df[num].describe().T.round(2), width="stretch")
        else:
            st.info("No numeric columns.")


# --------------------------------------------------------------------------
# 3. Trends — line chart
# --------------------------------------------------------------------------
with tabs[2], safe("the line chart"):
    st.subheader("Line chart")
    if not num:
        st.info("A line chart needs at least one numeric column.")
    else:
        x_opts = dts + [c for c in num] + [c for c in df.columns if c not in dts + num]
        c1, c2, c3 = st.columns([1, 2, 1])
        x = c1.selectbox("X axis (time or order)", x_opts, key="line_x")
        ys = c2.multiselect("Y axis", [c for c in num if c != x],
                            default=[c for c in num if c != x][:2], key="line_y")
        hue = c3.selectbox("Split by", none_opt([c for c in cat if c != x]), key="line_h")
        if ys:
            d = df.sort_values(x)
            fig, ax = plt.subplots(figsize=(11, 4.5))
            if hue != "(none)" and len(ys) == 1:
                h = fold_groups(d[hue], keep=8)
                sns.lineplot(data=d.assign(**{hue: h}), x=x, y=ys[0], hue=hue,
                             palette=hue_palette(h), linewidth=2, errorbar=None, ax=ax)
            else:
                for i, y in enumerate(ys[:8]):
                    sns.lineplot(data=d, x=x, y=y, label=y, color=PALETTE[i],
                                 linewidth=2, errorbar=None, ax=ax)
                if hue != "(none)":
                    st.caption("‘Split by’ applies when one Y column is selected.")
            ax.set_title(f"{', '.join(ys)} by {x}")
            if len(ys) > 1:
                ax.set_ylabel("value")
            show(fig)


# --------------------------------------------------------------------------
# 4. Relationships — scatter, regplot, lmplot
# --------------------------------------------------------------------------
with tabs[3], safe("the scatter plots"):
    st.subheader("Scatter plots")
    if len(num) < 2:
        st.info("Scatter plots need at least two numeric columns.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        x = c1.selectbox("X", num, index=0, key="sc_x")
        y = c2.selectbox("Y", num, index=len(num) - 1, key="sc_y")
        hue_opts = none_opt(cat)
        hue = c3.selectbox("Color by", hue_opts, key="sc_h",
                           index=hue_opts.index(BEST_CAT) if BEST_CAT in hue_opts else 0)
        kind = c4.radio("Type", ["scatterplot", "regplot", "lmplot"],
                        key="sc_k", horizontal=True)

        if hue in (x, y):
            hue = "(none)"
            st.caption("‘Color by’ must differ from X and Y — ignoring it.")
        d = df[uniq([x, y] + ([hue] if hue != "(none)" else []))].dropna()
        if hue != "(none)":
            d[hue] = fold_groups(d[hue])
            pal = hue_palette(d[hue])
            if df[hue].nunique() > MAX_HUE_GROUPS:
                st.caption(f"Showing the {MAX_HUE_GROUPS} largest groups of *{hue}*; the rest are gray (‘Other’).")

        if kind == "scatterplot":
            fig, ax = plt.subplots(figsize=(11, 4.8))
            sns.scatterplot(data=d, x=x, y=y, ax=ax, s=28, alpha=0.75,
                            hue=None if hue == "(none)" else hue,
                            palette=None if hue == "(none)" else pal,
                            color=PALETTE[0], edgecolor="white", linewidth=0.5)
            ax.set_title(f"{y} vs {x}")
            show(fig)
        elif kind == "regplot" or hue == "(none)":
            fig, ax = plt.subplots(figsize=(11, 4.8))
            sns.regplot(data=d, x=x, y=y, ax=ax, color=PALETTE[0],
                        scatter_kws={"s": 18, "alpha": 0.5},
                        line_kws={"color": PALETTE[1], "linewidth": 2})
            ax.set_title(f"{y} vs {x} with regression line (r = {d[x].corr(d[y]):.2f})")
            show(fig)
            if kind == "lmplot":
                st.caption("lmplot draws one regression line per group — pick a ‘Color by’ column.")
        else:
            g = sns.lmplot(data=d, x=x, y=y, hue=hue, palette=pal, height=4.8,
                           aspect=2.2, scatter_kws={"s": 18, "alpha": 0.6})
            g.ax.set_title(f"{y} vs {x}, one regression line per {hue}")
            show(g.figure)


# --------------------------------------------------------------------------
# 5. Distributions — histplot, kdeplot, jointplot
# --------------------------------------------------------------------------
with tabs[4], safe("the distributions"):
    st.subheader("Distributions")
    if not num:
        st.info("Distributions need at least one numeric column.")
    else:
        c1, c2, c3 = st.columns(3)
        col = c1.selectbox("Column", num, index=len(num) - 1, key="ds_c")
        hue_opts = none_opt(cat)
        hue = c2.selectbox("Split by", hue_opts, key="ds_h",
                           index=hue_opts.index(BEST_CAT) if BEST_CAT in hue_opts else 0)
        kind = c3.radio("Type", ["histplot", "kdeplot"], key="ds_k", horizontal=True)

        if hue == col:
            hue = "(none)"
        d = df[uniq([col] + ([hue] if hue != "(none)" else []))].dropna()
        kw = {}
        if hue != "(none)":
            d[hue] = fold_groups(d[hue])
            kw = {"hue": hue, "palette": hue_palette(d[hue])}
        else:
            kw = {"color": PALETTE[0]}
        fig, ax = plt.subplots(figsize=(11, 4.2))
        if kind == "histplot":
            sns.histplot(data=d, x=col, ax=ax, alpha=0.6, edgecolor="white", **kw)
        else:
            sns.kdeplot(data=d, x=col, ax=ax, fill=True, alpha=0.35, linewidth=2,
                        common_norm=False, **kw)
        ax.set_title(f"Distribution of {col}" + (f" by {hue}" if hue != "(none)" else ""))
        show(fig)

        if len(num) >= 2:
            st.subheader("2D KDE (jointplot)")
            c1, c2 = st.columns(2)
            jx = c1.selectbox("X", num, index=0, key="jp_x")
            jy = c2.selectbox("Y", num, index=len(num) - 1, key="jp_y")
            if jx != jy:
                jd = df[[jx, jy]].dropna()
                if len(jd) > 3000:
                    jd = jd.sample(3000, random_state=0)
                try:  # KDE fails on tiny or constant data
                    g = sns.jointplot(data=jd, x=jx, y=jy, kind="kde", fill=True,
                                      cmap="Blues", color=PALETTE[0], height=5.5)
                    show(g.figure)
                except (ValueError, np.linalg.LinAlgError):
                    plt.close("all")
                    st.info("Not enough varied data for a 2D KDE. Showing points instead.")
                    g = sns.jointplot(data=jd, x=jx, y=jy, color=PALETTE[0], height=5.5)
                    show(g.figure)
            else:
                st.caption("Pick two different columns.")


# --------------------------------------------------------------------------
# 6. Categories — bar chart, swarmplot
# --------------------------------------------------------------------------
with tabs[5], safe("the bar chart"):
    st.subheader("Bar chart & swarm plot")
    bar_cats = uniq(cat + LABELS)
    if not bar_cats or not num:
        st.info("Needs one categorical or label column and one numeric column.")
    else:
        c1, c2, c3 = st.columns(3)
        cx = c1.selectbox("Category", bar_cats, key="ct_x",
                          index=bar_cats.index(BEST_CAT) if BEST_CAT in bar_cats else 0)
        v_opts = [c for c in num if c != cx] or num
        vy = c2.selectbox("Value", v_opts, key="ct_y",
                          index=v_opts.index(TARGET) if TARGET in v_opts else 0)
        agg = c3.selectbox("Bar aggregate", ["mean", "median", "sum", "count"], key="ct_a")

        if vy == cx:
            st.info("Pick a value column different from the category.")
    if bar_cats and num and vy != cx:
        d = df[[cx, vy]].dropna()
        if agg == "count":
            s = d[cx].astype(str).value_counts()
        else:
            s = d.groupby(d[cx].astype(str))[vy].agg(agg).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(11, 4.2))
        sns.barplot(x=s.index, y=s.values, ax=ax, color=PALETTE[0])
        ax.bar_label(ax.containers[0], fmt="{:,.0f}" if s.abs().max() >= 100 else "{:,.2f}",
                     padding=3, fontsize=9, color="#444444")
        ax.margins(y=0.12)
        ax.set_xlabel(cx)
        ax.set_ylabel("count" if agg == "count" else f"{agg} of {vy}")
        ax.set_title(f"{'Row count' if agg == 'count' else f'{agg.title()} {vy}'} by {cx}")
        ax.tick_params(axis="x", rotation=30 if len(s) > 5 else 0)
        show(fig)

        if d[cx].nunique() == len(d):
            st.caption(f"Each {cx} has a single row, so there is no swarm plot to draw.")
        else:
            sd = d if len(d) <= SWARM_SAMPLE else d.sample(SWARM_SAMPLE, random_state=0)
            if len(d) > SWARM_SAMPLE:
                st.caption(f"Swarm plot shows a random sample of {SWARM_SAMPLE} rows.")
            sd = sd.assign(**{cx: sd[cx].astype(str)})
            fig, ax = plt.subplots(figsize=(11, 4.2))
            sns.swarmplot(data=sd, x=cx, y=vy, ax=ax, size=3, color=PALETTE[0])
            ax.set_title(f"{vy} for each {cx} (swarm plot)")
            ax.tick_params(axis="x", rotation=30 if sd[cx].nunique() > 5 else 0)
            show(fig)


# --------------------------------------------------------------------------
# 7. Heatmap — correlation, pivot or the table as-is
# --------------------------------------------------------------------------
with tabs[6], safe("the heatmap"):
    st.subheader("Heatmap")
    modes = ["Correlation matrix", "Pivot table", "Table as-is"]
    mode = st.radio("Heatmap of", modes, horizontal=True, key="hm_m",
                    index=2 if LABELS and len(num) >= 2 and len(df) <= MAX_LABEL_ROWS else 0)
    if mode == "Table as-is":
        # The course's sns.heatmap(data=flight_data, annot=True): rows = labels, cells = values
        c1, c2 = st.columns([1, 3])
        idx = c1.selectbox("Row labels", LABELS + ["(row number)"], key="hm_i")
        vals = c2.multiselect("Columns", [c for c in num if c != idx],
                              default=[c for c in num if c != idx][:20], key="hm_vals")
        if not vals:
            st.info("Pick at least one numeric column.")
        else:
            t = df[vals] if idx == "(row number)" else df.set_index(idx)[vals]
            if len(t) > MAX_LABEL_ROWS:
                st.caption(f"Showing the first {MAX_LABEL_ROWS} of {len(t):,} rows.")
                t = t.head(MAX_LABEL_ROWS)
            fig, ax = plt.subplots(figsize=(min(1.5 + 0.9 * t.shape[1], 16),
                                            min(1.5 + 0.4 * t.shape[0], 14)))
            sns.heatmap(t, annot=t.size <= 300,
                        fmt=",.0f" if t.abs().max().max() >= 100 else ".1f",
                        cmap="Blues", linewidths=1, linecolor="white", ax=ax)
            ax.set_title(f"{', '.join(vals) if len(vals) <= 3 else f'{len(vals)} columns'}"
                         f" by {idx}")
            show(fig)
    elif mode == "Correlation matrix":
        if len(num) < 2:
            st.info("Needs at least two numeric columns.")
        else:
            corr = df[num].corr(numeric_only=True)
            fig, ax = plt.subplots(figsize=(min(1.1 * len(num) + 4, 16),
                                            min(0.8 * len(num) + 2.5, 13)))
            sns.heatmap(corr, annot=len(num) <= 12, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                        center=0, linewidths=1, linecolor="white", ax=ax)
            ax.set_title("Correlation (−1 = opposite, +1 = move together)")
            left, _ = st.columns([2, 1])
            with left:
                show(fig)
    else:
        grid_cols = cat + [c for c in df.columns
                           if c not in cat and c not in num and df[c].nunique() <= 40]
        if dts:  # offer year/month breakdowns for date columns
            for c in dts:
                df[f"{c} (year)"] = df[c].dt.year
                df[f"{c} (month)"] = df[c].dt.month
                grid_cols += [f"{c} (year)", f"{c} (month)"]
        grid_cols = list(dict.fromkeys(grid_cols))
        if len(grid_cols) < 2 or not num:
            st.info("Needs two low-cardinality columns (rows × columns) and a numeric value.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            r = c1.selectbox("Rows", grid_cols, index=0, key="hm_r")
            c = c2.selectbox("Columns", [g for g in grid_cols if g != r], key="hm_c")
            v = c3.selectbox("Value", num, index=len(num) - 1, key="hm_v")
            a = c4.selectbox("Aggregate", ["mean", "median", "sum"], key="hm_a")
            pv = df.pivot_table(index=r, columns=c, values=v, aggfunc=a)
            fig, ax = plt.subplots(figsize=(min(1 + 0.9 * pv.shape[1], 16),
                                            min(1.5 + 0.45 * pv.shape[0], 12)))
            sns.heatmap(pv, annot=pv.size <= 200, fmt=",.0f" if pv.abs().max().max() >= 100 else ".2f",
                        cmap="Blues", linewidths=1, linecolor="white", ax=ax)
            ax.set_title(f"{a.title()} {v} by {r} × {c}")
            show(fig)

st.divider()
st.caption("Built with Streamlit, pandas and seaborn · Upload your own CSV from the sidebar.")
