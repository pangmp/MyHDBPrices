"""MyHDBPrices — a HDB resale transaction dashboard.

Run with:
    streamlit run app.py

Data source: data.gov.sg datastore API, dataset "Resale flat prices based on
address" (published by HDB, updated monthly).
"""

from __future__ import annotations

import re
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# --------------------------------------------------------------------- data source
DATASET_ID = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
DATASTORE_URL = "https://data.gov.sg/api/action/datastore_search"
DATASET_URL = f"https://data.gov.sg/datasets/{DATASET_ID}/view"

ROW_LIMIT = 5_000  # newest-N snapshot size, per the dataset's intended use
HISTORY_PAGE_SIZE = 10_000  # API max — larger pages mean fewer requests when paging
MAX_PAGES = 10  # 10 x 10,000 rows covers roughly 48 months of sales
REQUEST_SPACING = 0.4  # polite gap between pages
MAX_ATTEMPTS = 3  # retries for a rate-limited page
CACHE_MINUTES = 15

FLAT_TYPE_ORDER = [
    "1 ROOM",
    "2 ROOM",
    "3 ROOM",
    "4 ROOM",
    "5 ROOM",
    "EXECUTIVE",
    "MULTI-GENERATION",
]

# None = exactly the newest ROW_LIMIT sales; an int = enough pages to cover N months.
HISTORY_WINDOWS = {
    "Most recent 5,000 sales": None,
    "Last 12 months": 12,
    "Last 24 months": 24,
    "Last 36 months": 36,
}

# ------------------------------------------------------- palette (NCS, dark-first)
NAVY = "#00205C"
CYAN = "#00A7E1"
MAGENTA = "#E82370"
FONT = "Ubuntu, 'Segoe UI', Roboto, sans-serif"

# One colour per flat type, kept apart within the brand family (cycling the
# series by position made 1 ROOM and 3 ROOM nearly the same cyan) and stable
# whichever types the current filter leaves in view.
FLAT_TYPE_COLOURS = {
    "1 ROOM": "#9AA8BD",
    "2 ROOM": "#E82370",
    "3 ROOM": "#00A7E1",
    "4 ROOM": "#7E9CD8",
    "5 ROOM": "#F06BA6",
    "EXECUTIVE": "#3D5D96",
    "MULTI-GENERATION": "#5FC6EE",
}


def is_dark() -> bool:
    """True when the active Streamlit theme is a dark base."""
    return str(st.get_option("theme.base") or "light").lower() == "dark"


def palette() -> dict:
    """Theme-aware colours: navy/cyan brand on dark, cyan/magenta accents on light.

    Charts use transparent backgrounds so they sit cleanly on either surface.
    """
    dark = is_dark()
    return {
        "dark": dark,
        "text": "#DCE6F5" if dark else NAVY,
        "muted": "#8FA3C0" if dark else "#6B7A90",
        "grid": "rgba(255,255,255,0.10)" if dark else "#E1E7F0",
        "hover_bg": "#0B2450" if dark else "#FFFFFF",
        # Brand colours first, then tints of them — no off-brand hues.
        "series": (
            [CYAN, MAGENTA, "#5FC6EE", "#7E9CD8", "#F06BA6", "#9AA8BD", "#2E6FA8"]
            if dark
            else [CYAN, NAVY, MAGENTA, "#5FC6EE", "#3D5D96", "#F5A0C4", "#6B7A90"]
        ),
    }


def style(
    fig: go.Figure,
    t: dict,
    *,
    height: int = 360,
    showlegend: bool | None = None,
    money_axis: str | None = "y",
    xaxis: dict | None = None,
    margin: dict | None = None,
) -> go.Figure:
    """Apply the palette and a clean, minimal chrome to a Plotly figure.

    Margins are deliberately generous: pinning them small disables Plotly's
    automatic room-finding, which slices long tick labels ("$645,000" rendered
    as a bare "0") and clips x-axis labels against the bottom of the card.
    """
    room = dict(l=64, r=18, t=48, b=48)
    if margin:
        room.update(margin)

    fig.update_layout(
        height=height,
        font=dict(family=FONT, size=12, color=t["text"]),
        title=dict(x=0, xanchor="left", font=dict(size=15, color=t["text"])),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=room,
        colorway=t["series"],
        hoverlabel=dict(bgcolor=t["hover_bg"], bordercolor="rgba(0,0,0,0)",
                        font=dict(family=FONT, size=12)),
        legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom",
                    font=dict(color=t["text"], size=11)),
        xaxis=dict(gridcolor=t["grid"], zeroline=False, ticks="",
                   title_font=dict(size=12, color=t["muted"]),
                   tickfont=dict(size=11, color=t["muted"]),
                   **(xaxis or {})),
        yaxis=dict(gridcolor=t["grid"], zeroline=False, ticks="",
                   title_font=dict(size=12, color=t["muted"]),
                   tickfont=dict(size=11, color=t["muted"])),
    )
    if showlegend is not None:
        fig.update_layout(showlegend=showlegend)
    if money_axis in ("x", "y"):
        # Compact money ticks ($645k, $1.2M) so labels stay narrow and legible.
        fig.update_layout(**{f"{money_axis}axis_tickprefix": "$",
                             f"{money_axis}axis_tickformat": ".3~s"})
    return fig


def month_ticks(months: int) -> tuple[str, int]:
    """How dense the x-axis month ticks should be for N months of data."""
    if months <= 8:
        return "M1", 0
    if months <= 14:
        return "M1", -30
    if months <= 24:
        return "M2", -30
    return "M3", -30


PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


# ------------------------------------------------------------------------ data
_RETRY_AFTER_RE = re.compile(r"in\s+(\d+)\s+second", re.I)


def _retry_after(resp: requests.Response) -> float:
    """Seconds the API asked us to wait (it says so in the 429 body)."""
    match = _RETRY_AFTER_RE.search(resp.text or "")
    return min(float(match.group(1)) + 1 if match else 5.0, 30.0)


def _request_page(offset: int, limit: int = ROW_LIMIT) -> list[dict]:
    """One datastore page, newest month first. Backs off politely on rate limits."""
    params = {
        "resource_id": DATASET_ID,
        "limit": limit,
        "sort": "month desc",
        "offset": offset,
    }
    for attempt in range(1, MAX_ATTEMPTS + 1):
        resp = requests.get(DATASTORE_URL, params=params, timeout=30)

        if resp.status_code == 429:  # rate limited — wait and try the same page again
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    "data.gov.sg rate limit (HTTP 429) persisted after "
                    f"{MAX_ATTEMPTS} attempts. Wait ~30s and press Refresh from API."
                )
            time.sleep(_retry_after(resp))
            continue

        if resp.status_code == 409:
            raise RuntimeError(
                f"API rejected limit={limit} (HTTP 409); 10,000 is the maximum page size."
            )
        resp.raise_for_status()
        body = resp.json()
        if not body.get("success"):
            raise RuntimeError(f"data.gov.sg returned an error: {body.get('error')}")
        return body["result"].get("records") or []
    return []


@st.cache_data(ttl=CACHE_MINUTES * 60, show_spinner=False)
def fetch_resale_transactions(
    months_back: int | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Recent resale transactions as ``(typed DataFrame, complete)``.

    ``months_back=None`` makes exactly the plain API call — the newest
    ``ROW_LIMIT`` sales, newest month first. A month count pages through the
    newest-first results until that window is covered, which gives the monthly
    trend chart enough points to be worth reading.

    ``complete`` is False when the pull stopped early — a rate limit, or the
    page cap before reaching the requested window. The app shows what it has and
    warns, rather than failing outright.
    """
    if months_back is None:
        records, complete = _request_page(0, ROW_LIMIT), True
    else:
        cutoff = (pd.Timestamp.today().to_period("M") - months_back).strftime("%Y-%m")
        records, reached_start = [], False
        for page in range(MAX_PAGES):
            try:
                batch = _request_page(page * HISTORY_PAGE_SIZE, HISTORY_PAGE_SIZE)
            except RuntimeError:
                if not records:
                    raise
                return _build(records, months_back), False  # rate limit: partial pull
            if not batch:
                reached_start = True  # dataset exhausted before the cutoff
                break
            records.extend(batch)
            oldest = min(str(row.get("month", "")) for row in batch)
            if oldest < cutoff:
                reached_start = True  # we now have everything back to the cutoff
                break
            if len(batch) < HISTORY_PAGE_SIZE:
                reached_start = True
                break
            time.sleep(REQUEST_SPACING)
        # No break means MAX_PAGES ran out first: the window is incomplete.
        return _build(records, months_back), reached_start

    return _build(records), True


def _build(records: list[dict], months_back: int | None = None) -> pd.DataFrame:
    """Turn raw datastore rows into a typed, newest-first DataFrame."""
    if not records:
        raise RuntimeError("data.gov.sg returned no records.")

    df = pd.DataFrame(records).drop(columns=["_id"], errors="ignore")
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m")
    df["resale_price"] = pd.to_numeric(df["resale_price"], errors="coerce")
    df["floor_area_sqm"] = pd.to_numeric(df["floor_area_sqm"], errors="coerce")
    df["price_per_sqm"] = df["resale_price"] / df["floor_area_sqm"]
    df["town"] = df["town"].str.strip().str.title()

    present = [t for t in FLAT_TYPE_ORDER if t in set(df["flat_type"].unique())]
    extras = sorted(set(df["flat_type"].unique()) - set(FLAT_TYPE_ORDER))
    df["flat_type"] = pd.Categorical(df["flat_type"], present + extras, ordered=True)

    df = df.dropna(subset=["resale_price", "month"])

    if months_back:
        # Pages are 10,000 rows, so the last one usually overshoots the window.
        first_month = (pd.Timestamp.today().to_period("M") - months_back).to_timestamp()
        df = df[df["month"] >= first_month]

    return df.sort_values("month", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------- charts
def monthly_median_trend(df: pd.DataFrame, t: dict) -> go.Figure:
    monthly = df.groupby("month", observed=True)["resale_price"].median().sort_index()
    frame = monthly.reset_index()
    months = pd.DatetimeIndex(frame["month"])
    dtick, angle = month_ticks(len(months))

    fig = px.line(
        frame,
        x="month",
        y="resale_price",
        labels={"month": "", "resale_price": "Median resale price"},
        markers=True,
    )
    fig.update_traces(
        line=dict(color=t["series"][0], width=3),
        marker=dict(size=8, color=t["series"][0], line=dict(width=2, color=t["hover_bg"])),
        hovertemplate="%{x|%b %Y}<br>Median <b>$%{y:,.0f}</b><extra></extra>",
    )
    fig.add_hline(
        y=float(monthly.median()),
        line=dict(color=t["muted"], width=1, dash="dot"),
        annotation_text="period median",
        annotation_font=dict(color=t["muted"], size=11),
        annotation_position="top left",
    )
    pad = pd.Timedelta(days=14)
    return style(
        fig,
        t,
        height=360,
        showlegend=False,
        xaxis={
            # Without an explicit policy Plotly picks weekly ticks across a short
            # span ("Oct 4, Oct 11, …"), so no month label ever shows. Pin the
            # ticks to month starts and label them as months.
            "dtick": dtick,
            "tickformat": "%b %Y",
            "tickangle": angle,
            "showgrid": True,
            # Breathe room at both ends so the first/last month labels and the
            # end markers are not glued to the card edge.
            "range": [
                (months.min() - pad).strftime("%Y-%m-%d"),
                (months.max() + pad).strftime("%Y-%m-%d"),
            ],
        },
        margin={"b": 72 if angle else 48},
    )


def median_price_by_town(df: pd.DataFrame, t: dict, top: int = 12) -> go.Figure:
    by_town = (
        df.groupby("town", observed=True)["resale_price"]
        .median()
        .sort_values(ascending=False)
        .head(top)
        .sort_values()
    )
    frame = by_town.reset_index()
    colours = [t["series"][1] if i == len(frame) - 1 else t["series"][0]
               for i in range(len(frame))]

    fig = px.bar(
        frame,
        x="resale_price",
        y="town",
        orientation="h",
        labels={"resale_price": "Median resale price", "town": ""},
        text=frame["resale_price"].map(lambda v: f"${v / 1_000:,.0f}k"),
    )
    fig.update_traces(
        marker_color=colours,
        textposition="outside",
        cliponaxis=False,
        textfont=dict(size=11, color=t["muted"]),
        hovertemplate="%{y}<br>Median <b>$%{x:,.0f}</b><extra></extra>",
    )
    return style(
        fig,
        t,
        height=max(300, 30 * len(frame)),
        showlegend=False,
        money_axis="x",
        # Room for the longest town names ("Central Water Catchment") on the
        # left and the value labels past each bar; without it Plotly clips both.
        margin=dict(l=150, r=84),
    )


def area_vs_price(df: pd.DataFrame, t: dict) -> go.Figure:
    # Trim rows Plotly would silently drop, so customdata stays row-aligned.
    plot_df = df.dropna(subset=["floor_area_sqm", "resale_price"])
    types = [str(c) for c in df["flat_type"].cat.categories]
    colour_map = {
        name: FLAT_TYPE_COLOURS.get(name) or t["series"][i % len(t["series"])]
        for i, name in enumerate(types)
    }

    fig = px.scatter(
        plot_df,
        x="floor_area_sqm",
        y="resale_price",
        color="flat_type",
        color_discrete_map=colour_map,
        labels={
            "floor_area_sqm": "Floor area (sqm)",
            "resale_price": "Resale price",
            "flat_type": "Flat type",
        },
    )
    fig.update_traces(
        marker=dict(size=7, opacity=0.65, line=dict(width=0)),
        customdata=plot_df[["town"]].to_numpy(),
        hovertemplate="%{customdata[0]}<br>%{x:.0f} sqm · <b>$%{y:,.0f}</b>"
                      "<br>%{full_data.name}<extra></extra>",
    )
    return style(fig, t, height=380)


# --------------------------------------------------------------------- helpers
def compact_money(value: float) -> str:
    if pd.isna(value):
        return "—"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    return f"${value / 1_000:,.0f}k"


# ------------------------------------------------------------------------ page
st.set_page_config(
    page_title="MyHDBPrices — HDB resale dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

t = palette()

with st.sidebar:
    st.subheader("Data")
    window_label = st.selectbox(
        "History window",
        options=list(HISTORY_WINDOWS),
        index=0,
        help=(
            "The newest 5,000 sales cover roughly the last three months. "
            "Pick a longer window to deepen the monthly trend chart."
        ),
    )
    if st.button("Refresh from API", width="stretch", icon="🔄"):
        fetch_resale_transactions.clear()
        st.rerun()

with st.spinner("Fetching HDB resale transactions from data.gov.sg…"):
    try:
        df, complete = fetch_resale_transactions(HISTORY_WINDOWS[window_label])
    except Exception as err:  # noqa: BLE001 - surface any API/network failure
        st.error("Could not load data from data.gov.sg.")
        st.code(str(err))
        st.stop()

with st.sidebar:
    st.subheader("Filters")
    towns = st.multiselect("Town", sorted(df["town"].dropna().unique()),
                           placeholder="All towns")
    flat_types = st.multiselect("Flat type", [str(c) for c in df["flat_type"].cat.categories],
                                placeholder="All flat types")
    area_low = int(df["floor_area_sqm"].min())
    area_high = int(df["floor_area_sqm"].max())
    floor_area = st.slider(
        "Floor area (sqm)",
        min_value=area_low,
        max_value=area_high,
        value=(area_low, area_high),
        step=1,
        format="%d sqm",
    )
    st.divider()
    st.caption(
        f"{len(df):,} transactions loaded · {df['month'].min():%b %Y} – "
        f"{df['month'].max():%b %Y}"
    )

st.title("HDB resale dashboard")
st.caption(
    f"Latest transactions from [data.gov.sg]({DATASET_URL}) · "
    f"{df['month'].max():%B %Y} is the newest month on record."
)

if not complete:
    st.warning(
        "data.gov.sg rate-limited the download, so this history window is only "
        "partly loaded — the oldest months may be missing from the trend chart. "
        "Wait a few seconds and press **Refresh from API** for the full window."
    )

mask = (
    df["floor_area_sqm"].between(*floor_area)
    & df["resale_price"].notna()
)
if towns:
    mask &= df["town"].isin(towns)
if flat_types:
    mask &= df["flat_type"].isin(flat_types)
view = df.loc[mask]

if view.empty:
    st.info("No transactions match the current filters. Widen the range or clear a filter.")
    st.stop()

# ------------------------------------------------------------------- KPI cards
kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric(
    "Median Price",
    compact_money(view["resale_price"].median()),
    help="Median resale transaction value in the current selection.",
)
kpi2.metric(
    "Median Price/Sqm",
    f"${view['price_per_sqm'].median():,.0f}",
    help="Median resale price per square metre of floor area.",
)
kpi3.metric(
    "Transaction Count",
    f"{len(view):,}",
    help="Number of resale transactions in the current selection.",
)

# ------------------------------------------------------------- charts (1 / 2 + 3)
months_available = view["month"].nunique()

with st.container(border=True):
    st.subheader("Monthly median resale price")
    if months_available < 2:
        st.info(
            "Only one month of data is in view, so there is no trend to plot yet. "
            "Choose a longer **History window** in the sidebar."
        )
    else:
        st.plotly_chart(monthly_median_trend(view, t), theme=None, config=PLOTLY_CONFIG)
        if months_available < 6:
            st.caption(
                f"{months_available} months in view. Switch the sidebar **History window** "
                "to *Last 12 months* or longer for a meaningful trend."
            )

left, right = st.columns(2, gap="medium")

with left, st.container(border=True):
    st.subheader("Median resale price by town")
    st.plotly_chart(median_price_by_town(view, t), theme=None, config=PLOTLY_CONFIG)
    shown = min(12, view["town"].nunique())
    total = view["town"].nunique()
    if total > shown:
        st.caption(f"Top {shown} of {total} towns by median price.")

with right, st.container(border=True):
    st.subheader("Floor area vs resale price")
    st.plotly_chart(area_vs_price(view, t), theme=None, config=PLOTLY_CONFIG)
    st.caption("Each point is one resale transaction, coloured by flat type.")

st.divider()
st.caption(
    f"Source: data.gov.sg dataset `{DATASET_ID}` (HDB resale prices, updated monthly). "
    f"Figures are transaction values, not valuations. Cached for {CACHE_MINUTES} minutes."
)
