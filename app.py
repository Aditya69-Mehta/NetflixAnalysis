"""
Netflix Content Analysis Dashboard
Final Year Data Analytics Project
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Netflix Content Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;600;700&display=swap');

  html, body, [class*="css"] {
    background-color: #0d0d0d;
    color: #f0f0f0;
    font-family: 'Inter', sans-serif;
  }

  /* Hide default Streamlit menu */
  #MainMenu, footer, header {visibility: hidden;}

  /* HERO HEADER */
  .hero {
    background: linear-gradient(135deg, #1a0000 0%, #0d0d0d 50%, #1a0000 100%);
    border: 1px solid #e50914;
    border-radius: 12px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(229,9,20,0.15) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-title {
    font-family: 'Bebas Neue', cursive;
    font-size: 3.8rem;
    letter-spacing: 4px;
    color: #e50914;
    line-height: 1;
    margin: 0;
  }
  .hero-subtitle {
    font-size: 1rem;
    color: #999;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 0.5rem;
  }

  /* KPI CARDS */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
  }
  .kpi-card {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-top: 3px solid #e50914;
    border-radius: 8px;
    padding: 1.5rem;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
  }
  .kpi-card:hover {
    transform: translateY(-3px);
    border-color: #e50914;
  }
  .kpi-value {
    font-family: 'Bebas Neue', cursive;
    font-size: 2.8rem;
    color: #e50914;
    line-height: 1;
  }
  .kpi-label {
    font-size: 0.75rem;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 0.4rem;
  }

  /* SECTION HEADERS */
  .section-header {
    font-family: 'Bebas Neue', cursive;
    font-size: 1.8rem;
    letter-spacing: 3px;
    color: #f0f0f0;
    border-left: 4px solid #e50914;
    padding-left: 1rem;
    margin: 2rem 0 1rem 0;
  }

  /* INSIGHT BOX */
  .insight-box {
    background: linear-gradient(135deg, #1a0a0a, #1a1a1a);
    border: 1px solid #3a1a1a;
    border-left: 4px solid #e50914;
    border-radius: 8px;
    padding: 1.2rem 1.5rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
    color: #ccc;
    line-height: 1.6;
  }
  .insight-box strong { color: #e50914; }

  /* TABS */
  .stTabs [data-baseweb="tab-list"] {
    background: #1a1a1a;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #888;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
  }
  .stTabs [aria-selected="true"] {
    background: #e50914 !important;
    color: white !important;
  }

  /* SIDEBAR */
  [data-testid="stSidebar"] {
    background: #111;
    border-right: 1px solid #2a2a2a;
  }
  .sidebar-logo {
    font-family: 'Bebas Neue', cursive;
    font-size: 2rem;
    color: #e50914;
    letter-spacing: 3px;
    text-align: center;
    margin-bottom: 1rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid #2a2a2a;
  }

  /* DATAFRAME */
  [data-testid="stDataFrame"] {
    background: #1a1a1a;
    border-radius: 8px;
  }

  /* Metric override */
  [data-testid="metric-container"] {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 1rem;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    """Load and preprocess the Netflix dataset."""
    import os

    # Try to load from local file first
    local_paths = ["netflix_titles.csv", "data/netflix_titles.csv"]
    df = None
    for p in local_paths:
        if os.path.exists(p):
            df = pd.read_csv(p)
            break

    if df is None:
        st.error(
            "⚠️  Dataset not found! Please place `netflix_titles.csv` in the same folder as `app.py`.\n\n"
            "Download it from: https://www.kaggle.com/datasets/shivamb/netflix-shows"
        )
        st.stop()

    # ── Clean & engineer features ──────────────────────────────
    df.drop_duplicates(subset="show_id", inplace=True)

    # Date columns
    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
    df["year_added"] = df["date_added"].dt.year
    df["month_added"] = df["date_added"].dt.month
    df["month_name"] = df["date_added"].dt.strftime("%b")

    # Release year
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")

    # Duration
    df["duration_int"] = df["duration"].str.extract(r"(\d+)").astype(float)
    df["duration_unit"] = df["duration"].str.extract(r"([a-zA-Z ]+)").fillna("")
    df["duration_unit"] = df["duration_unit"].str.strip()

    # Age of content when added
    df["content_age"] = df["year_added"] - df["release_year"]
    df["content_age"] = df["content_age"].clip(0, 50)

    # Genres (exploded for multi-genre analysis)
    df["listed_in"] = df["listed_in"].fillna("Unknown")
    df["country"] = df["country"].fillna("Unknown")
    df["rating"] = df["rating"].fillna("Not Rated")
    df["director"] = df["director"].fillna("Unknown")

    # Rating category grouping
    rating_map = {
        "G": "Kids", "TV-G": "Kids", "TV-Y": "Kids", "TV-Y7": "Kids", "TV-Y7-FV": "Kids",
        "PG": "Family", "TV-PG": "Family",
        "PG-13": "Teen", "TV-14": "Teen",
        "R": "Adult", "TV-MA": "Adult", "NC-17": "Adult",
        "NR": "Not Rated", "UR": "Not Rated", "Not Rated": "Not Rated"
    }
    df["rating_group"] = df["rating"].map(rating_map).fillna("Other")

    return df


@st.cache_data(show_spinner=False)
def get_exploded_genres(df):
    genres = df.assign(genre=df["listed_in"].str.split(", ")).explode("genre")
    genres["genre"] = genres["genre"].str.strip()
    return genres


@st.cache_data(show_spinner=False)
def get_exploded_countries(df):
    countries = df.assign(country=df["country"].str.split(", ")).explode("country")
    countries["country"] = countries["country"].str.strip()
    return countries[countries["country"] != "Unknown"]


# ─────────────────────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────────────────────
NETFLIX_RED = "#e50914"
NETFLIX_DARK = "#b20710"
PLOTLY_TEMPLATE = "plotly_dark"

CHART_LAYOUT = dict(
    template=PLOTLY_TEMPLATE,
    paper_bgcolor="#1a1a1a",
    plot_bgcolor="#1a1a1a",
    font=dict(family="Inter", color="#ccc", size=12),
    margin=dict(l=20, r=20, t=40, b=20),
)

COLOR_SEQ = [
    "#e50914", "#ff6b6b", "#ff9f43", "#ffeaa7",
    "#74b9ff", "#a29bfe", "#fd79a8", "#55efc4",
    "#fdcb6e", "#6c5ce7", "#00cec9", "#d63031"
]


def style_fig(fig, title=""):
    fig.update_layout(**CHART_LAYOUT, title=dict(text=title, font=dict(size=15, color="#e50914")))
    return fig


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
def render_sidebar(df):
    with st.sidebar:
        st.markdown('<div class="sidebar-logo">NETFLIX<br>INTELLIGENCE</div>', unsafe_allow_html=True)

        st.markdown("### 🎛️ Filters")

        content_type = st.multiselect(
            "Content Type",
            options=df["type"].unique().tolist(),
            default=df["type"].unique().tolist()
        )

        year_range = st.slider(
            "Release Year Range",
            int(df["release_year"].min()),
            int(df["release_year"].max()),
            (2000, int(df["release_year"].max()))
        )

        all_ratings = sorted(df["rating"].dropna().unique().tolist())
        selected_ratings = st.multiselect(
            "Ratings", options=all_ratings, default=all_ratings
        )

        st.markdown("---")
        st.markdown("### 📊 Dataset Info")
        st.markdown(f"""
        <div style="font-size:0.8rem; color:#888; line-height:2">
        📁 Total Records: <b style="color:#e50914">{len(df):,}</b><br>
        🎬 Movies: <b style="color:#e50914">{len(df[df['type']=='Movie']):,}</b><br>
        📺 TV Shows: <b style="color:#e50914">{len(df[df['type']=='TV Show']):,}</b><br>
        📅 Year Range: <b style="color:#e50914">{int(df['release_year'].min())}–{int(df['release_year'].max())}</b>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.caption("🎓 Final Year Analytics Project\nData: Kaggle Netflix Shows Dataset")

    # Apply filters
    mask = (
        df["type"].isin(content_type) &
        df["release_year"].between(*year_range) &
        df["rating"].isin(selected_ratings)
    )
    return df[mask].copy()


# ─────────────────────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ─────────────────────────────────────────────────────────────
def tab_overview(df):
    movies = df[df["type"] == "Movie"]
    shows  = df[df["type"] == "TV Show"]

    # KPI cards
    avg_movie_dur = movies["duration_int"].median()
    unique_genres = get_exploded_genres(df)["genre"].nunique()

    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-value">{len(df):,}</div>
        <div class="kpi-label">Total Titles</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value">{len(movies):,}</div>
        <div class="kpi-label">Movies</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value">{len(shows):,}</div>
        <div class="kpi-label">TV Shows</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value">{unique_genres}</div>
        <div class="kpi-label">Unique Genres</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        # Movie vs TV Show donut
        type_counts = df["type"].value_counts()
        fig = go.Figure(go.Pie(
            labels=type_counts.index,
            values=type_counts.values,
            hole=0.65,
            marker=dict(colors=[NETFLIX_RED, "#333"]),
            textinfo="label+percent",
            textfont=dict(size=13, color="white"),
        ))
        fig.update_layout(
            **CHART_LAYOUT,
            title=dict(text="Content Split", font=dict(size=15, color=NETFLIX_RED)),
            showlegend=False,
            annotations=[dict(
                text=f"<b>{len(df):,}</b><br>titles",
                x=0.5, y=0.5, font_size=18, showarrow=False,
                font=dict(color="white", family="Bebas Neue")
            )]
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Rating group breakdown
        rg = df["rating_group"].value_counts().reset_index()
        rg.columns = ["Rating Group", "Count"]
        fig2 = px.bar(
            rg, x="Count", y="Rating Group", orientation="h",
            color="Count", color_continuous_scale=["#330000", NETFLIX_RED, "#ff6b6b"],
            text="Count"
        )
        fig2.update_traces(textfont=dict(color="white"), textposition="outside")
        fig2.update_layout(**CHART_LAYOUT, title=dict(text="Audience Rating Groups", font=dict(size=15, color=NETFLIX_RED)),
                           coloraxis_showscale=False, yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig2, use_container_width=True)

    # Content added over time
    st.markdown('<div class="section-header">Content Added Over Time</div>', unsafe_allow_html=True)
    yearly = df.groupby(["year_added", "type"]).size().reset_index(name="Count")
    yearly = yearly.dropna(subset=["year_added"])
    fig3 = px.area(
        yearly, x="year_added", y="Count", color="type",
        color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#ff9f43"},
        labels={"year_added": "Year", "Count": "Titles Added"},
        line_group="type"
    )
    fig3.update_traces(line_width=2)
    fig3.update_layout(**CHART_LAYOUT, title=dict(text="Annual Content Additions to Netflix", font=dict(size=15, color=NETFLIX_RED)),
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig3, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="insight-box">📌 <strong>Insight:</strong> Netflix dramatically ramped up content acquisition between 2015–2019, with movie additions peaking around 2019 before a post-pandemic correction.</div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="insight-box">📌 <strong>Insight:</strong> TV Shows have grown as a proportion of total content — reflecting Netflix\'s strategic pivot toward serialised, binge-worthy originals to retain subscribers.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# TAB 2 — GENRE ANALYSIS
# ─────────────────────────────────────────────────────────────
def tab_genre(df):
    genres_df = get_exploded_genres(df)

    st.markdown('<div class="section-header">Top Genres by Volume</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        top_n = st.slider("Show Top N Genres", 5, 30, 15, key="genre_n")
        top_genres = genres_df["genre"].value_counts().head(top_n).reset_index()
        top_genres.columns = ["Genre", "Count"]

        fig = px.bar(
            top_genres, x="Genre", y="Count",
            color="Count", color_continuous_scale=["#330000", NETFLIX_RED, "#ff9f43"],
            text="Count"
        )
        fig.update_traces(textfont=dict(color="white"), textposition="outside")
        fig.update_layout(**CHART_LAYOUT,
                          title=dict(text=f"Top {top_n} Genres on Netflix", font=dict(size=15, color=NETFLIX_RED)),
                          xaxis_tickangle=-35, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Genre split by content type
        genre_type = genres_df.groupby(["genre", "type"]).size().unstack(fill_value=0)
        genre_type["total"] = genre_type.sum(axis=1)
        genre_type = genre_type.sort_values("total", ascending=False).head(12).drop(columns="total")
        genre_type_pct = genre_type.div(genre_type.sum(axis=1), axis=0) * 100

        fig2 = go.Figure()
        colors_map = {"Movie": NETFLIX_RED, "TV Show": "#ff9f43"}
        for col in genre_type_pct.columns:
            fig2.add_trace(go.Bar(
                name=col, x=genre_type_pct.index,
                y=genre_type_pct[col],
                marker_color=colors_map.get(col, "#aaa")
            ))
        fig2.update_layout(
            **CHART_LAYOUT, barmode="stack",
            title=dict(text="Genre: Movie vs TV Show Mix (%)", font=dict(size=15, color=NETFLIX_RED)),
            xaxis_tickangle=-35,
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Genre heatmap by year
    st.markdown('<div class="section-header">Genre Popularity Over Time</div>', unsafe_allow_html=True)

    top15_genres = genres_df["genre"].value_counts().head(15).index.tolist()
    genre_year = (
        genres_df[genres_df["genre"].isin(top15_genres)]
        .groupby(["year_added", "genre"])
        .size().reset_index(name="count")
        .dropna(subset=["year_added"])
    )
    genre_pivot = genre_year.pivot(index="genre", columns="year_added", values="count").fillna(0)

    fig3 = px.imshow(
        genre_pivot,
        color_continuous_scale=["#0d0d0d", "#330000", NETFLIX_RED, "#ff9f43"],
        aspect="auto",
        labels=dict(color="Titles Added")
    )
    fig3.update_layout(**CHART_LAYOUT, title=dict(text="Genre Heatmap: Content Added Per Year", font=dict(size=15, color=NETFLIX_RED)))
    st.plotly_chart(fig3, use_container_width=True)

    # Genre co-occurrence
    st.markdown('<div class="section-header">Genre Co-occurrence Analysis</div>', unsafe_allow_html=True)

    st.markdown('<div class="insight-box">📌 <strong>Methodology:</strong> Co-occurrence counts how often two genres appear together in the same title — revealing Netflix\'s preferred genre blending strategies.</div>', unsafe_allow_html=True)

    top10 = genres_df["genre"].value_counts().head(10).index.tolist()
    co_matrix = pd.DataFrame(0, index=top10, columns=top10)
    for _, row in df.iterrows():
        title_genres = [g.strip() for g in str(row["listed_in"]).split(",")]
        relevant = [g for g in title_genres if g in top10]
        for i, g1 in enumerate(relevant):
            for g2 in relevant[i+1:]:
                co_matrix.loc[g1, g2] += 1
                co_matrix.loc[g2, g1] += 1

    fig4 = px.imshow(
        co_matrix,
        color_continuous_scale=["#0d0d0d", "#330000", NETFLIX_RED],
        aspect="equal",
        text_auto=True
    )
    fig4.update_layout(**CHART_LAYOUT, title=dict(text="Top-10 Genre Co-occurrence Matrix", font=dict(size=15, color=NETFLIX_RED)))
    st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# TAB 3 — RATINGS ANALYSIS
# ─────────────────────────────────────────────────────────────
def tab_ratings(df):
    st.markdown('<div class="section-header">Rating Distribution</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        rating_counts = df["rating"].value_counts().reset_index()
        rating_counts.columns = ["Rating", "Count"]
        fig = px.bar(
            rating_counts, x="Rating", y="Count",
            color="Count", color_continuous_scale=["#330000", NETFLIX_RED, "#ff9f43"],
            text="Count"
        )
        fig.update_traces(textfont=dict(color="white"), textposition="outside")
        fig.update_layout(**CHART_LAYOUT,
                          title=dict(text="All Ratings Distribution", font=dict(size=15, color=NETFLIX_RED)),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Rating by content type
        rt = df.groupby(["rating_group", "type"]).size().reset_index(name="count")
        fig2 = px.bar(
            rt, x="rating_group", y="count", color="type", barmode="group",
            color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#ff9f43"},
            text="count"
        )
        fig2.update_traces(textfont=dict(color="white"), textposition="outside")
        fig2.update_layout(**CHART_LAYOUT,
                           title=dict(text="Rating Group by Content Type", font=dict(size=15, color=NETFLIX_RED)),
                           legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig2, use_container_width=True)

    # Rating shift over time
    st.markdown('<div class="section-header">Rating Strategy Over Time</div>', unsafe_allow_html=True)

    rating_trend = (
        df.groupby(["year_added", "rating_group"])
        .size().reset_index(name="count")
        .dropna(subset=["year_added"])
    )
    rating_trend_pct = rating_trend.copy()
    totals = rating_trend_pct.groupby("year_added")["count"].transform("sum")
    rating_trend_pct["pct"] = (rating_trend_pct["count"] / totals * 100).round(1)

    fig3 = px.area(
        rating_trend_pct[rating_trend_pct["year_added"] >= 2010],
        x="year_added", y="pct", color="rating_group",
        color_discrete_sequence=COLOR_SEQ,
        labels={"year_added": "Year Added", "pct": "% of Content", "rating_group": "Rating"},
        groupnorm=""
    )
    fig3.update_layout(**CHART_LAYOUT,
                       title=dict(text="Audience Rating Mix Over Time (%)", font=dict(size=15, color=NETFLIX_RED)),
                       legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown('<div class="insight-box">📌 <strong>Insight:</strong> <strong>TV-MA (Adult)</strong> content has grown as Netflix\'s dominant rating category — reflecting the platform\'s push toward prestige drama and mature content to differentiate from family-oriented rivals.</div>', unsafe_allow_html=True)

    # Movie duration distribution
    st.markdown('<div class="section-header">Movie Duration Distribution</div>', unsafe_allow_html=True)

    movies = df[(df["type"] == "Movie") & df["duration_int"].notna()]
    col3, col4 = st.columns(2)

    with col3:
        fig4 = px.histogram(
            movies, x="duration_int", nbins=50,
            color_discrete_sequence=[NETFLIX_RED],
            labels={"duration_int": "Duration (minutes)", "count": "Number of Movies"}
        )
        fig4.add_vline(x=movies["duration_int"].median(), line_dash="dash", line_color="#ff9f43",
                       annotation_text=f"Median: {movies['duration_int'].median():.0f} min",
                       annotation_font_color="#ff9f43")
        fig4.update_layout(**CHART_LAYOUT, title=dict(text="Movie Duration Distribution", font=dict(size=15, color=NETFLIX_RED)))
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        dur_by_rating = movies.groupby("rating")["duration_int"].median().sort_values(ascending=False).reset_index()
        dur_by_rating.columns = ["Rating", "Median Duration (min)"]
        fig5 = px.bar(
            dur_by_rating, x="Rating", y="Median Duration (min)",
            color="Median Duration (min)",
            color_continuous_scale=["#330000", NETFLIX_RED, "#ff9f43"],
            text="Median Duration (min)"
        )
        fig5.update_traces(texttemplate="%{text:.0f}m", textfont=dict(color="white"), textposition="outside")
        fig5.update_layout(**CHART_LAYOUT,
                           title=dict(text="Median Movie Duration by Rating", font=dict(size=15, color=NETFLIX_RED)),
                           coloraxis_showscale=False)
        st.plotly_chart(fig5, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# TAB 4 — TRENDS
# ─────────────────────────────────────────────────────────────
def tab_trends(df):
    st.markdown('<div class="section-header">Content Addition Seasonality</div>', unsafe_allow_html=True)

    month_data = df.dropna(subset=["month_added"]).copy()
    month_agg = month_data.groupby(["month_added", "month_name", "type"]).size().reset_index(name="count")

    month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    month_agg["month_name"] = pd.Categorical(month_agg["month_name"], categories=month_order, ordered=True)
    month_agg = month_agg.sort_values("month_name")

    fig = px.line(
        month_agg, x="month_name", y="count", color="type",
        color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#ff9f43"},
        markers=True,
        labels={"month_name": "Month", "count": "Titles Added", "type": "Type"}
    )
    fig.update_traces(line_width=2.5, marker_size=8)
    fig.update_layout(**CHART_LAYOUT,
                      title=dict(text="Monthly Content Addition Patterns (All Years)", font=dict(size=15, color=NETFLIX_RED)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="insight-box">📌 <strong>Insight:</strong> Netflix typically sees content spikes in <strong>January</strong> (post-holiday fresh starts) and <strong>July</strong> (summer season) — aligning with subscriber acquisition campaigns.</div>', unsafe_allow_html=True)

    # Release year vs Added year — content age
    st.markdown('<div class="section-header">Content Age at Time of Addition</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        age_df = df[df["content_age"].notna() & (df["content_age"] >= 0)]
        fig2 = px.histogram(
            age_df, x="content_age", color="type", nbins=40,
            color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#ff9f43"},
            barmode="overlay", opacity=0.75,
            labels={"content_age": "Years Between Release & Netflix Addition", "count": "Titles"}
        )
        fig2.update_layout(**CHART_LAYOUT,
                           title=dict(text="How Old is Content When Added?", font=dict(size=15, color=NETFLIX_RED)),
                           legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        # Scatter: release year vs year added
        sample = df.dropna(subset=["release_year", "year_added"]).sample(min(1000, len(df)), random_state=42)
        fig3 = px.scatter(
            sample, x="release_year", y="year_added", color="type",
            color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#ff9f43"},
            opacity=0.6, size_max=5,
            labels={"release_year": "Release Year", "year_added": "Year Added to Netflix"}
        )
        fig3.update_layout(**CHART_LAYOUT,
                           title=dict(text="Release Year vs. Year Added (Sample n=1,000)", font=dict(size=15, color=NETFLIX_RED)),
                           legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig3, use_container_width=True)

    # Yearly release decade analysis
    st.markdown('<div class="section-header">Content by Decade of Production</div>', unsafe_allow_html=True)

    df_decade = df.copy()
    df_decade["decade"] = (df_decade["release_year"] // 10 * 10).astype("Int64").astype(str) + "s"
    decade_counts = df_decade.groupby(["decade", "type"]).size().reset_index(name="Count")
    decade_counts = decade_counts[decade_counts["decade"] != "<NA>s"]

    fig4 = px.bar(
        decade_counts, x="decade", y="Count", color="type", barmode="group",
        color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#ff9f43"},
        text="Count"
    )
    fig4.update_traces(textfont=dict(color="white"), textposition="outside")
    fig4.update_layout(**CHART_LAYOUT,
                       title=dict(text="Netflix Library by Production Decade", font=dict(size=15, color=NETFLIX_RED)),
                       legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# TAB 5 — STATISTICAL DEEP-DIVE
# ─────────────────────────────────────────────────────────────
def tab_stats(df):
    from scipy import stats as sp_stats

    st.markdown('<div class="section-header">Descriptive Statistics</div>', unsafe_allow_html=True)

    movies = df[(df["type"] == "Movie") & df["duration_int"].notna()]
    shows  = df[(df["type"] == "TV Show") & df["duration_int"].notna()]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg Movie Duration", f"{movies['duration_int'].mean():.0f} min")
    col2.metric("Median Movie Duration", f"{movies['duration_int'].median():.0f} min")
    col3.metric("Avg TV Seasons", f"{shows['duration_int'].mean():.1f}")
    col4.metric("Std Dev Movie Duration", f"{movies['duration_int'].std():.0f} min")

    # Box plots
    st.markdown('<div class="section-header">Duration Spread by Rating</div>', unsafe_allow_html=True)

    top_ratings = movies["rating"].value_counts().head(8).index.tolist()
    fig = px.box(
        movies[movies["rating"].isin(top_ratings)],
        x="rating", y="duration_int",
        color="rating", color_discrete_sequence=COLOR_SEQ,
        labels={"rating": "Rating", "duration_int": "Duration (min)"},
        points="outliers"
    )
    fig.update_layout(**CHART_LAYOUT,
                      title=dict(text="Movie Duration Distribution by Rating (Box Plot)", font=dict(size=15, color=NETFLIX_RED)),
                      showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # Hypothesis test
    st.markdown('<div class="section-header">Hypothesis Test: Do Ratings Affect Duration?</div>', unsafe_allow_html=True)

    tv_ma = movies[movies["rating"] == "TV-MA"]["duration_int"].dropna()
    pg13  = movies[movies["rating"] == "PG-13"]["duration_int"].dropna()

    if len(tv_ma) > 10 and len(pg13) > 10:
        t_stat, p_val = sp_stats.ttest_ind(tv_ma, pg13)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"""
            <div class="insight-box">
            <strong>Independent Samples t-Test</strong><br><br>
            H₀: Mean duration of TV-MA = Mean duration of PG-13<br>
            H₁: Mean durations differ<br><br>
            📊 TV-MA mean: <strong>{tv_ma.mean():.1f} min</strong> (n={len(tv_ma)})<br>
            📊 PG-13 mean: <strong>{pg13.mean():.1f} min</strong> (n={len(pg13)})<br><br>
            t-statistic: <strong>{t_stat:.3f}</strong><br>
            p-value: <strong>{p_val:.4f}</strong><br><br>
            {'✅ <strong>Reject H₀</strong> — statistically significant difference (p < 0.05)' if p_val < 0.05 else '❌ <strong>Fail to reject H₀</strong> — no significant difference'}
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(x=tv_ma, name="TV-MA", marker_color=NETFLIX_RED, opacity=0.7, nbinsx=30))
            fig2.add_trace(go.Histogram(x=pg13, name="PG-13", marker_color="#ff9f43", opacity=0.7, nbinsx=30))
            fig2.update_layout(**CHART_LAYOUT,
                               barmode="overlay",
                               title=dict(text="TV-MA vs PG-13 Duration Distributions", font=dict(size=15, color=NETFLIX_RED)),
                               legend=dict(orientation="h", yanchor="bottom", y=1.02),
                               xaxis_title="Duration (min)")
            st.plotly_chart(fig2, use_container_width=True)

    # Correlation
    st.markdown('<div class="section-header">Correlation: Release Year vs Duration</div>', unsafe_allow_html=True)

    corr_df = movies[["release_year", "duration_int", "content_age"]].dropna()
    corr_matrix = corr_df.corr()

    fig3 = px.imshow(
        corr_matrix, text_auto=True,
        color_continuous_scale=["#0d0d0d", "#330000", NETFLIX_RED],
        aspect="equal"
    )
    fig3.update_layout(**CHART_LAYOUT,
                       title=dict(text="Correlation Matrix (Movies)", font=dict(size=15, color=NETFLIX_RED)))
    st.plotly_chart(fig3, use_container_width=True)

    # Top directors
    st.markdown('<div class="section-header">Top Directors by Output</div>', unsafe_allow_html=True)

    dir_counts = (
        df[df["director"] != "Unknown"]["director"]
        .value_counts().head(20).reset_index()
    )
    dir_counts.columns = ["Director", "Titles"]
    fig4 = px.bar(
        dir_counts, x="Titles", y="Director", orientation="h",
        color="Titles", color_continuous_scale=["#330000", NETFLIX_RED, "#ff9f43"],
        text="Titles"
    )
    fig4.update_traces(textfont=dict(color="white"), textposition="outside")
    fig4.update_layout(**CHART_LAYOUT,
                       title=dict(text="Top 20 Most Prolific Netflix Directors", font=dict(size=15, color=NETFLIX_RED)),
                       coloraxis_showscale=False,
                       yaxis=dict(categoryorder="total ascending"),
                       height=550)
    st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# TAB 6 — RAW DATA EXPLORER
# ─────────────────────────────────────────────────────────────
def tab_data(df):
    st.markdown('<div class="section-header">Dataset Explorer</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    search = col1.text_input("🔍 Search title or director", "")
    filter_type = col2.selectbox("Content Type", ["All"] + df["type"].unique().tolist())
    filter_rating = col3.selectbox("Rating", ["All"] + sorted(df["rating"].dropna().unique().tolist()))

    filtered = df.copy()
    if search:
        mask = (
            filtered["title"].str.contains(search, case=False, na=False) |
            filtered["director"].str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]
    if filter_type != "All":
        filtered = filtered[filtered["type"] == filter_type]
    if filter_rating != "All":
        filtered = filtered[filtered["rating"] == filter_rating]

    st.markdown(f"<p style='color:#888; font-size:0.85rem'>Showing <b style='color:#e50914'>{len(filtered):,}</b> of {len(df):,} records</p>", unsafe_allow_html=True)

    show_cols = ["title", "type", "director", "country", "year_added", "release_year", "rating", "duration", "listed_in"]
    st.dataframe(
        filtered[show_cols].reset_index(drop=True),
        use_container_width=True,
        height=480
    )

    # Download
    csv_data = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️  Download Filtered Data as CSV",
        data=csv_data,
        file_name="netflix_filtered.csv",
        mime="text/csv"
    )

    # Summary stats
    st.markdown('<div class="section-header">Numeric Summary</div>', unsafe_allow_html=True)
    st.dataframe(df[["release_year", "year_added", "duration_int", "content_age"]].describe().round(2), use_container_width=True)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    # Hero header
    st.markdown("""
    <div class="hero">
      <p class="hero-title">NETFLIX CONTENT INTELLIGENCE</p>
      <p class="hero-subtitle">Final Year Data Analytics Project &nbsp;·&nbsp; Genre, Ratings & Trend Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    # Load data
    with st.spinner("Loading Netflix dataset..."):
        raw_df = load_data()

    # Sidebar filters → filtered df
    df = render_sidebar(raw_df)

    # Tabs
    tabs = st.tabs([
        "📊 Overview",
        "🎭 Genres",
        "⭐ Ratings",
        "📈 Trends",
        "🔬 Statistics",
        "🗃️ Data Explorer"
    ])

    with tabs[0]: tab_overview(df)
    with tabs[1]: tab_genre(df)
    with tabs[2]: tab_ratings(df)
    with tabs[3]: tab_trends(df)
    with tabs[4]: tab_stats(df)
    with tabs[5]: tab_data(df)


if __name__ == "__main__":
    main()
