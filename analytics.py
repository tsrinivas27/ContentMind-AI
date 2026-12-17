"""Analytics, KPI computation, gap analysis, and Plotly visualizations for ContentMind AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

EXPECTED_FUNNEL_STAGES = ["Awareness", "Consideration", "Decision", "Retention"]
EXPECTED_CHANNELS = [
    "LinkedIn",
    "Blog",
    "YouTube",
    "Instagram",
    "Email Newsletter",
    "X/Twitter",
]
EXPECTED_FORMATS = [
    "Educational Carousel",
    "Tutorial Video",
    "Programming Tip",
    "Code Walkthrough",
    "Short Video",
    "Promotional Post",
    "Case Study",
    "How-To Guide",
]

NUMERIC_COLUMNS = [
    "impressions",
    "clicks",
    "likes",
    "comments",
    "shares",
    "conversions",
    "engagement_rate",
    "ctr",
]

REQUIRED_COLUMNS = [
    "content_id",
    "brand_name",
    "publish_date",
    "title",
    "channel",
    "content_format",
    "topic",
    "category",
    "funnel_stage",
    "target_audience",
    "impressions",
    "clicks",
    "likes",
    "comments",
    "shares",
    "conversions",
    "engagement_rate",
    "ctr",
    "campaign_notes",
    "data_label",
]

COLUMN_ALIASES = {
    "Content ID": "content_id",
    "Brand": "brand_name",
    "Published date": "publish_date",
    "Title": "title",
    "Topic": "topic",
    "Category": "category",
    "Platform": "channel",
    "Content format": "content_format",
    "Funnel stage": "funnel_stage",
    "Target audience": "target_audience",
    "Impressions": "impressions",
    "Clicks": "clicks",
    "Likes": "likes",
    "Comments": "comments",
    "Shares": "shares",
    "Conversions": "conversions",
    "Engagement rate": "engagement_rate",
    "CTR": "ctr",
    "Performance feedback": "campaign_notes",
    "Data label": "data_label",
}


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent types and calculated metrics on a content DataFrame."""
    if df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    cleaned = df.copy().rename(columns=COLUMN_ALIASES)
    float_cols = {"engagement_rate", "ctr"}
    for col in REQUIRED_COLUMNS:
        if col not in cleaned.columns:
            if col in float_cols:
                cleaned[col] = 0.0
            elif col in NUMERIC_COLUMNS:
                cleaned[col] = 0
            else:
                cleaned[col] = ""

    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0)
    for col in float_cols:
        cleaned[col] = cleaned[col].astype(float)

    cleaned["publish_date"] = pd.to_datetime(cleaned["publish_date"], errors="coerce")

    # Recompute engagement_rate and ctr when impressions > 0 and values are missing/zero
    valid_imp = cleaned["impressions"] > 0
    zero_eng = cleaned["engagement_rate"] <= 0
    interactions = cleaned["likes"] + cleaned["comments"] + cleaned["shares"]
    cleaned.loc[valid_imp & zero_eng, "engagement_rate"] = (
        interactions[valid_imp & zero_eng] / cleaned.loc[valid_imp & zero_eng, "impressions"] * 100
    ).round(2)

    zero_ctr = cleaned["ctr"] <= 0
    cleaned.loc[valid_imp & zero_ctr, "ctr"] = (
        cleaned.loc[valid_imp & zero_ctr, "clicks"] / cleaned.loc[valid_imp & zero_ctr, "impressions"] * 100
    ).round(2)

    return cleaned


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    """Read a CSV file safely, returning None if missing or empty."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path).rename(columns=COLUMN_ALIASES)
    except pd.errors.EmptyDataError:
        return None


def load_content_data(
    sample_csv_path: str | Path,
    custom_csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load sample content CSV and optionally merge persistent user-added content."""
    frames: list[pd.DataFrame] = []
    sample_df = _safe_read_csv(Path(sample_csv_path))
    if sample_df is not None:
        frames.append(sample_df)

    if custom_csv_path is not None:
        custom_df = _safe_read_csv(Path(custom_csv_path))
        if custom_df is not None:
            frames.append(custom_df)

    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    if "content_id" in combined.columns:
        combined = combined.drop_duplicates(subset=["content_id"], keep="last")
    return _normalize_dataframe(combined)


def append_content_record(
    custom_csv_path: str | Path,
    record: dict[str, Any],
    existing_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Persist a new published content record to custom CSV and return normalized row."""
    path = Path(custom_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    impressions = max(int(record.get("impressions", 0) or 0), 0)
    clicks = max(int(record.get("clicks", 0) or 0), 0)
    likes = max(int(record.get("likes", 0) or 0), 0)
    comments = max(int(record.get("comments", 0) or 0), 0)
    shares = max(int(record.get("shares", 0) or 0), 0)
    conversions = max(int(record.get("conversions", 0) or 0), 0)

    engagement_rate = (
        round((likes + comments + shares) / impressions * 100, 2) if impressions > 0 else 0.0
    )
    ctr = round(clicks / impressions * 100, 2) if impressions > 0 else 0.0

    if not record.get("content_id"):
        next_num = 1
        if existing_df is not None and not existing_df.empty and "content_id" in existing_df.columns:
            nums = (
                existing_df["content_id"]
                .astype(str)
                .str.extract(r"(?:CM|TN)-(\d+)")[0]
                .dropna()
                .astype(int)
            )
            if not nums.empty:
                next_num = int(nums.max()) + 1
        content_id = f"TN-{next_num:03d}"
    else:
        content_id = str(record["content_id"])

    row = {
        "content_id": content_id,
        "brand_name": str(record.get("brand_name", "")).strip(),
        "publish_date": str(record.get("publish_date", "")).strip(),
        "title": str(record.get("title", "")).strip(),
        "channel": str(record.get("channel", "")).strip(),
        "content_format": str(record.get("content_format", "")).strip(),
        "topic": str(record.get("topic", "")).strip(),
        "category": str(record.get("category", "Educational")).strip(),
        "funnel_stage": str(record.get("funnel_stage", "")).strip(),
        "target_audience": str(record.get("target_audience", "")).strip(),
        "impressions": impressions,
        "clicks": clicks,
        "likes": likes,
        "comments": comments,
        "shares": shares,
        "conversions": conversions,
        "engagement_rate": engagement_rate,
        "ctr": ctr,
        "campaign_notes": str(record.get("campaign_notes", "")).strip(),
        "data_label": str(record.get("data_label", "User Entered")).strip(),
    }

    new_df = pd.DataFrame([row])
    if path.exists():
        existing_custom = pd.read_csv(path)
        combined = pd.concat([existing_custom, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(path, index=False)
    return row


def filter_by_brand(df: pd.DataFrame, brand_name: str | None) -> pd.DataFrame:
    """Filter content DataFrame for a specific brand (or all brands if None/'All')."""
    if df.empty or not brand_name or brand_name == "All Brands":
        return df.copy()
    return df[df["brand_name"].str.lower() == brand_name.lower()].copy()


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level marketing KPIs for the selected dataset."""
    if df.empty:
        return {
            "total_posts": 0,
            "total_impressions": 0,
            "total_clicks": 0,
            "total_conversions": 0,
            "avg_engagement_rate": 0.0,
            "avg_ctr": 0.0,
            "top_channel": "N/A",
            "top_format": "N/A",
            "top_topic": "N/A",
        }

    by_channel = df.groupby("channel")["engagement_rate"].mean()
    by_format = df.groupby("content_format")["engagement_rate"].mean()
    by_topic = df.groupby("topic")["conversions"].sum()

    return {
        "total_posts": int(len(df)),
        "total_impressions": int(df["impressions"].sum()),
        "total_clicks": int(df["clicks"].sum()),
        "total_conversions": int(df["conversions"].sum()),
        "avg_engagement_rate": round(float(df["engagement_rate"].mean()), 2),
        "avg_ctr": round(float(df["ctr"].mean()), 2),
        "top_channel": str(by_channel.idxmax()) if not by_channel.empty else "N/A",
        "top_format": str(by_format.idxmax()) if not by_format.empty else "N/A",
        "top_topic": str(by_topic.idxmax()) if not by_topic.empty else "N/A",
    }


def summarize_performance(df: pd.DataFrame) -> dict[str, Any]:
    """Produce grouped performance tables and top/bottom posts."""
    if df.empty:
        empty_df = pd.DataFrame()
        return {
            "by_channel": empty_df,
            "by_format": empty_df,
            "by_topic": empty_df,
            "by_funnel": empty_df,
            "top_posts": empty_df,
            "underperforming_posts": empty_df,
        }

    agg_spec = {
        "posts": ("content_id", "count"),
        "impressions": ("impressions", "sum"),
        "clicks": ("clicks", "sum"),
        "conversions": ("conversions", "sum"),
        "avg_engagement_rate": ("engagement_rate", "mean"),
        "avg_ctr": ("ctr", "mean"),
    }

    def _group(col: str) -> pd.DataFrame:
        grouped = df.groupby(col, as_index=False).agg(**agg_spec)
        grouped["avg_engagement_rate"] = grouped["avg_engagement_rate"].round(2)
        grouped["avg_ctr"] = grouped["avg_ctr"].round(2)
        return grouped.sort_values("avg_engagement_rate", ascending=False)

    sorted_posts = df.sort_values(["engagement_rate", "conversions"], ascending=[False, False])
    cols = [
        "content_id",
        "title",
        "channel",
        "content_format",
        "topic",
        "funnel_stage",
        "engagement_rate",
        "ctr",
        "conversions",
        "campaign_notes",
    ]

    return {
        "by_channel": _group("channel"),
        "by_format": _group("content_format"),
        "by_topic": _group("topic"),
        "by_funnel": _group("funnel_stage"),
        "top_posts": sorted_posts.head(3)[cols],
        "underperforming_posts": sorted_posts.tail(3).sort_values("engagement_rate")[cols],
    }


def analyze_content_gaps(df: pd.DataFrame) -> dict[str, Any]:
    """Identify missing channels, formats, funnel stages, and high-opportunity areas."""
    if df.empty:
        return {
            "missing_channels": list(EXPECTED_CHANNELS),
            "missing_formats": list(EXPECTED_FORMATS),
            "missing_funnel_stages": list(EXPECTED_FUNNEL_STAGES),
            "underrepresented_funnel_stages": [],
            "high_opportunity_areas": [],
            "topic_distribution": pd.DataFrame(),
            "funnel_format_matrix": pd.DataFrame(),
        }

    present_channels = set(df["channel"].dropna().unique())
    present_formats = set(df["content_format"].dropna().unique())
    present_funnels = set(df["funnel_stage"].dropna().unique())

    missing_channels = [c for c in EXPECTED_CHANNELS if c not in present_channels]
    missing_formats = [f for f in EXPECTED_FORMATS if f not in present_formats]
    missing_funnel_stages = [s for s in EXPECTED_FUNNEL_STAGES if s not in present_funnels]

    total = len(df)
    funnel_counts = df["funnel_stage"].value_counts()
    underrepresented_funnel_stages = [
        f"{stage} ({int(funnel_counts.get(stage, 0))}/{total} posts)"
        for stage in EXPECTED_FUNNEL_STAGES
        if stage in present_funnels and (funnel_counts.get(stage, 0) / total) < 0.15
    ]

    avg_eng = float(df["engagement_rate"].mean())
    high_opportunity_areas: list[str] = []

    channel_stats = df.groupby("channel").agg(
        posts=("content_id", "count"),
        avg_eng=("engagement_rate", "mean"),
        conversions=("conversions", "sum"),
    )
    for ch, row in channel_stats.iterrows():
        if row["avg_eng"] >= avg_eng and row["posts"] <= 2:
            high_opportunity_areas.append(
                f"Channel '{ch}' has {row['avg_eng']:.2f}% avg engagement (above {avg_eng:.2f}% baseline) with only {int(row['posts'])} post(s)."
            )

    format_stats = df.groupby("content_format").agg(
        posts=("content_id", "count"),
        avg_eng=("engagement_rate", "mean"),
        conversions=("conversions", "sum"),
    )
    for fmt, row in format_stats.iterrows():
        if row["avg_eng"] >= avg_eng and row["posts"] <= 2:
            high_opportunity_areas.append(
                f"Format '{fmt}' delivers {row['avg_eng']:.2f}% avg engagement with only {int(row['posts'])} post(s)."
            )

    topic_distribution = (
        df.groupby("topic", as_index=False)
        .agg(
            posts=("content_id", "count"),
            avg_engagement_rate=("engagement_rate", "mean"),
            conversions=("conversions", "sum"),
        )
        .sort_values("posts", ascending=False)
    )
    topic_distribution["avg_engagement_rate"] = topic_distribution["avg_engagement_rate"].round(2)

    funnel_format_matrix = pd.crosstab(df["funnel_stage"], df["content_format"])

    return {
        "missing_channels": missing_channels,
        "missing_formats": missing_formats,
        "missing_funnel_stages": missing_funnel_stages,
        "underrepresented_funnel_stages": underrepresented_funnel_stages,
        "high_opportunity_areas": high_opportunity_areas,
        "topic_distribution": topic_distribution,
        "funnel_format_matrix": funnel_format_matrix,
    }


def build_analytics_context_summary(df: pd.DataFrame) -> str:
    """Create a concise text summary of analytics for LLM prompts."""
    if df.empty:
        return "No historical campaign data available yet."

    kpis = compute_kpis(df)
    perf = summarize_performance(df)
    gaps = analyze_content_gaps(df)

    top_lines = []
    for _, row in perf["top_posts"].iterrows():
        top_lines.append(
            f"- {row['title']} ({row['channel']}, {row['content_format']}, {row['funnel_stage']}): "
            f"{row['engagement_rate']:.2f}% ER, {row['ctr']:.2f}% CTR, {int(row['conversions'])} conversions. Note: {row['campaign_notes']}"
        )

    low_lines = []
    for _, row in perf["underperforming_posts"].head(2).iterrows():
        low_lines.append(
            f"- {row['title']} ({row['channel']}, {row['content_format']}): "
            f"{row['engagement_rate']:.2f}% ER, {int(row['conversions'])} conversions. Note: {row['campaign_notes']}"
        )

    return (
        f"Campaign Metrics Summary ({kpis['total_posts']} posts):\n"
        f"- Total Impressions: {kpis['total_impressions']:,}, Conversions: {kpis['total_conversions']:,}\n"
        f"- Avg Engagement Rate: {kpis['avg_engagement_rate']}%, Avg CTR: {kpis['avg_ctr']}%\n"
        f"- Top Channel: {kpis['top_channel']} | Top Format: {kpis['top_format']} | Top Topic: {kpis['top_topic']}\n"
        f"- Missing Channels: {', '.join(gaps['missing_channels']) or 'None'}\n"
        f"- Missing Formats: {', '.join(gaps['missing_formats']) or 'None'}\n"
        f"- Missing Funnel Stages: {', '.join(gaps['missing_funnel_stages']) or 'None'}\n"
        f"Top Performing Content:\n" + "\n".join(top_lines) + "\n"
        f"Lower Performing Content:\n" + "\n".join(low_lines)
    )


SAAS_COLOR_SEQUENCE = ["#8B5CF6", "#3B82F6", "#06B6D4", "#A78BFA", "#60A5FA", "#38BDF8"]


def _apply_saas_chart_theme(fig: go.Figure) -> go.Figure:
    """Apply consistent dark-navy + purple/blue SaaS styling to Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 26, 46, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color="#E2E8F0", family="Inter, Segoe UI, sans-serif", size=12),
        title_font=dict(size=15, color="#F8FAFC"),
        margin=dict(l=20, r=20, t=50, b=24),
        hoverlabel=dict(bgcolor="#1E293B", font_color="#F8FAFC", bordercolor="#7C3AED"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    return fig


def plot_engagement_over_time(df: pd.DataFrame) -> go.Figure:
    """Line chart of engagement rate and conversions over publish dates."""
    if df.empty or df["publish_date"].isna().all():
        return _apply_saas_chart_theme(go.Figure())
    ordered = df.sort_values("publish_date")
    fig = px.line(
        ordered,
        x="publish_date",
        y="engagement_rate",
        color="channel",
        markers=True,
        color_discrete_sequence=SAAS_COLOR_SEQUENCE,
        hover_data=["title", "content_format", "conversions"],
        title="Engagement Trends Over Time",
        labels={"publish_date": "Publish Date", "engagement_rate": "Engagement Rate (%)"},
    )
    fig.update_traces(line=dict(width=2.5), marker=dict(size=7))
    fig.update_layout(legend_title="Platform")
    return _apply_saas_chart_theme(fig)


def plot_channel_performance(df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing average engagement rate and conversions by platform."""
    if df.empty:
        return _apply_saas_chart_theme(go.Figure())
    summary = summarize_performance(df)["by_channel"]
    fig = px.bar(
        summary,
        x="channel",
        y="avg_engagement_rate",
        color="conversions",
        text="avg_engagement_rate",
        title="Platform Performance (Avg ER & Conversions)",
        labels={
            "channel": "Platform",
            "avg_engagement_rate": "Avg Engagement Rate (%)",
            "conversions": "Conversions",
        },
        color_continuous_scale=["#3B82F6", "#7C3AED", "#A855F7"],
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    return _apply_saas_chart_theme(fig)


def plot_format_performance(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart comparing content performance by format."""
    if df.empty:
        return _apply_saas_chart_theme(go.Figure())
    summary = summarize_performance(df)["by_format"].sort_values("avg_engagement_rate", ascending=True)
    fig = px.bar(
        summary,
        x="avg_engagement_rate",
        y="content_format",
        orientation="h",
        color="avg_ctr",
        text="avg_engagement_rate",
        title="Content Performance by Format",
        labels={
            "content_format": "Content Format",
            "avg_engagement_rate": "Avg Engagement Rate (%)",
            "avg_ctr": "Avg CTR (%)",
        },
        color_continuous_scale=["#1D4ED8", "#3B82F6", "#8B5CF6"],
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    return _apply_saas_chart_theme(fig)


def plot_topic_performance(df: pd.DataFrame) -> go.Figure:
    """Bar chart ranking top performing topics by engagement rate and conversions."""
    if df.empty:
        return _apply_saas_chart_theme(go.Figure())
    summary = summarize_performance(df)["by_topic"].sort_values("avg_engagement_rate", ascending=True)
    fig = px.bar(
        summary,
        x="avg_engagement_rate",
        y="topic",
        orientation="h",
        color="conversions",
        text="avg_engagement_rate",
        title="Top Performing Topics",
        labels={
            "topic": "Topic",
            "avg_engagement_rate": "Avg Engagement Rate (%)",
            "conversions": "Conversions",
        },
        color_continuous_scale=["#2563EB", "#7C3AED", "#C084FC"],
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    return _apply_saas_chart_theme(fig)


def plot_funnel_coverage(df: pd.DataFrame) -> go.Figure:
    """Bar chart showing content distribution across marketing funnel stages."""
    if df.empty:
        return _apply_saas_chart_theme(go.Figure())
    counts = df["funnel_stage"].value_counts().reindex(EXPECTED_FUNNEL_STAGES, fill_value=0).reset_index()
    counts.columns = ["funnel_stage", "posts"]
    fig = px.bar(
        counts,
        x="funnel_stage",
        y="posts",
        text="posts",
        title="Funnel Stage Content Coverage",
        labels={"funnel_stage": "Funnel Stage", "posts": "Published Posts"},
        color="posts",
        color_continuous_scale=["#3B82F6", "#7C3AED"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return _apply_saas_chart_theme(fig)


def plot_topic_channel_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of average engagement rate by topic and platform."""
    if df.empty:
        return _apply_saas_chart_theme(go.Figure())
    pivot = df.pivot_table(
        index="topic",
        columns="channel",
        values="engagement_rate",
        aggfunc="mean",
        fill_value=0,
    ).round(2)
    fig = px.imshow(
        pivot,
        text_auto=True,
        aspect="auto",
        title="Engagement Rate (%) Heatmap: Topic vs. Platform",
        color_continuous_scale=["#0F172A", "#2563EB", "#7C3AED", "#C084FC"],
    )
    return _apply_saas_chart_theme(fig)
