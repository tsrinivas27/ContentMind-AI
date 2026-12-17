"""Unit tests for TechNova synthetic dataset, analytics, gap analysis, and persistence."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from analytics import (
    analyze_content_gaps,
    append_content_record,
    build_analytics_context_summary,
    compute_kpis,
    filter_by_brand,
    load_content_data,
    plot_channel_performance,
    plot_engagement_over_time,
    plot_format_performance,
    plot_funnel_coverage,
    plot_topic_channel_heatmap,
    plot_topic_performance,
    summarize_performance,
)

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_content.csv"


def test_load_technova_synthetic_dataset():
    df = load_content_data(SAMPLE_CSV)
    assert len(df) == 30
    assert set(df["brand_name"].unique()) == {"TechNova"}
    assert set(df["channel"].unique()) == {"LinkedIn", "Instagram", "YouTube"}
    assert (df["data_label"] == "Synthetic Demo Data").all()
    assert pd.api.types.is_datetime64_any_dtype(df["publish_date"])

    expected_topics = {
        "Python programming",
        "Artificial intelligence",
        "Cloud computing",
        "Cybersecurity",
        "Developer productivity",
        "Software testing",
        "DevOps",
        "API development",
    }
    assert expected_topics.issubset(set(df["topic"].unique()))

    # Verify engagement rate math for all 30 rows
    calc_er = ((df["likes"] + df["comments"] + df["shares"]) / df["impressions"] * 100).round(2)
    assert (df["engagement_rate"] == calc_er).all()


def test_technova_performance_patterns():
    df = load_content_data(SAMPLE_CSV)
    promo_er = df[df["category"] == "Promotional"]["engagement_rate"].mean()
    carousel_er = df[df["content_format"] == "Educational Carousel"]["engagement_rate"].mean()
    ai_video_er = df[(df["topic"] == "Artificial intelligence") & (df["content_format"] == "Tutorial Video")][
        "engagement_rate"
    ].mean()
    tips_er = df[df["category"] == "Programming Tips"]["engagement_rate"].mean()

    assert carousel_er > promo_er * 3
    assert ai_video_er > promo_er * 3
    assert tips_er > promo_er * 3


def test_filter_and_kpis():
    df = load_content_data(SAMPLE_CSV)
    tech_df = filter_by_brand(df, "TechNova")
    assert len(tech_df) == 30

    kpis = compute_kpis(tech_df)
    assert kpis["total_posts"] == 30
    assert kpis["total_impressions"] > 0
    assert kpis["total_views"] == kpis["total_impressions"]
    assert kpis["total_likes"] > 0
    assert kpis["best_content_title"] != "N/A"
    assert kpis["best_content_er"] > 0
    assert kpis["top_channel"] != "N/A"


def test_append_content_record_persists(tmp_path):
    custom_csv = tmp_path / "custom_content.csv"
    base_df = load_content_data(SAMPLE_CSV)

    saved = append_content_record(
        custom_csv,
        {
            "brand_name": "TechNova",
            "publish_date": "2026-12-01",
            "title": "New Python Benchmark Study",
            "channel": "LinkedIn",
            "content_format": "Educational Carousel",
            "topic": "Python programming",
            "category": "Educational",
            "funnel_stage": "Decision",
            "target_audience": "Software developers and IT professionals",
            "impressions": 10000,
            "clicks": 500,
            "likes": 300,
            "comments": 50,
            "shares": 50,
            "conversions": 25,
            "campaign_notes": "Strong developer engagement",
        },
        existing_df=base_df,
    )

    assert saved["content_id"] == "TN-031"
    assert saved["engagement_rate"] == 4.0
    assert saved["ctr"] == 5.0

    reloaded = load_content_data(SAMPLE_CSV, custom_csv)
    assert len(reloaded) == 31
    assert "TN-031" in set(reloaded["content_id"])


def test_gap_analysis_and_charts():
    df = filter_by_brand(load_content_data(SAMPLE_CSV), "TechNova")
    gaps = analyze_content_gaps(
        df,
        brand_profile={"content_pillars": ["Python programming", "Quantum Computing"]},
    )

    assert "Blog" in gaps["missing_channels"]
    assert "Quantum Computing" in gaps["unexplored_topics"]
    assert any(u["content_format"] == "Promotional Post" for u in gaps["underperforming_formats"])
    assert len(gaps["new_opportunities"]) >= 1
    assert not gaps["topic_distribution"].empty

    summary_text = build_analytics_context_summary(df)
    assert "Campaign Metrics Summary" in summary_text

    for fig in [
        plot_engagement_over_time(df),
        plot_channel_performance(df),
        plot_format_performance(df),
        plot_funnel_coverage(df),
        plot_topic_channel_heatmap(df),
        plot_topic_performance(df),
    ]:
        assert isinstance(fig, go.Figure)


def test_empty_dataframe_handling():
    empty_df = pd.DataFrame()
    kpis = compute_kpis(empty_df)
    assert kpis["total_posts"] == 0
    assert kpis["top_channel"] == "N/A"
    perf = summarize_performance(empty_df)
    assert perf["top_posts"].empty
    gaps = analyze_content_gaps(empty_df)
    assert len(gaps["missing_funnel_stages"]) == 4
    assert "No historical campaign data" in build_analytics_context_summary(empty_df)


def test_zero_impressions_and_missing_or_empty_csv(tmp_path):
    custom_csv = tmp_path / "custom.csv"
    row = append_content_record(
        custom_csv,
        {
            "brand_name": "TechNova",
            "publish_date": "2026-12-05",
            "title": "Zero Impressions Draft",
            "channel": "LinkedIn",
            "content_format": "Programming Tip",
            "topic": "Python programming",
            "impressions": 0,
            "clicks": 0,
            "likes": 0,
            "comments": 0,
            "shares": 0,
        },
    )
    assert row["engagement_rate"] == 0.0
    assert row["ctr"] == 0.0

    missing_df = load_content_data(tmp_path / "does_not_exist.csv")
    assert missing_df.empty

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    empty_loaded = load_content_data(empty_file)
    assert empty_loaded.empty
