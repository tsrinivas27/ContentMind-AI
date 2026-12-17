"""ContentMind AI - Remember. Learn. Create Better.

Modern SaaS Marketing Dashboard powered by Hindsight Cloud persistent memory
and the Groq LLM API.
"""

from __future__ import annotations

import html
import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agent import DEFAULT_GROQ_MODEL, SUPPORTED_GROQ_MODELS, ContentStrategyAgent
from analytics import (
    EXPECTED_CHANNELS,
    EXPECTED_FORMATS,
    EXPECTED_FUNNEL_STAGES,
    analyze_content_gaps,
    append_content_record,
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
from memory import (
    DEFAULT_HINDSIGHT_BASE_URL,
    HindsightMemoryManager,
    brand_to_bank_id,
    load_brand_profiles,
    save_brand_profile,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = BASE_DIR / "data" / "sample_content.csv"
CUSTOM_CSV_PATH = BASE_DIR / "data" / "custom_content.csv"
BRANDS_JSON_PATH = BASE_DIR / "data" / "local_brands.json"


def _brands_json_path() -> Path:
    override = os.getenv("CONTENTMIND_BRANDS_JSON", "").strip()
    return Path(override) if override else BRANDS_JSON_PATH


def _custom_csv_path() -> Path:
    override = os.getenv("CONTENTMIND_CUSTOM_CSV", "").strip()
    return Path(override) if override else CUSTOM_CSV_PATH


def _set_flash(level: str, message: str) -> None:
    """Persist a status banner across an immediate st.rerun()."""
    st.session_state["flash_message"] = {"level": level, "message": message}


def _render_flash() -> None:
    """Render and clear any pending flash notification."""
    flash = st.session_state.pop("flash_message", None)
    if not isinstance(flash, dict):
        return
    level = flash.get("level", "info")
    message = flash.get("message", "")
    if not message:
        return
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)

load_dotenv(BASE_DIR / ".env")

CAMPAIGN_GOAL_PRESETS = [
    "Generate Qualified Product Demos & Leads",
    "Increase Organic Engagement & Shares",
    "Build Top-of-Funnel Brand Awareness",
    "Educate & Nurture Consideration-Stage Buyers",
    "Drive Customer Retention & Product Adoption",
    "Custom Goal...",
]

st.set_page_config(
    page_title="ContentMind AI | Content Strategy Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAAS_CSS = """
<style>
    /* Base dark navy SaaS canvas */
    .stApp {
        background: radial-gradient(circle at 12% 8%, rgba(124, 58, 237, 0.14), transparent 36%),
                    radial-gradient(circle at 88% 12%, rgba(59, 130, 246, 0.14), transparent 36%),
                    #0B1120;
        color: #F8FAFC;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #0B1120 100%);
        border-right: 1px solid rgba(139, 92, 246, 0.18);
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Brand hero banner */
    .cm-hero {
        padding: 1.25rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.20) 0%, rgba(37, 99, 235, 0.18) 100%);
        border: 1px solid rgba(139, 92, 246, 0.30);
        box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
        margin-bottom: 1.35rem;
    }
    .cm-hero-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .cm-hero h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .cm-hero p {
        margin: 0.35rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.95rem;
    }

    /* SaaS KPI cards */
    .cm-kpi-card {
        background: linear-gradient(165deg, #131D35 0%, #0F172A 100%);
        border: 1px solid rgba(99, 102, 241, 0.24);
        border-radius: 14px;
        padding: 1rem 1.05rem;
        min-height: 148px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 6px 20px rgba(2, 6, 23, 0.35);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .cm-kpi-card:hover {
        border-color: rgba(139, 92, 246, 0.55);
    }
    .cm-kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.4rem;
    }
    .cm-kpi-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
        overflow-wrap: break-word;
    }
    .cm-kpi-sub {
        margin-top: 0.35rem;
        font-size: 0.80rem;
        color: #A78BFA;
    }

    /* General rounded SaaS surface card */
    .cm-card {
        background: #111A2E;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 16px rgba(2, 6, 23, 0.30);
    }
    .cm-card h4 {
        margin: 0 0 0.5rem 0;
        color: #F8FAFC;
        font-size: 1.04rem;
    }

    /* Strategy recommendation card */
    .cm-idea-card {
        background: linear-gradient(180deg, #131D35 0%, #0F172A 100%);
        border: 1px solid rgba(139, 92, 246, 0.30);
        border-left: 4px solid #8B5CF6;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 22px rgba(2, 6, 23, 0.38);
    }
    .cm-idea-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.55rem 0;
    }
    .cm-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.75rem;
    }
    .cm-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .cm-pill-purple {
        background: rgba(124, 58, 237, 0.22);
        color: #DDD6FE;
        border: 1px solid rgba(139, 92, 246, 0.45);
    }
    .cm-pill-blue {
        background: rgba(59, 130, 246, 0.20);
        color: #BFDBFE;
        border: 1px solid rgba(96, 165, 250, 0.45);
    }
    .cm-pill-green {
        background: rgba(16, 185, 129, 0.18);
        color: #A7F3D0;
        border: 1px solid rgba(52, 211, 153, 0.40);
    }
    .cm-pill-amber {
        background: rgba(245, 158, 11, 0.18);
        color: #FDE68A;
        border: 1px solid rgba(251, 191, 36, 0.40);
    }
    .cm-pill-red {
        background: rgba(239, 68, 68, 0.18);
        color: #FECACA;
        border: 1px solid rgba(248, 113, 113, 0.40);
    }

    .cm-field-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #93C5FD;
        margin-top: 0.55rem;
        margin-bottom: 0.15rem;
    }
    .cm-field-body {
        font-size: 0.93rem;
        color: #E2E8F0;
        line-height: 1.5;
    }
    .cm-evidence-box {
        margin-top: 0.65rem;
        padding: 0.65rem 0.85rem;
        border-radius: 10px;
        background: rgba(59, 130, 246, 0.10);
        border: 1px solid rgba(96, 165, 250, 0.25);
        font-size: 0.88rem;
        color: #DBEAFE;
    }

    /* Buttons */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7C3AED 0%, #3B82F6 100%);
        border: none;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 10px;
    }
    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 10px;
    }
</style>
"""


def _esc(value: Any) -> str:
    """HTML-escape text for safe rendering inside custom SaaS cards."""
    return html.escape(str(value or ""))


def _render_html(markup: str, target: Any = None) -> None:
    """Render HTML via st.markdown without CommonMark indented-code-block artifacts."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    (target or st).markdown(cleaned, unsafe_allow_html=True)


def _get_secret(key: str, default: str = "") -> str:
    """Read a setting from environment variables or Streamlit Cloud st.secrets."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key, "")
        return str(secret_val).strip() if secret_val else default
    except Exception:
        return default


def get_runtime_credentials() -> dict[str, str]:
    """Retrieve API credentials from session overrides, env vars, or Streamlit secrets."""
    return {
        "hindsight_api_key": st.session_state.get("override_hindsight_key")
        or _get_secret("HINDSIGHT_API_KEY"),
        "hindsight_base_url": st.session_state.get("override_hindsight_url")
        or _get_secret("HINDSIGHT_BASE_URL", DEFAULT_HINDSIGHT_BASE_URL),
        "groq_api_key": st.session_state.get("override_groq_key")
        or _get_secret("GROQ_API_KEY"),
        "groq_model": st.session_state.get("override_groq_model")
        or _get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL),
    }


def build_services() -> tuple[HindsightMemoryManager, ContentStrategyAgent]:
    """Construct memory manager and strategy agent from current credentials."""
    creds = get_runtime_credentials()
    memory = HindsightMemoryManager(
        api_key=creds["hindsight_api_key"],
        base_url=creds["hindsight_base_url"],
    )
    agent = ContentStrategyAgent(
        groq_api_key=creds["groq_api_key"],
        model=creds["groq_model"],
        memory_manager=memory,
    )
    return memory, agent


def get_hindsight_status_summary(memory: HindsightMemoryManager) -> dict[str, str]:
    """Return honest, non-fabricated Hindsight status for Dashboard & Memory Explorer."""
    if not memory.is_configured():
        return {
            "label": "Missing Key",
            "sub": "Add key in Settings or Secrets",
            "pill_class": "cm-pill-amber",
        }
    tested = st.session_state.get("hindsight_connection_status")
    if isinstance(tested, dict):
        if tested.get("ok"):
            return {
                "label": f"Connected v{tested.get('api_version', '')}".strip(),
                "sub": "Live Hindsight Cloud verified",
                "pill_class": "cm-pill-green",
            }
        return {
            "label": "Connection Error",
            "sub": str(tested.get("error", "Verification failed"))[:55],
            "pill_class": "cm-pill-red",
        }
    return {
        "label": "Key Configured",
        "sub": "Click Test Connection in Settings",
        "pill_class": "cm-pill-blue",
    }


def render_sidebar(
    profiles: dict[str, dict[str, Any]],
    memory: HindsightMemoryManager,
    agent: ContentStrategyAgent,
) -> tuple[str, str]:
    """Render professional SaaS sidebar navigation and brand context."""
    _render_html(
        """
        <div style="padding: 0.25rem 0 0.75rem 0;">
            <div style="font-size: 1.25rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em;">
                🧠 ContentMind AI
            </div>
            <div style="font-size: 0.80rem; color: #A78BFA; margin-top: 0.15rem;">
                Remember. Learn. Create Better.
            </div>
        </div>
        """,
        target=st.sidebar,
    )

    brand_names = list(profiles.keys())
    default_idx = 0
    if "selected_brand" in st.session_state and st.session_state["selected_brand"] in brand_names:
        default_idx = brand_names.index(st.session_state["selected_brand"])

    selected_brand = st.sidebar.selectbox(
        "Workspace Brand",
        options=brand_names,
        index=default_idx,
    )
    st.session_state["selected_brand"] = selected_brand
    st.sidebar.caption(f"Bank ID: `{brand_to_bank_id(selected_brand)}`")

    st.sidebar.divider()
    nav_pages = [
        "Dashboard",
        "Brand Profile",
        "Content History",
        "Performance Analytics",
        "Generate Strategy",
        "Memory Comparison",
        "Content Gap Analysis",
        "Memory Explorer",
        "Feedback",
        "Settings",
    ]
    page = st.sidebar.radio("Navigation", nav_pages, label_visibility="collapsed")

    st.sidebar.divider()
    h_status = get_hindsight_status_summary(memory)
    g_pill = "cm-pill-green" if agent.is_configured() else "cm-pill-amber"
    g_label = "Configured" if agent.is_configured() else "Missing Key"
    _render_html(
        f"""
        <div class="cm-card" style="padding: 0.8rem 0.9rem;">
            <div class="cm-kpi-label" style="margin-bottom: 0.45rem;">Integrations</div>
            <div style="margin-bottom: 0.45rem;">
                <span style="font-size:0.82rem; color:#CBD5E1;">Hindsight:</span>
                <span class="cm-pill {h_status['pill_class']}">{_esc(h_status['label'])}</span>
            </div>
            <div>
                <span style="font-size:0.82rem; color:#CBD5E1;">Groq LLM:</span>
                <span class="cm-pill {g_pill}">{_esc(g_label)}</span>
            </div>
        </div>
        """,
        target=st.sidebar,
    )

    return selected_brand, page


def render_header(brand_name: str, subtitle: str, badge_text: str = "") -> None:
    """Render SaaS gradient page header."""
    badge_html = (
        f'<span class="cm-pill cm-pill-purple">{_esc(badge_text)}</span>'
        if badge_text
        else f'<span class="cm-pill cm-pill-blue">Bank: {_esc(brand_to_bank_id(brand_name))}</span>'
    )
    _render_html(
        f"""
        <div class="cm-hero">
            <div class="cm-hero-top">
                <div>
                    <h1>{_esc(brand_name)}</h1>
                    <p>{_esc(subtitle)}</p>
                </div>
                <div>{badge_html}</div>
            </div>
        </div>
        """
    )


def _render_kpi_card(col, label: str, value: str, sub: str) -> None:
    _render_html(
        f"""
        <div class="cm-kpi-card">
            <div class="cm-kpi-label">{_esc(label)}</div>
            <div class="cm-kpi-value">{_esc(value)}</div>
            <div class="cm-kpi-sub">{_esc(sub)}</div>
        </div>
        """,
        target=col,
    )


def render_dashboard(
    brand_name: str,
    profile: dict[str, Any],
    brand_df: pd.DataFrame,
    memory: HindsightMemoryManager,
) -> None:
    """Render SaaS Executive Dashboard with 5 KPI cards and 4 core charts."""
    render_header(
        brand_name,
        "Remember. Learn. Create Better. · Marketing intelligence and persistent Hindsight memory.",
    )
    kpis = compute_kpis(brand_df)
    h_status = get_hindsight_status_summary(memory)

    c1, c2, c3, c4, c5 = st.columns(5)
    _render_kpi_card(
        c1,
        "Total Published Content",
        f"{kpis['total_posts']}",
        f"{kpis['total_conversions']:,} total conversions",
    )
    _render_kpi_card(
        c2,
        "Total Views & Likes",
        f"{kpis['total_views']:,} views",
        f"{kpis['total_likes']:,} likes · {kpis['avg_ctr']}% CTR",
    )
    _render_kpi_card(
        c3,
        "Average Engagement Rate",
        f"{kpis['avg_engagement_rate']}%",
        f"Top platform: {kpis['top_channel']} · {kpis['top_format']}",
    )
    best_title = kpis.get("best_content_title", "N/A")
    short_best = (best_title[:22] + "...") if len(best_title) > 25 else best_title
    _render_kpi_card(
        c4,
        "Best-Performing Content",
        short_best,
        f"{kpis.get('best_content_er', 0.0)}% ER · {kpis.get('best_content_channel', 'N/A')}",
    )
    _render_kpi_card(
        c5,
        "Hindsight Memory Status",
        h_status["label"],
        h_status["sub"],
    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    action_col1, action_col2, action_col3 = st.columns([2.4, 1.1, 1.1])
    with action_col1:
        is_synthetic = (
            not brand_df.empty
            and "data_label" in brand_df.columns
            and (brand_df["data_label"] == "Synthetic Demo Data").any()
        )
        synth_badge = (
            '<span class="cm-pill cm-pill-amber">Synthetic Demo Data (Labeled)</span>'
            if is_synthetic
            else ""
        )
        _render_html(
            f"""
            <div class="cm-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <h4 style="margin:0;">Brand Strategy Focus</h4>
                    {synth_badge}
                </div>
                <div style="color:#CBD5E1; font-size:0.92rem; margin-top:0.45rem;">
                    <strong>Goal:</strong> {_esc(profile.get('primary_goal', 'Not set'))}<br>
                    <strong>Target Audience:</strong> {_esc(profile.get('target_audience', 'Not set'))}
                </div>
            </div>
            """
        )
    with action_col2:
        if st.button("Load Demo Data", type="primary", width="stretch", help="Import synthetic sample records into Hindsight without duplicates"):
            if not memory.is_configured():
                st.error("Configure HINDSIGHT_API_KEY in Settings or .env first.")
            else:
                demo_df = brand_df[brand_df["data_label"] == "Synthetic Demo Data"] if "data_label" in brand_df.columns else brand_df
                with st.spinner("Importing synthetic demo data to Hindsight (deduplicating by Content ID)..."):
                    res = memory.load_demo_data_to_hindsight(brand_name, profile, demo_df)
                if res.get("ok"):
                    st.session_state["hindsight_connection_status"] = {"ok": True, "api_version": "Cloud"}
                    st.success(
                        f"Demo load complete in `{res.get('bank_id')}`: "
                        f"**{res.get('imported_count', 0)}** imported, "
                        f"**{res.get('skipped_duplicates', 0)}** existing skipped (0 duplicates)."
                    )
                else:
                    st.error(res.get("error", "Demo data load failed."))
    with action_col3:
        if st.button("Sync Brand & History", width="stretch"):
            if not memory.is_configured():
                st.error("Configure HINDSIGHT_API_KEY in Settings or .env first.")
            else:
                with st.spinner("Syncing brand profile, campaign history, and performance..."):
                    p_res = memory.retain_brand_profile(profile)
                    h_res = memory.sync_content_history(brand_name, brand_df)
                    perf_res = memory.retain_campaign_performance(brand_name, brand_df)
                if p_res.get("ok") and h_res.get("ok") and perf_res.get("ok"):
                    st.session_state["hindsight_connection_status"] = {"ok": True, "api_version": "Cloud"}
                    st.success(
                        f"Synced profile, {h_res.get('items_count', 0)} post(s), and performance to `{p_res.get('bank_id')}`."
                    )
                else:
                    st.error(
                        p_res.get("error")
                        or h_res.get("error")
                        or perf_res.get("error")
                        or "Sync failed."
                    )

    if brand_df.empty:
        st.info("No published content yet for this brand. Add content in Content History.")
    else:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(
                plot_engagement_over_time(brand_df),
                width="stretch",
                alt=f"{brand_name} engagement rate trends over time across platforms",
            )
        with r1c2:
            st.plotly_chart(
                plot_channel_performance(brand_df),
                width="stretch",
                alt=f"{brand_name} average engagement rate and conversions by platform",
            )

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.plotly_chart(
                plot_format_performance(brand_df),
                width="stretch",
                alt=f"{brand_name} average engagement rate and CTR by content format",
            )
        with r2c2:
            st.plotly_chart(
                plot_topic_performance(brand_df),
                width="stretch",
                alt=f"{brand_name} top performing content topics ranked by engagement rate",
            )

    st.markdown("### Recent Published Campaigns")
    if not brand_df.empty:
        recent = brand_df.sort_values("publish_date", ascending=False).head(8).copy()
        recent["publish_date"] = recent["publish_date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            recent[
                [
                    "content_id",
                    "publish_date",
                    "title",
                    "topic",
                    "category",
                    "channel",
                    "content_format",
                    "engagement_rate",
                    "data_label",
                ]
            ],
            hide_index=True,
            width="stretch",
            alt=f"Recent published campaigns for {brand_name} with engagement rates",
        )


def render_brand_profile(
    brand_name: str,
    profile: dict[str, Any],
    memory: HindsightMemoryManager,
) -> None:
    """Render Brand Profile management and isolated brand bank creation."""
    render_header(brand_name, "Manage brand voice, audience preferences, and isolated Hindsight memory bank.")

    col_edit, col_new = st.columns([2, 1])

    with col_edit:
        st.markdown("### Edit Active Brand Profile")
        with st.form("edit_brand_form"):
            industry = st.text_input("Industry", value=profile.get("industry", ""))
            target_audience = st.text_area(
                "Target Audience", value=profile.get("target_audience", ""), height=85
            )
            brand_voice = st.text_area(
                "Brand Voice & Messaging Style", value=profile.get("brand_voice", ""), height=85
            )
            tone = st.text_input("Tone", value=profile.get("tone", ""))
            pillars_raw = st.text_input(
                "Content Pillars (comma-separated)",
                value=", ".join(profile.get("content_pillars", [])),
            )
            channels_selected = st.multiselect(
                "Preferred Platforms",
                options=EXPECTED_CHANNELS,
                default=[c for c in profile.get("preferred_channels", []) if c in EXPECTED_CHANNELS],
            )
            avoid_guidelines = st.text_area(
                "Guardrails / What to Avoid", value=profile.get("avoid_guidelines", ""), height=75
            )
            primary_goal = st.text_input("Primary Goal", value=profile.get("primary_goal", ""))

            if st.form_submit_button("Save Brand Profile & Sync to Hindsight", type="primary"):
                updated = {
                    "brand_name": brand_name,
                    "industry": industry.strip(),
                    "target_audience": target_audience.strip(),
                    "brand_voice": brand_voice.strip(),
                    "tone": tone.strip(),
                    "content_pillars": [p.strip() for p in pillars_raw.split(",") if p.strip()],
                    "preferred_channels": channels_selected,
                    "avoid_guidelines": avoid_guidelines.strip(),
                    "primary_goal": primary_goal.strip(),
                }
                save_brand_profile(_brands_json_path(), updated)
                if memory.is_configured():
                    res = memory.retain_brand_profile(updated)
                    if res.get("ok"):
                        _set_flash("success", f"Saved locally and retained in Hindsight bank `{res.get('bank_id')}`.")
                    else:
                        _set_flash("warning", f"Saved locally, but Hindsight sync failed: {res.get('error')}")
                else:
                    _set_flash("success", "Saved locally! Configure HINDSIGHT_API_KEY in Settings to sync to Hindsight Cloud.")
                st.rerun()

    with col_new:
        st.markdown("### Create New Brand")
        st.caption("Each brand receives an isolated Hindsight memory bank.")
        with st.form("new_brand_form"):
            new_name = st.text_input("New Brand Name", placeholder="e.g., Acme Robotics")
            new_industry = st.text_input("Industry", placeholder="e.g., Industrial AI")
            new_audience = st.text_area("Target Audience", placeholder="Plant managers & robotics leads", height=70)
            new_voice = st.text_area("Brand Voice", placeholder="Practical, data-backed, transparent", height=70)
            new_goal = st.text_input("Primary Goal", placeholder="Book qualified enterprise pilots")
            if st.form_submit_button("Create Brand & Memory Bank"):
                if not new_name.strip():
                    st.error("Please enter a brand name.")
                else:
                    new_profile = {
                        "brand_name": new_name.strip(),
                        "industry": new_industry.strip(),
                        "target_audience": new_audience.strip(),
                        "brand_voice": new_voice.strip(),
                        "tone": "Clear and authoritative",
                        "content_pillars": [],
                        "preferred_channels": ["LinkedIn", "Blog"],
                        "avoid_guidelines": "",
                        "primary_goal": new_goal.strip(),
                    }
                    save_brand_profile(_brands_json_path(), new_profile)
                    st.session_state["selected_brand"] = new_name.strip()
                    if memory.is_configured():
                        res = memory.retain_brand_profile(new_profile)
                        if res.get("ok"):
                            _set_flash("success", f"Created `{new_name}` with bank `{res.get('bank_id')}`.")
                        else:
                            _set_flash("warning", f"Created locally; Hindsight sync error: {res.get('error')}")
                    else:
                        _set_flash("success", f"Created brand `{new_name}` locally!")
                    st.rerun()


def render_content_history(
    brand_name: str,
    full_df: pd.DataFrame,
    brand_df: pd.DataFrame,
    memory: HindsightMemoryManager,
) -> None:
    """Render Content History browser and new campaign logger."""
    render_header(brand_name, "Browse published content (synthetic demo data clearly labeled) and log campaigns.")

    if not brand_df.empty and "data_label" in brand_df.columns and (brand_df["data_label"] == "Synthetic Demo Data").any():
        st.info("Note: Records labeled `Synthetic Demo Data` in `data/sample_content.csv` are synthetic sample records for demonstration.")

    f1, f2, f3, f4 = st.columns(4)
    ch_filter = f1.multiselect("Platform", options=sorted(brand_df["channel"].dropna().unique()) if not brand_df.empty else [])
    fmt_filter = f2.multiselect("Format", options=sorted(brand_df["content_format"].dropna().unique()) if not brand_df.empty else [])
    cat_filter = f3.multiselect("Category", options=sorted(brand_df["category"].dropna().unique()) if not brand_df.empty else [])
    search_text = f4.text_input("Search Title / Feedback", placeholder="e.g., carousel or Python")

    filtered = brand_df.copy()
    if not filtered.empty:
        if ch_filter:
            filtered = filtered[filtered["channel"].isin(ch_filter)]
        if fmt_filter:
            filtered = filtered[filtered["content_format"].isin(fmt_filter)]
        if cat_filter:
            filtered = filtered[filtered["category"].isin(cat_filter)]
        if search_text.strip():
            mask = filtered["title"].str.contains(search_text, case=False, na=False, regex=False) | filtered[
                "campaign_notes"
            ].str.contains(search_text, case=False, na=False, regex=False)
            filtered = filtered[mask]

        display_df = filtered.sort_values("publish_date", ascending=False).copy()
        display_df["publish_date"] = display_df["publish_date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch",
            alt=f"Filtered published content history for {brand_name}",
        )
    else:
        st.info("No published content logged for this brand yet.")

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Load Demo Data into Hindsight (No Duplicates)", type="primary", width="stretch", key="history_load_demo"):
            if not memory.is_configured():
                st.error("HINDSIGHT_API_KEY is required.")
            else:
                demo_df = brand_df[brand_df["data_label"] == "Synthetic Demo Data"] if "data_label" in brand_df.columns else brand_df
                if demo_df.empty:
                    st.warning("No synthetic demo records found for this brand.")
                else:
                    profiles = load_brand_profiles(_brands_json_path())
                    with st.spinner("Importing synthetic demo records without creating duplicates..."):
                        res = memory.load_demo_data_to_hindsight(brand_name, profiles[brand_name], demo_df)
                    if res.get("ok"):
                        st.success(
                            f"Imported **{res.get('imported_count', 0)}** new demo record(s) into `{res.get('bank_id')}`; "
                            f"skipped **{res.get('skipped_duplicates', 0)}** existing record(s)."
                        )
                    else:
                        st.error(res.get("error", "Demo import failed."))
    with btn_col2:
        if st.button("Batch Retain All History & Performance", width="stretch"):
            if not memory.is_configured():
                st.error("HINDSIGHT_API_KEY is required.")
            elif brand_df.empty:
                st.warning("No records to sync.")
            else:
                with st.spinner("Retaining campaign history and performance summary..."):
                    res = memory.sync_content_history(brand_name, brand_df)
                    perf_res = memory.retain_campaign_performance(brand_name, brand_df)
                if res.get("ok") and perf_res.get("ok"):
                    st.success(
                        f"Retained {res.get('items_count', 0)} records and performance summary into `{res.get('bank_id')}`."
                    )
                else:
                    st.error(res.get("error") or perf_res.get("error") or "Batch retain failed.")

    st.divider()
    st.markdown("### Log New Published Content")
    with st.form("add_content_form"):
        r1c1, r1c2, r1c3 = st.columns([2, 1, 1])
        title = r1c1.text_input("Content Title", placeholder="e.g., How Acme Reduced Inference Cost by 38%")
        pub_date = r1c2.date_input("Publish Date", value=date.today())
        channel = r1c3.selectbox("Platform", options=EXPECTED_CHANNELS)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        content_format = r2c1.selectbox("Format", options=EXPECTED_FORMATS)
        topic = r2c2.text_input("Topic", value="Python programming")
        category = r2c3.selectbox(
            "Category",
            options=["Educational", "Tutorial", "Programming Tips", "Industry Insight", "Promotional"],
        )
        funnel_stage = r2c4.selectbox("Funnel Stage", options=EXPECTED_FUNNEL_STAGES)
        audience = st.text_input("Target Audience", value="Software developers and IT professionals")

        r3c1, r3c2, r3c3, r3c4, r3c5, r3c6 = st.columns(6)
        impressions = r3c1.number_input("Impressions", min_value=0, value=10000, step=500)
        clicks = r3c2.number_input("Clicks", min_value=0, value=500, step=25)
        likes = r3c3.number_input("Likes", min_value=0, value=320, step=10)
        comments = r3c4.number_input("Comments", min_value=0, value=45, step=5)
        shares = r3c5.number_input("Shares", min_value=0, value=75, step=5)
        conversions = r3c6.number_input("Conversions", min_value=0, value=20, step=1)

        notes = st.text_area(
            "Campaign Outcome & Learnings",
            placeholder="What worked, what didn't, and how did the audience respond?",
        )
        retain_now = st.checkbox("Retain to Hindsight Cloud immediately", value=True)
        if st.form_submit_button("Save Content Record", type="primary"):
            if not title.strip():
                st.error("Please enter a content title.")
            else:
                saved_row = append_content_record(
                    _custom_csv_path(),
                    {
                        "brand_name": brand_name,
                        "publish_date": pub_date.strftime("%Y-%m-%d"),
                        "title": title.strip(),
                        "channel": channel,
                        "content_format": content_format,
                        "topic": topic.strip(),
                        "category": category,
                        "funnel_stage": funnel_stage,
                        "target_audience": audience.strip(),
                        "impressions": impressions,
                        "clicks": clicks,
                        "likes": likes,
                        "comments": comments,
                        "shares": shares,
                        "conversions": conversions,
                        "campaign_notes": notes.strip(),
                    },
                    existing_df=full_df,
                )
                if retain_now and memory.is_configured():
                    m_res = memory.retain_content_item(brand_name, saved_row)
                    updated_brand_df = filter_by_brand(
                        load_content_data(SAMPLE_CSV_PATH, _custom_csv_path()), brand_name
                    )
                    memory.retain_campaign_performance(brand_name, updated_brand_df)
                    if m_res.get("ok"):
                        _set_flash(
                            "success",
                            f"Saved `{saved_row['content_id']}` and retained into Hindsight `{m_res.get('bank_id')}`!",
                        )
                    else:
                        _set_flash("warning", f"Saved locally, but Hindsight retain failed: {m_res.get('error')}")
                else:
                    _set_flash("success", f"Saved `{saved_row['content_id']}` locally!")
                st.rerun()


def render_performance_analytics(brand_name: str, brand_df: pd.DataFrame) -> None:
    """Render Interactive Performance Analytics."""
    render_header(brand_name, "Interactive performance breakdown across formats, trends, topics, and platforms.")

    if brand_df.empty:
        st.info("No campaign data available for this brand yet.")
        return

    perf = summarize_performance(brand_df)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_format_performance(brand_df),
            width="stretch",
            alt=f"{brand_name} performance by content format",
        )
    with c2:
        st.plotly_chart(
            plot_engagement_over_time(brand_df),
            width="stretch",
            alt=f"{brand_name} engagement rate over time by platform",
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            plot_topic_performance(brand_df),
            width="stretch",
            alt=f"{brand_name} top performing topics by engagement rate and conversions",
        )
    with c4:
        st.plotly_chart(
            plot_channel_performance(brand_df),
            width="stretch",
            alt=f"{brand_name} platform comparison of engagement rate and conversions",
        )

    st.plotly_chart(
        plot_topic_channel_heatmap(brand_df),
        width="stretch",
        alt=f"{brand_name} topic versus platform engagement rate heatmap",
    )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("### Top Performing Content")
        st.dataframe(
            perf["top_posts"],
            hide_index=True,
            width="stretch",
            alt=f"Top performing posts for {brand_name}",
        )
    with t2:
        st.markdown("### Underperforming Content")
        st.dataframe(
            perf["underperforming_posts"],
            hide_index=True,
            width="stretch",
            alt=f"Underperforming posts for {brand_name}",
        )


def _render_strategy_result(result: dict[str, Any], show_memory_evidence: bool = True) -> None:
    """Render structured AI strategy recommendations or fallback markdown."""
    if not result.get("ok"):
        st.error(result.get("error", "Strategy generation failed."))
        return

    mode_pill = (
        '<span class="cm-pill cm-pill-green">Memory ON (Hindsight + Groq)</span>'
        if result.get("use_memory")
        else '<span class="cm-pill cm-pill-amber">Memory OFF (Stateless Groq)</span>'
    )
    st.markdown(
        f"{mode_pill} &nbsp; <span class='cm-pill cm-pill-blue'>Model: {_esc(result.get('model', ''))}</span>",
        unsafe_allow_html=True,
    )

    if result.get("use_memory") and result.get("memory_context", {}).get("error"):
        st.warning(f"Hindsight notice: {result['memory_context']['error']}")

    structured = result.get("structured")
    if structured and structured.get("ideas"):
        if structured.get("strategy_summary"):
            st.markdown(
                f"""
                <div class="cm-card" style="margin-top: 0.75rem;">
                    <h4>Strategic Direction</h4>
                    <div class="cm-field-body">{_esc(structured['strategy_summary'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for idx, idea in enumerate(structured["ideas"], start=1):
            st.markdown(
                f"""
                <div class="cm-idea-card">
                    <div class="cm-idea-title">{idx}. {_esc(idea.get('suggested_topic', 'Content Idea'))}</div>
                    <div class="cm-pill-row">
                        <span class="cm-pill cm-pill-blue">Platform: {_esc(idea.get('platform', ''))}</span>
                        <span class="cm-pill cm-pill-purple">Format: {_esc(idea.get('content_format', ''))}</span>
                    </div>
                    <div class="cm-field-label">Suggested Hook</div>
                    <div class="cm-field-body">"{_esc(idea.get('suggested_hook', ''))}"</div>
                    <div class="cm-field-label">Reason for Recommendation</div>
                    <div class="cm-field-body">{_esc(idea.get('reason', ''))}</div>
                    <div class="cm-evidence-box">
                        <strong>Relevant Historical Evidence:</strong> {_esc(idea.get('historical_evidence', ''))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if structured.get("recommended_formats"):
            with st.expander("Recommended High-Performing Formats", expanded=True):
                for fmt_item in structured["recommended_formats"]:
                    st.markdown(f"- {fmt_item}")

        seven_day_plan = structured.get("seven_day_plan") or []
        if seven_day_plan:
            st.markdown("### Seven-Day Content Plan")
            plan_df = pd.DataFrame(seven_day_plan)
            display_cols = [c for c in ["day", "platform", "content_format", "topic", "title", "funnel_stage", "hook"] if c in plan_df.columns]
            st.dataframe(
                plan_df[display_cols],
                hide_index=True,
                width="stretch",
                alt="Seven-day AI content strategy schedule across platforms and formats",
            )
            with st.expander("View 7-Day Hooks & Rationale", expanded=False):
                for day_item in seven_day_plan:
                    st.markdown(
                        f"**{day_item.get('day', '')} — {day_item.get('title', '')}** "
                        f"(`{day_item.get('platform', '')}` · `{day_item.get('content_format', '')}` · `{day_item.get('funnel_stage', '')}`)\n"
                        f"- *Hook:* {day_item.get('hook', '')}\n"
                        f"- *Rationale:* {day_item.get('rationale', '')}"
                    )

        if structured.get("repetition_guardrails"):
            with st.expander("Repetition Avoidance Guardrails", expanded=False):
                for item in structured["repetition_guardrails"]:
                    st.markdown(f"- {item}")

        if structured.get("guardrails"):
            with st.expander("Brand Guardrails & Success Metrics", expanded=True):
                for item in structured["guardrails"]:
                    st.markdown(f"- {item}")
    else:
        st.markdown(result.get("content", ""))

    if show_memory_evidence and result.get("use_memory"):
        mem_ctx = result.get("memory_context", {})
        with st.expander("Inspect Retrieved Hindsight Reflection & Recalled Memories", expanded=False):
            st.markdown("**Hindsight Reflection (`reflect`):**")
            st.write(mem_ctx.get("reflection_text") or "No reflection returned.")
            st.markdown("**Recalled Memories (`recall`):**")
            recalled = mem_ctx.get("recalled_memories", [])
            if not recalled:
                st.info("No memories recalled yet. Sync Brand Profile & Content History first.")
            for item in recalled:
                st.markdown(f"- **[{item.get('type', 'fact')}]** {item.get('text', '')}")


def clear_temporary_ui_state() -> None:
    """Clear temporary UI outputs without deleting persistent Hindsight memory."""
    temp_keys = [
        "last_comparison",
        "last_strategy_result",
        "last_strategy_meta",
        "last_gap_result",
        "explorer_list_result",
        "explorer_recall_result",
        "explorer_reflect_result",
        "explorer_influence_preview_res",
        "persistence_check_result",
        "comparison_feedback_status",
        "new_session_notice",
    ]
    for key in temp_keys:
        st.session_state.pop(key, None)
    st.session_state["session_counter"] = st.session_state.get("session_counter", 1) + 1


def _render_memory_comparison_workspace(
    brand_name: str,
    profile: dict[str, Any],
    brand_df: pd.DataFrame,
    agent: ContentStrategyAgent,
    memory: HindsightMemoryManager,
    key_prefix: str = "cmp",
) -> None:
    """Render the side-by-side Memory Comparison workspace, persistence check, and feedback loop."""
    top_c1, top_c2, top_c3 = st.columns([2.2, 1, 1.3])
    with top_c1:
        session_num = st.session_state.get("session_counter", 1)
        st.markdown(
            f"""
            <div class="cm-card" style="padding: 0.75rem 1rem;">
                <span class="cm-pill cm-pill-purple">UI Session #{session_num}</span>
                &nbsp; <span class="cm-pill cm-pill-blue">Model: {_esc(agent.model)}</span>
                &nbsp; <span class="cm-pill cm-pill-green">Bank: {_esc(brand_to_bank_id(brand_name))}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_c2:
        if st.button("New Session", key=f"{key_prefix}_new_session", width="stretch", help="Clears temporary UI state while keeping persistent Hindsight memory intact"):
            clear_temporary_ui_state()
            st.session_state["new_session_notice"] = (
                f"Started a fresh UI session. Persistent Hindsight memory in `{brand_to_bank_id(brand_name)}` was NOT deleted."
            )
            st.rerun()
    with top_c3:
        if st.button("Verify Persistent Memory", key=f"{key_prefix}_verify_persist", width="stretch"):
            if not memory.is_configured():
                st.session_state["persistence_check_result"] = {
                    "ok": False,
                    "error": "HINDSIGHT_API_KEY is not configured.",
                }
            else:
                with st.spinner("Querying Hindsight Cloud to verify persisted memories..."):
                    lst = memory.list_brand_memories(brand_name, limit=10)
                    rec = memory.recall_memories(
                        brand_name,
                        f"Brand preferences, past campaign performance, and feedback for {brand_name}",
                        budget="low",
                    )
                st.session_state["persistence_check_result"] = {
                    "ok": lst.get("ok", False) or rec.get("ok", False),
                    "total": lst.get("total", 0),
                    "recalled": rec.get("results", []),
                    "bank_id": brand_to_bank_id(brand_name),
                    "error": lst.get("error") or rec.get("error") or "",
                }

    if st.session_state.get("new_session_notice"):
        st.info(st.session_state["new_session_notice"])

    persist_res = st.session_state.get("persistence_check_result")
    if persist_res:
        if not persist_res.get("ok"):
            st.error(persist_res.get("error", "Could not verify Hindsight persistence."))
        else:
            recalled_list = persist_res.get("recalled", [])
            st.success(
                f"Persistent Hindsight Memory Verified in `{persist_res.get('bank_id')}`: "
                f"**{persist_res.get('total', 0)}** stored memory unit(s) available across restarts, "
                f"**{len(recalled_list)}** recalled for strategy context."
            )
            if recalled_list:
                with st.expander("Persisted Hindsight Memories Retrieved", expanded=False):
                    for item in recalled_list:
                        st.markdown(f"- **[{item.get('type', 'fact')}]** {item.get('text', '')}")

    with st.form(f"{key_prefix}_form"):
        cc1, cc2, cc3 = st.columns([1.1, 1.5, 0.9])
        cmp_channel = cc1.selectbox("Content Platform", options=EXPECTED_CHANNELS, key=f"{key_prefix}_ch")
        cmp_goal_preset = cc2.selectbox("Campaign Goal", options=CAMPAIGN_GOAL_PRESETS, key=f"{key_prefix}_goal")
        cmp_ideas = cc3.slider("Number of Content Ideas", min_value=1, max_value=5, value=3, key=f"{key_prefix}_ideas")

        cc4, cc5 = st.columns([1.6, 1])
        cmp_audience = cc4.text_input(
            "Target Audience",
            value=profile.get("target_audience", ""),
            key=f"{key_prefix}_aud",
        )
        cmp_funnel = cc5.selectbox("Funnel Stage", options=EXPECTED_FUNNEL_STAGES, index=1, key=f"{key_prefix}_funnel")

        cmp_custom_goal = ""
        if cmp_goal_preset == "Custom Goal...":
            cmp_custom_goal = st.text_input("Custom Campaign Goal", key=f"{key_prefix}_custom_goal")

        cmp_notes = st.text_input(
            "Additional Brief Context (Optional)",
            placeholder="e.g., Focus on practical Python & AI developer tutorials",
            key=f"{key_prefix}_notes",
        )
        run_cmp = st.form_submit_button("Run Side-by-Side Comparison", type="primary")

    if run_cmp:
        final_goal = cmp_custom_goal.strip() if cmp_goal_preset == "Custom Goal..." else cmp_goal_preset
        if not final_goal:
            st.warning("Please enter a campaign goal.")
        elif not agent.is_configured():
            st.error("GROQ_API_KEY is not configured. Add it in Settings or .env.")
        else:
            with st.spinner("Sending identical strategy request to Groq WITHOUT memory vs. WITH Hindsight memory..."):
                cmp_res = agent.compare_memory_on_off(
                    brand_profile=profile,
                    brand_df=brand_df,
                    campaign_goal=final_goal,
                    target_channel=cmp_channel,
                    funnel_stage=cmp_funnel,
                    additional_notes=cmp_notes,
                    target_audience=cmp_audience,
                    num_ideas=cmp_ideas,
                )
            st.session_state["last_comparison"] = cmp_res

    cmp_data = st.session_state.get("last_comparison")
    if cmp_data:
        off_res = cmp_data["without_memory"]
        on_res = cmp_data["with_memory"]

        col_off, col_on = st.columns(2)

        with col_off:
            st.markdown(
                """
                <div class="cm-card" style="border-color: rgba(245, 158, 11, 0.40);">
                    <h4>LEFT: Without Hindsight Memory</h4>
                    <div style="color:#94A3B8; font-size:0.86rem;">
                        Stateless LLM using the exact same model &amp; generation settings, with zero historical brand context.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _render_strategy_result(off_res, show_memory_evidence=False)
            st.markdown(
                """
                <div class="cm-card">
                    <div class="cm-field-label">Recalled Memories</div>
                    <div class="cm-field-body">0 (Memory OFF — Hindsight not queried)</div>
                    <div class="cm-field-label">Content Gaps</div>
                    <div class="cm-field-body">Not available without historical campaign data.</div>
                    <div class="cm-field-label">Previously Unsuccessful Strategies to Avoid</div>
                    <div class="cm-field-body">Not available without historical feedback or metrics.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_on:
            st.markdown(
                f"""
                <div class="cm-card" style="border-color: rgba(16, 185, 129, 0.45);">
                    <h4>RIGHT: With Hindsight Memory</h4>
                    <div style="color:#94A3B8; font-size:0.86rem;">
                        Grounded in Hindsight recall &amp; reflect ({_esc(brand_to_bank_id(brand_name))}), campaign history, and feedback.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _render_strategy_result(on_res, show_memory_evidence=False)

            mem_ctx = on_res.get("memory_context", {})
            on_structured = on_res.get("structured") or {}
            recalled = mem_ctx.get("recalled_memories", [])
            reflection_text = mem_ctx.get("reflection_text", "")
            reflection_facts = mem_ctx.get("reflection_facts", [])
            llm_gaps = on_structured.get("content_gaps") or []
            llm_avoid = on_structured.get("strategies_to_avoid") or []
            computed_gaps = on_res.get("computed_gaps") or {}

            with st.expander(f"Actual Recalled Memories ({len(recalled)})", expanded=True):
                if mem_ctx.get("error"):
                    st.warning(f"Hindsight API notice: {mem_ctx['error']}")
                if not recalled:
                    st.info("No Hindsight memories recalled yet. Click 'Load Demo Data' on Dashboard or submit feedback below.")
                else:
                    for item in recalled:
                        st.markdown(f"- **[{item.get('type', 'fact')}]** {item.get('text', '')}")

            with st.expander("Historical Evidence Used (Hindsight Reflect & Facts)", expanded=True):
                if reflection_text:
                    st.markdown(reflection_text)
                else:
                    st.info("No Hindsight reflection returned yet.")
                if reflection_facts:
                    st.markdown("**Supporting Memory Facts:**")
                    for fact in reflection_facts:
                        st.markdown(f"- **[{fact.get('type', 'fact')}]** {fact.get('text', '')}")

            with st.expander("Content Gaps Identified", expanded=True):
                if llm_gaps:
                    for gap in llm_gaps:
                        st.markdown(f"- {gap}")
                missing_ch = computed_gaps.get("missing_channels") or []
                missing_fmts = computed_gaps.get("missing_formats") or []
                missing_funnels = computed_gaps.get("missing_funnel_stages") or []
                if missing_ch or missing_fmts or missing_funnels:
                    st.markdown(
                        f"**Coverage Gaps:** Platforms: {', '.join(missing_ch) or 'None'} | "
                        f"Formats: {', '.join(missing_fmts) or 'None'} | "
                        f"Funnel Stages: {', '.join(missing_funnels) or 'None'}"
                    )

            with st.expander("Previously Unsuccessful Strategies to Avoid", expanded=True):
                if llm_avoid:
                    for avoid in llm_avoid:
                        st.markdown(f"- {avoid}")
                elif not brand_df.empty:
                    low_posts = summarize_performance(brand_df)["underperforming_posts"]
                    for _, row in low_posts.iterrows():
                        st.markdown(
                            f"- **{row['title']}** ({row['channel']}, {row['content_format']}): "
                            f"{row['engagement_rate']:.2f}% ER — {row['campaign_notes']}"
                        )
                else:
                    st.info("No unsuccessful campaign history recorded yet.")

    st.divider()
    st.markdown("### Feedback Loop: Teach ContentMind AI From These Results")
    st.caption(
        "Retain what worked, what failed, and updated campaign metrics into Hindsight Cloud so future sessions and restarts remember."
    )
    with st.form(f"{key_prefix}_feedback_form"):
        fb1, fb2 = st.columns(2)
        successful_rec = fb1.text_area(
            "Successful Recommendation",
            placeholder="e.g., AI tutorial videos and Python educational carousels drove strong developer saves.",
            height=85,
        )
        unsuccessful_rec = fb2.text_area(
            "Unsuccessful Recommendation",
            placeholder="e.g., Generic promotional discount posts got <1.5% engagement and should be avoided.",
            height=85,
        )
        fb3, fb4 = st.columns(2)
        updated_metrics = fb3.text_area(
            "Updated Performance Metrics",
            placeholder="e.g., LinkedIn carousel on Python Asyncio: 21,000 impressions, 1,150 likes, 95 comments, 210 shares (6.93% ER).",
            height=80,
        )
        additional_fb = fb4.text_area(
            "Additional Feedback",
            placeholder="e.g., Keep tone simple and educational; always open hooks with a concrete developer problem.",
            height=80,
        )
        save_cmp_fb = st.form_submit_button("Retain Feedback in Hindsight Memory", type="primary")

    if save_cmp_fb:
        if not memory.is_configured():
            st.error("HINDSIGHT_API_KEY is not configured. Add it in Settings or .env.")
        else:
            with st.spinner("Retaining comparison feedback in Hindsight Cloud..."):
                fb_res = memory.retain_comparison_feedback(
                    brand_name=brand_name,
                    successful_recommendation=successful_rec,
                    unsuccessful_recommendation=unsuccessful_rec,
                    updated_metrics=updated_metrics,
                    additional_feedback=additional_fb,
                )
            if fb_res.get("ok"):
                st.success(
                    f"Feedback retained in `{fb_res.get('bank_id')}`! "
                    "Click **New Session** or restart the app and run comparison again to see it applied."
                )
            else:
                st.error(fb_res.get("error", "Failed to retain comparison feedback."))


def render_memory_comparison_page(
    brand_name: str,
    profile: dict[str, Any],
    brand_df: pd.DataFrame,
    agent: ContentStrategyAgent,
    memory: HindsightMemoryManager,
) -> None:
    """Render dedicated Memory Comparison page."""
    render_header(
        brand_name,
        "Compare stateless generation (Without Hindsight Memory) vs. persistent learning (With Hindsight Memory).",
    )
    _render_memory_comparison_workspace(
        brand_name=brand_name,
        profile=profile,
        brand_df=brand_df,
        agent=agent,
        memory=memory,
        key_prefix="ded_cmp",
    )


def render_generate_strategy(
    brand_name: str,
    profile: dict[str, Any],
    brand_df: pd.DataFrame,
    agent: ContentStrategyAgent,
    memory: HindsightMemoryManager,
) -> None:
    """Render Generate Strategy page with Strategy Studio + Memory ON/OFF Comparison."""
    render_header(
        brand_name,
        "Generate structured content recommendations powered by Groq and Hindsight persistent memory.",
    )

    tab_studio, tab_compare = st.tabs(["Strategy Studio", "Memory ON vs. OFF Comparison"])

    with tab_studio:
        with st.form("strategy_form"):
            c1, c2, c3 = st.columns([1.1, 1.4, 0.9])
            target_channel = c1.selectbox("Content Platform", options=EXPECTED_CHANNELS)
            goal_preset = c2.selectbox("Campaign Goal", options=CAMPAIGN_GOAL_PRESETS)
            use_memory = c3.toggle("Memory ON / OFF", value=True, help="Toggle Hindsight persistent memory context")

            c4, c5, c6 = st.columns([1.5, 1, 0.9])
            target_audience = c4.text_input(
                "Target Audience",
                value=profile.get("target_audience", ""),
            )
            funnel_stage = c5.selectbox("Funnel Stage", options=EXPECTED_FUNNEL_STAGES, index=1)
            num_ideas = c6.slider("Number of Content Ideas", min_value=1, max_value=6, value=3)

            custom_goal = ""
            if goal_preset == "Custom Goal...":
                custom_goal = st.text_input("Custom Campaign Goal", placeholder="Describe your campaign objective...")

            additional_notes = st.text_area(
                "Additional Context (Optional)",
                placeholder="Product launch date, offer details, or specific constraints...",
                height=75,
            )
            include_seven_day_plan = st.checkbox(
                "Include 7-Day Content Plan (avoiding unnecessary repetition)",
                value=True,
            )
            generate_btn = st.form_submit_button("Generate Strategy", type="primary")

        if generate_btn:
            final_goal = custom_goal.strip() if goal_preset == "Custom Goal..." else goal_preset
            if not final_goal:
                st.warning("Please enter a campaign goal.")
            elif not agent.is_configured():
                st.error("GROQ_API_KEY is not configured. Add it in Settings or .env.")
            else:
                with st.spinner("Recalling Hindsight memories, reflecting, and generating recommendations via Groq..."):
                    res = agent.generate_strategy(
                        brand_profile=profile,
                        brand_df=brand_df,
                        campaign_goal=final_goal,
                        target_channel=target_channel,
                        funnel_stage=funnel_stage,
                        additional_notes=additional_notes,
                        use_memory=use_memory,
                        target_audience=target_audience,
                        num_ideas=num_ideas,
                        include_seven_day_plan=include_seven_day_plan,
                    )
                st.session_state["last_strategy_result"] = res
                st.session_state["last_strategy_meta"] = {
                    "platform": target_channel,
                    "funnel_stage": funnel_stage,
                }

        last_res = st.session_state.get("last_strategy_result")
        if last_res:
            _render_strategy_result(last_res, show_memory_evidence=True)

            with st.expander("Save Feedback on This Strategy to Hindsight Memory"):
                fb_note = st.text_input(
                    "Feedback or editorial adjustment",
                    key="quick_strategy_fb",
                    placeholder="e.g., Great architecture hooks; keep LinkedIn posts under 220 words.",
                )
                if st.button("Retain Strategy Feedback"):
                    if not memory.is_configured():
                        st.error("HINDSIGHT_API_KEY is required.")
                    elif not fb_note.strip():
                        st.warning("Enter feedback text first.")
                    else:
                        meta = st.session_state.get("last_strategy_meta", {})
                        fb_res = memory.retain_feedback(
                            brand_name=brand_name,
                            feedback_type="Strategy Feedback",
                            summary=fb_note.strip(),
                            extra_tags=[
                                str(meta.get("platform", "")).lower(),
                                str(meta.get("funnel_stage", "")).lower(),
                            ],
                        )
                        if fb_res.get("ok"):
                            st.success("Retained feedback in Hindsight! Future recommendations will reflect this.")
                        else:
                            st.error(fb_res.get("error", "Failed to retain feedback."))

    with tab_compare:
        _render_memory_comparison_workspace(
            brand_name=brand_name,
            profile=profile,
            brand_df=brand_df,
            agent=agent,
            memory=memory,
            key_prefix="tab_cmp",
        )


def render_gap_analysis(
    brand_name: str,
    profile: dict[str, Any],
    brand_df: pd.DataFrame,
    agent: ContentStrategyAgent,
) -> None:
    """Render Content Gap Analysis."""
    render_header(brand_name, "Identify unexplored topics, underperforming formats, missing funnel stages, and new opportunities.")

    gaps = analyze_content_gaps(brand_df, brand_profile=profile)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.plotly_chart(
            plot_funnel_coverage(brand_df),
            width="stretch",
            alt=f"{brand_name} content coverage across marketing funnel stages",
        )
    with c2:
        unexplored = gaps.get("unexplored_topics", [])
        underperf_formats = gaps.get("underperforming_formats", [])
        underperf_labels = [
            f"{u['content_format']} ({u['avg_engagement_rate']}% ER)"
            for u in underperf_formats
        ]
        st.markdown(
            f"""
            <div class="cm-card">
                <h4>Coverage &amp; Performance Gaps Detected</h4>
                <div class="cm-field-label">Unexplored Topics</div>
                <div class="cm-field-body">{_esc(', '.join(unexplored) or 'All core topics explored')}</div>
                <div class="cm-field-label">Underperforming Formats (Below Brand Avg ER)</div>
                <div class="cm-field-body">{_esc(', '.join(underperf_labels) or 'No underperforming formats detected')}</div>
                <div class="cm-field-label">Missing Platforms</div>
                <div class="cm-field-body">{_esc(', '.join(gaps['missing_channels']) or 'All core platforms covered')}</div>
                <div class="cm-field-label">Missing Formats</div>
                <div class="cm-field-body">{_esc(', '.join(gaps['missing_formats']) or 'All core formats covered')}</div>
                <div class="cm-field-label">Missing / Underrepresented Funnel Stages</div>
                <div class="cm-field-body">{_esc(', '.join(gaps['missing_funnel_stages'] or gaps['underrepresented_funnel_stages']) or 'Balanced across funnel stages')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if gaps.get("new_opportunities"):
            with st.expander("New Content Opportunities", expanded=True):
                for opp in gaps["new_opportunities"]:
                    st.markdown(f"- {opp}")
        if gaps["high_opportunity_areas"]:
            with st.expander("High-Opportunity Signals", expanded=False):
                for signal in gaps["high_opportunity_areas"]:
                    st.markdown(f"- {signal}")

    if gaps.get("underperforming_formats"):
        st.markdown("### Underperforming Formats Breakdown")
        st.dataframe(
            pd.DataFrame(gaps["underperforming_formats"]),
            hide_index=True,
            width="stretch",
            alt=f"Underperforming content formats below average engagement rate for {brand_name}",
        )

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("### Topic Distribution")
        if not gaps["topic_distribution"].empty:
            st.dataframe(
                gaps["topic_distribution"],
                hide_index=True,
                width="stretch",
                alt=f"Topic distribution and engagement metrics for {brand_name}",
            )
    with m2:
        st.markdown("### Funnel Stage x Format Matrix")
        if not gaps["funnel_format_matrix"].empty:
            st.dataframe(
                gaps["funnel_format_matrix"],
                width="stretch",
                alt=f"Funnel stage by content format matrix for {brand_name}",
            )

    st.divider()
    if st.button("Generate AI Gap-Closing Content Plan (Groq + Hindsight)", type="primary"):
        if not agent.is_configured():
            st.error("GROQ_API_KEY is not configured. Add it in Settings or .env.")
        else:
            with st.spinner("Analyzing coverage gaps with Hindsight memory and Groq..."):
                gap_res = agent.generate_gap_recommendations(profile, brand_df, use_memory=True)
            st.session_state["last_gap_result"] = gap_res

    gap_res = st.session_state.get("last_gap_result")
    if gap_res:
        if gap_res.get("ok"):
            st.markdown(gap_res["content"])
            if gap_res.get("memory_context", {}).get("error"):
                st.warning(f"Hindsight notice: {gap_res['memory_context']['error']}")
        else:
            st.error(gap_res.get("error", "Gap analysis failed."))


def render_memory_explorer(brand_name: str, memory: HindsightMemoryManager) -> None:
    """Render Memory Explorer displaying real retrieved Hindsight memories and API status."""
    render_header(
        brand_name,
        f"Inspect live Hindsight memories, semantic recall, and reflect synthesis for bank `{brand_to_bank_id(brand_name)}`.",
    )

    h_status = get_hindsight_status_summary(memory)
    s_col1, s_col2 = st.columns([3, 1])
    with s_col1:
        _render_html(
            f"""
            <div class="cm-card">
                <span class="cm-pill {h_status['pill_class']}">API Status: {_esc(h_status['label'])}</span>
                &nbsp; <span class="cm-pill cm-pill-blue">Endpoint: {_esc(memory.base_url)}</span>
                &nbsp; <span class="cm-pill cm-pill-purple">Bank: {_esc(brand_to_bank_id(brand_name))}</span>
                <div style="margin-top:0.45rem; color:#94A3B8; font-size:0.85rem;">{_esc(h_status['sub'])}</div>
            </div>
            """
        )
    with s_col2:
        if st.button("Verify Hindsight API", type="primary", width="stretch"):
            res = memory.check_connection()
            st.session_state["hindsight_connection_status"] = res
            if res.get("ok"):
                st.success(f"Connected (API v{res.get('api_version')})")
            else:
                st.error(res.get("error", "Connection failed"))

    if not memory.is_configured():
        st.warning("HINDSIGHT_API_KEY is not configured. Add your key in Settings or .env to query live memories.")
        return

    tab_browse, tab_recall, tab_reflect, tab_influence = st.tabs(
        [
            "Stored Memory Units (list_memories)",
            "Semantic Recall (recall)",
            "Reflect Synthesis (reflect)",
            "How Memory Influences Recommendations",
        ]
    )

    with tab_browse:
        c1, c2, c3 = st.columns([2, 1, 1])
        search_q = c1.text_input("Filter by text", placeholder="e.g., LinkedIn or feedback")
        mem_type = c2.selectbox("Memory Type", options=["All", "world", "experience", "observation"])
        limit = c3.number_input("Limit", min_value=10, max_value=200, value=50, step=10)
        if st.button("Fetch Stored Memories", type="primary"):
            with st.spinner("Retrieving memories from Hindsight Cloud..."):
                res = memory.list_brand_memories(
                    brand_name=brand_name,
                    memory_type=None if mem_type == "All" else mem_type,
                    search_query=search_q.strip() or None,
                    limit=int(limit),
                )
            st.session_state["explorer_list_result"] = res

        list_res = st.session_state.get("explorer_list_result")
        if list_res and list_res.get("bank_id") == brand_to_bank_id(brand_name):
            if not list_res.get("ok"):
                st.error(list_res.get("error", "Failed to list memories."))
            else:
                items = list_res.get("items", [])
                st.caption(f"API Response OK · Total matching units: **{list_res.get('total', 0)}**")
                if not items:
                    st.info("No memories stored in this brand's bank yet. Sync from Dashboard or log feedback.")
                else:
                    for item in items:
                        tags_str = ", ".join(item.get("tags") or []) or "none"
                        st.markdown(
                            f"""
                            <div class="cm-card">
                                <div class="cm-pill-row">
                                    <span class="cm-pill cm-pill-purple">{_esc(item.get('fact_type') or 'memory')}</span>
                                    <span class="cm-pill cm-pill-blue">State: {_esc(item.get('state', 'valid'))}</span>
                                    <span class="cm-pill cm-pill-green">Tags: {_esc(tags_str)}</span>
                                </div>
                                <div class="cm-field-body">{_esc(item.get('text', ''))}</div>
                                <div style="margin-top:0.4rem; font-size:0.78rem; color:#94A3B8;">
                                    ID: {_esc(item.get('id', ''))} · Context: {_esc(item.get('context', ''))} · Date: {_esc(item.get('date', ''))}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    with tab_recall:
        recall_q = st.text_input(
            "Recall Query",
            value=f"What content formats and topics performed best for {brand_name}?",
        )
        budget = st.selectbox("Recall Budget", options=["low", "mid", "high"], index=1)
        if st.button("Run Recall", type="primary"):
            with st.spinner("Running Hindsight recall()..."):
                res = memory.recall_memories(brand_name=brand_name, query=recall_q, budget=budget)
            st.session_state["explorer_recall_result"] = res

        rec_res = st.session_state.get("explorer_recall_result")
        if rec_res and rec_res.get("bank_id") == brand_to_bank_id(brand_name):
            if not rec_res.get("ok"):
                st.error(rec_res.get("error", "Recall failed."))
            else:
                results = rec_res.get("results", [])
                st.success(f"Recalled {len(results)} memory item(s) from `{rec_res.get('bank_id')}`.")
                for r in results:
                    tags_str = ", ".join(r.get("tags") or []) or "none"
                    st.markdown(
                        f"""
                        <div class="cm-card">
                            <div class="cm-pill-row">
                                <span class="cm-pill cm-pill-purple">{_esc(r.get('type', 'fact'))}</span>
                                <span class="cm-pill cm-pill-blue">Tags: {_esc(tags_str)}</span>
                            </div>
                            <div class="cm-field-body">{_esc(r.get('text', ''))}</div>
                            <div style="margin-top:0.4rem; font-size:0.78rem; color:#94A3B8;">
                                Context: {_esc(r.get('context', ''))}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with tab_reflect:
        reflect_q = st.text_area(
            "Reflection Question",
            value=(
                f"Synthesize everything known about {brand_name}: what resonates with the audience, "
                "what should be avoided, and what content strategy should we prioritize next?"
            ),
            height=90,
        )
        r_budget = st.selectbox("Reflect Budget", options=["low", "mid", "high"], index=0)
        if st.button("Run Reflect", type="primary"):
            with st.spinner("Running Hindsight reflect()..."):
                res = memory.reflect_on_brand(brand_name=brand_name, query=reflect_q, budget=r_budget)
            st.session_state["explorer_reflect_result"] = res

        ref_res = st.session_state.get("explorer_reflect_result")
        if ref_res and ref_res.get("bank_id") == brand_to_bank_id(brand_name):
            if not ref_res.get("ok"):
                st.error(ref_res.get("error", "Reflect failed."))
            else:
                st.markdown("### Synthesized Hindsight Reflection")
                st.markdown(ref_res.get("text", ""))
                facts = ref_res.get("based_on_facts", [])
                if facts:
                    with st.expander(f"Evidence Facts Used ({len(facts)})"):
                        for f in facts:
                            st.markdown(f"- **[{f.get('type', 'fact')}]** {f.get('text', '')}")

    with tab_influence:
        st.markdown("### How Hindsight Memory Influences Strategy Recommendations")
        st.caption(
            "Trace the learning loop from retained brand profile, campaign history, and feedback "
            "to `recall()` + `reflect()` context and final recommendation outputs."
        )

        last_strat = st.session_state.get("last_strategy_result")
        last_cmp = st.session_state.get("last_comparison", {}).get("with_memory")
        active_strat = last_strat if (last_strat and last_strat.get("use_memory")) else last_cmp

        if active_strat and active_strat.get("ok"):
            mem_ctx = active_strat.get("memory_context", {})
            recalled_items = mem_ctx.get("recalled_memories", [])
            reflection_txt = mem_ctx.get("reflection_text", "")
            structured = active_strat.get("structured") or {}
            ideas = structured.get("ideas") or []

            m1, m2, m3 = st.columns(3)
            _render_kpi_card(m1, "Recalled Memories", f"{len(recalled_items)}", "Retrieved via Hindsight recall()")
            _render_kpi_card(m2, "Reflection Facts", f"{len(mem_ctx.get('reflection_facts', []))}", "Synthesized via reflect()")
            _render_kpi_card(m3, "Grounded Ideas", f"{len(ideas)}", "Directly citing memory evidence")

            st.markdown("#### 1. Synthesized Memory Guidance (`reflect`)")
            st.info(reflection_txt or "No reflection text returned for the latest run.")

            if ideas:
                st.markdown("#### 2. Evidence Mapping Per Recommendation")
                trace_rows = [
                    {
                        "Recommendation": idea.get("suggested_topic", ""),
                        "Platform": idea.get("platform", ""),
                        "Format": idea.get("content_format", ""),
                        "Hindsight Evidence Applied": idea.get("historical_evidence", ""),
                    }
                    for idea in ideas
                ]
                st.dataframe(
                    pd.DataFrame(trace_rows),
                    hide_index=True,
                    width="stretch",
                    alt="Mapping from Hindsight memories to generated content recommendations",
                )

            if structured.get("strategies_to_avoid") or structured.get("repetition_guardrails"):
                st.markdown("#### 3. Avoided Tactics & Repetition Guardrails Shaped by Memory")
                for item in [
                    *(structured.get("strategies_to_avoid") or []),
                    *(structured.get("repetition_guardrails") or []),
                ]:
                    st.markdown(f"- {item}")
        else:
            st.info(
                "Generate a strategy on **Generate Strategy** (with Memory ON) or run **Memory Comparison** "
                "to inspect its full memory-to-recommendation trace here, or run a live influence preview below."
            )

        if st.button("Preview Live Memory Influence for Next Campaign", type="primary", key="explorer_influence_preview"):
            with st.spinner("Running recall() + reflect() to preview strategic influence..."):
                rec_preview = memory.recall_memories(
                    brand_name=brand_name,
                    query=f"Top performing formats, audience feedback, and low-performing posts to avoid for {brand_name}",
                    budget="mid",
                )
                ref_preview = memory.reflect_on_brand(
                    brand_name=brand_name,
                    query=(
                        f"How should {brand_name}'s past campaign metrics and feedback steer "
                        "format choice, topics to avoid, and brand voice in the next 7-day plan?"
                    ),
                )
            st.session_state["explorer_influence_preview_res"] = {
                "bank_id": brand_to_bank_id(brand_name),
                "recall": rec_preview,
                "reflect": ref_preview,
            }

        prev = st.session_state.get("explorer_influence_preview_res")
        if prev and prev.get("bank_id") == brand_to_bank_id(brand_name):
            ref_p = prev["reflect"]
            rec_p = prev["recall"]
            if ref_p.get("ok"):
                st.markdown("#### Live Reflect Influence Summary")
                st.markdown(ref_p.get("text", ""))
            elif ref_p.get("error"):
                st.error(ref_p["error"])
            if rec_p.get("ok") and rec_p.get("results"):
                st.markdown("#### Top Recalled Memories Shaping Future Prompts")
                for r in rec_p["results"][:6]:
                    st.markdown(f"- **[{r.get('type', 'fact')}]** {r.get('text', '')}")


def render_feedback(brand_name: str, memory: HindsightMemoryManager) -> None:
    """Render Feedback & Continuous Learning page."""
    render_header(brand_name, "Capture audience reactions, A/B test learnings, and editorial rules into Hindsight.")

    with st.form("feedback_form"):
        c1, c2 = st.columns(2)
        fb_type = c1.selectbox(
            "Feedback Category",
            options=[
                "Audience Preference",
                "Brand Voice Correction",
                "Campaign Outcome / A-B Test",
                "Channel Learning",
                "Editorial Rule",
            ],
        )
        extra_tags = c2.text_input("Tags (comma-separated)", placeholder="e.g., linkedin, video, cto")
        summary = st.text_area(
            "Observation or Feedback",
            placeholder="e.g., Technical architecture diagrams in LinkedIn carousels got 2.3x more saves than stock photos.",
            height=90,
        )
        outcome = st.text_area(
            "Actionable Rule for Future Content",
            placeholder="e.g., Always include a real metric or architecture diagram in LinkedIn Decision-stage posts.",
            height=80,
        )
        submit_fb = st.form_submit_button("Retain Learning in Hindsight", type="primary")

    if submit_fb:
        if not memory.is_configured():
            st.error("HINDSIGHT_API_KEY is not configured. Add it in Settings or .env.")
        elif not summary.strip():
            st.warning("Please enter an observation or feedback message.")
        else:
            tags_list = [t.strip() for t in extra_tags.split(",") if t.strip()]
            with st.spinner("Retaining feedback in Hindsight Cloud..."):
                res = memory.retain_feedback(
                    brand_name=brand_name,
                    feedback_type=fb_type,
                    summary=summary,
                    outcome=outcome,
                    extra_tags=tags_list,
                )
            if res.get("ok"):
                st.success(f"Feedback retained in `{res.get('bank_id')}`! It persists across restarts.")
            else:
                st.error(res.get("error", "Failed to retain feedback."))

    st.divider()
    st.markdown("### Verify Learned Brand Rules")
    if st.button("Ask Hindsight Reflect to Summarize Learned Rules"):
        if not memory.is_configured():
            st.error("HINDSIGHT_API_KEY is not configured.")
        else:
            with st.spinner("Reflecting over accumulated feedback and campaign history..."):
                res = memory.reflect_on_brand(
                    brand_name=brand_name,
                    query=(
                        f"Summarize the key editorial rules, audience preferences, and feedback lessons "
                        f"learned so far for {brand_name}."
                    ),
                )
            if res.get("ok"):
                st.markdown(res.get("text", ""))
            else:
                st.error(res.get("error", "Reflect failed."))


def render_settings(
    brand_name: str,
    memory: HindsightMemoryManager,
    agent: ContentStrategyAgent,
) -> None:
    """Render SaaS Settings page for Hindsight Cloud, Groq LLM, and bank inspection."""
    render_header(brand_name, "Configure Hindsight Cloud, Groq LLM model selection, and connection diagnostics.")

    col_creds, col_diag = st.columns([1.4, 1])

    with col_creds:
        st.markdown("### API Credentials & Model Settings")
        st.caption("Keys entered here are stored in session memory only, masked, and never printed or logged.")
        with st.form("settings_form"):
            h_url = st.text_input(
                "Hindsight Base URL",
                value=st.session_state.get("override_hindsight_url")
                or _get_secret("HINDSIGHT_BASE_URL", DEFAULT_HINDSIGHT_BASE_URL),
            )
            h_key = st.text_input(
                "Hindsight API Key (Optional Override)",
                value="",
                type="password",
                placeholder="Override active (hidden)"
                if st.session_state.get("override_hindsight_key")
                else "Uses .env HINDSIGHT_API_KEY if blank",
            )
            g_key = st.text_input(
                "Groq API Key (Optional Override)",
                value="",
                type="password",
                placeholder="Override active (hidden)"
                if st.session_state.get("override_groq_key")
                else "Uses .env GROQ_API_KEY if blank",
            )
            current_model = (
                st.session_state.get("override_groq_model")
                or _get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)
            )
            model_options = list(SUPPORTED_GROQ_MODELS)
            if current_model and current_model not in model_options:
                model_options.insert(0, current_model)
            g_model = st.selectbox(
                "Groq Production Model",
                options=model_options,
                index=model_options.index(current_model) if current_model in model_options else 0,
            )

            if st.form_submit_button("Save Settings", type="primary"):
                st.session_state["override_hindsight_url"] = h_url.strip() or DEFAULT_HINDSIGHT_BASE_URL
                if h_key.strip():
                    st.session_state["override_hindsight_key"] = h_key.strip()
                if g_key.strip():
                    st.session_state["override_groq_key"] = g_key.strip()
                st.session_state["override_groq_model"] = g_model
                _set_flash("success", "Runtime settings updated.")
                st.rerun()

    with col_diag:
        st.markdown("### Live Connection Diagnostics")
        h_status = get_hindsight_status_summary(memory)
        g_pill = "cm-pill-green" if agent.is_configured() else "cm-pill-amber"
        g_label = "Key Configured" if agent.is_configured() else "Missing Key"
        _render_html(
            f"""
            <div class="cm-card">
                <div class="cm-field-label">Hindsight Cloud</div>
                <div><span class="cm-pill {h_status['pill_class']}">{_esc(h_status['label'])}</span></div>
                <div class="cm-field-label" style="margin-top:0.8rem;">Groq LLM API</div>
                <div>
                    <span class="cm-pill {g_pill}">{_esc(g_label)}</span>
                    <span class="cm-pill cm-pill-blue">{_esc(agent.model)}</span>
                </div>
            </div>
            """
        )

        if st.button("Test Hindsight Connection", type="primary", width="stretch"):
            res = memory.check_connection()
            st.session_state["hindsight_connection_status"] = res
            if res.get("ok"):
                st.success(f"Connected! Hindsight API v{res.get('api_version')}")
            else:
                st.error(res.get("error", "Connection failed"))

        if st.button("Inspect Active Brand Bank Config", width="stretch"):
            if not memory.is_configured():
                st.error("HINDSIGHT_API_KEY is required.")
            else:
                cfg_res = memory.get_bank_configuration(brand_name)
                if cfg_res.get("ok"):
                    st.json(cfg_res.get("config", {}))
                else:
                    st.error(cfg_res.get("error", "Could not load bank config."))


def main() -> None:
    """Application entrypoint."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)

    profiles = load_brand_profiles(_brands_json_path())
    full_df = load_content_data(SAMPLE_CSV_PATH, _custom_csv_path())
    memory, agent = build_services()

    selected_brand, page = render_sidebar(profiles, memory, agent)
    active_profile = profiles.get(selected_brand) or next(iter(profiles.values()))
    brand_df = filter_by_brand(full_df, selected_brand)
    _render_flash()

    if page == "Dashboard":
        render_dashboard(selected_brand, active_profile, brand_df, memory)
    elif page == "Brand Profile":
        render_brand_profile(selected_brand, active_profile, memory)
    elif page == "Content History":
        render_content_history(selected_brand, full_df, brand_df, memory)
    elif page == "Performance Analytics":
        render_performance_analytics(selected_brand, brand_df)
    elif page == "Generate Strategy":
        render_generate_strategy(selected_brand, active_profile, brand_df, agent, memory)
    elif page == "Memory Comparison":
        render_memory_comparison_page(selected_brand, active_profile, brand_df, agent, memory)
    elif page == "Content Gap Analysis":
        render_gap_analysis(selected_brand, active_profile, brand_df, agent)
    elif page == "Memory Explorer":
        render_memory_explorer(selected_brand, memory)
    elif page == "Feedback":
        render_feedback(selected_brand, memory)
    elif page == "Settings":
        render_settings(selected_brand, memory, agent)


if __name__ == "__main__":
    main()
