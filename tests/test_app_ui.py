"""UI smoke and interaction tests for ContentMind AI using Streamlit AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

NAV_PAGES = [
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


def test_all_sidebar_pages_render_without_errors():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    for page_name in NAV_PAGES:
        nav_radio = at.sidebar.radio[0]
        nav_radio.set_value(page_name)
        at.run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"


def test_empty_brand_dataset_renders_cleanly():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    # Switch to a brand with zero rows in sample_content.csv
    at.sidebar.selectbox[0].set_value("GreenLeaf Wellness")
    at.run()
    assert not at.exception

    for page_name in ["Dashboard", "Content History", "Performance Analytics", "Content Gap Analysis"]:
        at.sidebar.radio[0].set_value(page_name)
        at.run()
        assert not at.exception, f"Empty dataset failed on {page_name}: {at.exception}"
        if page_name == "Dashboard":
            # Ensure Brand Strategy Focus card does not render as raw HTML/code block
            md_text = "\n".join(m.value for m in at.markdown)
            assert "    <div" not in md_text
            assert "    </div>" not in md_text


def test_content_history_regex_search_does_not_crash():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Content History")
    at.run()
    search_box = [t for t in at.text_input if t.label == "Search Title / Feedback"][0]
    search_box.set_value("C++ (v2) [unclosed")
    at.run()
    assert not at.exception


def test_brand_profile_creation_and_empty_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTENTMIND_BRANDS_JSON", str(tmp_path / "local_brands.json"))
    monkeypatch.setenv("CONTENTMIND_CUSTOM_CSV", str(tmp_path / "custom_content.csv"))
    monkeypatch.setenv("HINDSIGHT_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Brand Profile")
    at.run()

    # Empty new brand name triggers validation message without crashing
    create_btn = [b for b in at.button if b.label == "Create Brand & Memory Bank"][0]
    create_btn.click()
    at.run()
    assert not at.exception
    assert len(at.error) >= 1

    # Valid brand name creates isolated brand profile and preserves flash notice across rerun
    new_name_input = [t for t in at.text_input if t.label == "New Brand Name"][0]
    new_name_input.set_value("QuantumDev Labs")
    create_btn = [b for b in at.button if b.label == "Create Brand & Memory Bank"][0]
    create_btn.click()
    at.run()
    assert not at.exception
    assert at.session_state["selected_brand"] == "QuantumDev Labs"
    assert len(at.success) >= 1


def test_content_history_log_persists_with_flash_message(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTENTMIND_BRANDS_JSON", str(tmp_path / "local_brands.json"))
    custom_csv = tmp_path / "custom_content.csv"
    monkeypatch.setenv("CONTENTMIND_CUSTOM_CSV", str(custom_csv))
    monkeypatch.setenv("HINDSIGHT_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Content History")
    at.run()

    title_input = [t for t in at.text_input if t.label == "Content Title"][0]
    title_input.set_value("AsyncIO Deep Dive")
    save_btn = [b for b in at.button if b.label == "Save Content Record"][0]
    save_btn.click()
    at.run()

    assert not at.exception
    assert custom_csv.exists()
    assert len(at.success) >= 1


def test_memory_comparison_new_session_clears_temporary_ui_state():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["last_comparison"] = {
        "without_memory": {
            "ok": True,
            "use_memory": False,
            "content": "Old OFF",
            "model": "llama-3.3-70b-versatile",
        },
        "with_memory": {
            "ok": True,
            "use_memory": True,
            "content": "Old ON",
            "model": "llama-3.3-70b-versatile",
            "memory_context": {},
        },
    }
    at.run()
    at.sidebar.radio[0].set_value("Memory Comparison")
    at.run()
    assert not at.exception

    new_session_btn = [b for b in at.button if b.label == "New Session"][0]
    new_session_btn.click()
    at.run()
    assert not at.exception
    assert "last_comparison" not in at.session_state
    assert at.session_state["session_counter"] >= 2


def test_strategy_seven_day_plan_and_memory_influence_render():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["last_strategy_result"] = {
        "ok": True,
        "use_memory": True,
        "model": "llama-3.3-70b-versatile",
        "content": "Strategy markdown",
        "memory_context": {
            "recalled_memories": [{"type": "world", "text": "Tutorial Videos average 7.8% ER"}],
            "reflection_text": "Prioritize Tutorial Videos and Educational Carousels; avoid promo posts.",
            "reflection_facts": [{"type": "world", "text": "TN-017 got 8.27% ER"}],
        },
        "structured": {
            "strategy_summary": "Focus on deep technical tutorials.",
            "recommended_formats": ["Tutorial Video (7.8% avg ER)"],
            "repetition_guardrails": ["Avoid repeating Multi-Agent Workflows"],
            "guardrails": ["Include code snippets"],
            "content_gaps": ["Missing Blog guides"],
            "strategies_to_avoid": ["Generic promo posts"],
            "ideas": [
                {
                    "suggested_topic": "AsyncIO Profiling",
                    "content_format": "Tutorial Video",
                    "platform": "YouTube",
                    "suggested_hook": "Cut Python latency in half",
                    "reason": "High dev retention",
                    "historical_evidence": "TN-030 reached 8.14% ER",
                }
            ],
            "seven_day_plan": [
                {
                    "day": f"Day {i}",
                    "platform": "LinkedIn",
                    "content_format": "Educational Carousel",
                    "topic": f"Topic {i}",
                    "title": f"Post Title {i}",
                    "hook": f"Hook {i}",
                    "funnel_stage": "Consideration",
                    "rationale": "Builds on top format",
                }
                for i in range(1, 8)
            ],
        },
    }
    at.run()
    at.sidebar.radio[0].set_value("Generate Strategy")
    at.run()
    assert not at.exception
    assert any(len(df.value) == 7 for df in at.dataframe)

    at.sidebar.radio[0].set_value("Memory Explorer")
    at.run()
    assert not at.exception
