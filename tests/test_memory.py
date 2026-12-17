"""Unit tests for Hindsight memory manager and persistent brand storage."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
from hindsight_client_api.exceptions import NotFoundException, ServiceException, UnauthorizedException

from memory import (
    DEFAULT_HINDSIGHT_TIMEOUT,
    HindsightMemoryManager,
    brand_to_bank_id,
    load_brand_profiles,
    sanitize_error_message,
    save_brand_profile,
)


def test_brand_to_bank_id_isolation():
    assert brand_to_bank_id("TechNova") == "contentmind-technova"
    assert brand_to_bank_id("GreenLeaf Wellness") == "contentmind-greenleaf-wellness"
    assert brand_to_bank_id("Brand A & Co.") == "contentmind-brand-a-co"
    assert brand_to_bank_id("!!!") != brand_to_bank_id("???")


def test_sanitize_error_message_redacts_secrets():
    raw = "Auth failed for Bearer hsk_secret123456 and gsk_anothersecret999"
    cleaned = sanitize_error_message(raw, "hsk_secret123456", "gsk_anothersecret999")
    assert "hsk_secret123456" not in cleaned
    assert "gsk_anothersecret999" not in cleaned
    assert "[REDACTED]" in cleaned


def test_brand_profile_persistence(tmp_path):
    store_path = tmp_path / "local_brands.json"
    initial = load_brand_profiles(store_path)
    assert "TechNova" in initial
    assert initial["TechNova"]["industry"] == "Technology"
    assert initial["TechNova"]["target_audience"] == "Software developers and IT professionals"

    custom_profile = {
        "brand_name": "Acme Robotics",
        "industry": "Robotics",
        "target_audience": "Factory ops leaders",
        "brand_voice": "Direct and technical",
        "tone": "Pragmatic",
        "content_pillars": ["Automation", "ROI"],
        "preferred_channels": ["LinkedIn"],
        "avoid_guidelines": "No fluff",
        "primary_goal": "Book pilots",
    }
    save_brand_profile(store_path, custom_profile)
    reloaded = load_brand_profiles(store_path)
    assert "Acme Robotics" in reloaded
    assert reloaded["Acme Robotics"]["industry"] == "Robotics"


def test_unconfigured_memory_manager_fails_gracefully():
    for placeholder in ["", "   ", "your_hindsight_api_key_here", "YOUR_KEY_HERE"]:
        mgr = HindsightMemoryManager(api_key=placeholder)
        assert not mgr.is_configured()

    mgr = HindsightMemoryManager(api_key="")
    conn = mgr.check_connection()
    assert conn["ok"] is False
    assert "HINDSIGHT_API_KEY" in conn["error"]

    recall_res = mgr.recall_memories("TechNova Cloud", "best format")
    assert recall_res["ok"] is False
    assert recall_res["results"] == []


@patch("memory.Hindsight")
def test_hindsight_errors_and_timeouts_are_handled(mock_hindsight_cls):
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_hindsight_cls.return_value = mock_client

    mgr = HindsightMemoryManager(api_key="hsk_real_secret_key", timeout=15.0)

    mock_client.get_version.side_effect = UnauthorizedException(status=401, reason="Unauthorized")
    auth_res = mgr.check_connection()
    assert auth_res["ok"] is False
    assert "401" in auth_res["error"]
    assert "hsk_real_secret_key" not in auth_res["error"]

    mock_client.recall.side_effect = TimeoutError("timed out")
    timeout_res = mgr.recall_memories("TechNova Cloud", "query")
    assert timeout_res["ok"] is False
    assert "timed out" in timeout_res["error"].lower()

    mock_client.list_memories.side_effect = NotFoundException(status=404, reason="Not Found")
    nf_res = mgr.list_brand_memories("TechNova Cloud")
    assert nf_res["ok"] is False
    assert "404" in nf_res["error"]


@patch("memory.Hindsight")
def test_hindsight_sdk_retain_recall_reflect_list(mock_hindsight_cls):
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_hindsight_cls.return_value = mock_client

    mock_client.get_version.return_value = SimpleNamespace(api_version="1.3.2")
    mock_client.create_bank.return_value = SimpleNamespace(
        bank_id="contentmind-technova-cloud", name="TechNova Cloud"
    )
    mock_client.get_bank_config.return_value = {"enable_observations": True}
    mock_client.retain.return_value = SimpleNamespace(
        success=True, bank_id="contentmind-technova-cloud", items_count=1
    )
    mock_client.retain_batch.return_value = SimpleNamespace(
        success=True, bank_id="contentmind-technova-cloud", items_count=2
    )

    recall_item = SimpleNamespace(
        id="mem-1",
        text="LinkedIn Case Studies drive 4.6% engagement.",
        type="world",
        context="published_campaign:LinkedIn",
        tags=["published_content"],
        mentioned_at="2026-10-01",
        occurred_start="2026-10-01",
        metadata={},
    )
    mock_recall_resp = SimpleNamespace(
        results=[recall_item],
        to_prompt_string=lambda: "FACTS:\nLinkedIn Case Studies drive 4.6% engagement.",
    )
    mock_client.recall.return_value = mock_recall_resp

    mock_reflect_resp = SimpleNamespace(
        text="Prioritize technical LinkedIn Case Studies with concrete benchmarks.",
        based_on=SimpleNamespace(
            memories=[
                SimpleNamespace(
                    id="mem-1",
                    text="LinkedIn Case Studies drive 4.6% engagement.",
                    type="world",
                    context="campaign",
                    tags=[],
                )
            ]
        ),
    )
    mock_client.reflect.return_value = mock_reflect_resp

    mock_client.list_memories.return_value = SimpleNamespace(
        total=1,
        items=[
            SimpleNamespace(
                id="mem-1",
                text="LinkedIn Case Studies drive 4.6% engagement.",
                fact_type="world",
                context="campaign",
                var_date="2026-10-01",
                mentioned_at="2026-10-01",
                updated_at="2026-10-01",
                tags=["published_content"],
                entities="LinkedIn",
                state="valid",
            )
        ],
    )

    mgr = HindsightMemoryManager(api_key="hsk_test_key", base_url="https://api.hindsight.vectorize.io")
    assert mgr.check_connection()["ok"] is True

    profile = {"brand_name": "TechNova Cloud", "brand_voice": "Technical"}
    assert mgr.retain_brand_profile(profile)["ok"] is True
    mock_client.create_bank.assert_called_once()
    assert mgr.get_bank_configuration("TechNova Cloud")["config"]["enable_observations"] is True

    df = pd.DataFrame(
        [
            {
                "content_id": "CM-1",
                "brand_name": "TechNova Cloud",
                "publish_date": "2026-10-01",
                "title": "A",
                "channel": "LinkedIn",
                "content_format": "Case Study",
                "topic": "AI Automation",
                "funnel_stage": "Decision",
                "target_audience": "CTOs",
                "impressions": 1000,
                "clicks": 50,
                "likes": 40,
                "comments": 5,
                "shares": 5,
                "conversions": 10,
                "engagement_rate": 5.0,
                "ctr": 5.0,
                "campaign_notes": "Good",
            },
            {
                "content_id": "CM-2",
                "brand_name": "TechNova Cloud",
                "publish_date": "2026-10-02",
                "title": "B",
                "channel": "Blog",
                "content_format": "How-To Guide",
                "topic": "Cloud Security",
                "funnel_stage": "Consideration",
                "target_audience": "CISOs",
                "impressions": 1200,
                "clicks": 60,
                "likes": 30,
                "comments": 4,
                "shares": 6,
                "conversions": 8,
                "engagement_rate": 3.33,
                "ctr": 5.0,
                "campaign_notes": "Steady",
            },
        ]
    )
    batch_res = mgr.sync_content_history("TechNova Cloud", df)
    assert batch_res["ok"] is True
    assert batch_res["items_count"] == 2

    perf_res = mgr.retain_campaign_performance("TechNova Cloud", df)
    assert perf_res["ok"] is True

    fb_res = mgr.retain_feedback("TechNova Cloud", "Audience Preference", "Diagrams boost saves")
    assert fb_res["ok"] is True

    rec_res = mgr.recall_memories("TechNova Cloud", "What works on LinkedIn?")
    assert rec_res["ok"] is True
    assert len(rec_res["results"]) == 1

    ref_res = mgr.reflect_on_brand("TechNova Cloud", "What should we post?")
    assert ref_res["ok"] is True
    assert "Case Studies" in ref_res["text"]
    assert len(ref_res["based_on_facts"]) == 1

    list_res = mgr.list_brand_memories("TechNova Cloud")
    assert list_res["ok"] is True
    assert list_res["total"] == 1


@patch("memory.Hindsight")
def test_load_demo_data_prevents_duplicates(mock_hindsight_cls):
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_hindsight_cls.return_value = mock_client

    mock_client.create_bank.return_value = SimpleNamespace(
        bank_id="contentmind-technova", name="TechNova"
    )
    mock_client.retain.return_value = SimpleNamespace(
        success=True, bank_id="contentmind-technova", items_count=1
    )
    mock_client.list_documents.return_value = SimpleNamespace(
        items=[SimpleNamespace(id="TN-001")]
    )
    mock_client.retain_batch.return_value = SimpleNamespace(
        success=True, bank_id="contentmind-technova", items_count=1
    )

    mgr = HindsightMemoryManager(api_key="hsk_test_key")
    profile = {"brand_name": "TechNova", "brand_voice": "Professional, educational and simple"}
    demo_df = pd.DataFrame(
        [
            {
                "content_id": "TN-001",
                "brand_name": "TechNova",
                "publish_date": "2026-08-04",
                "title": "Existing Post",
                "channel": "LinkedIn",
                "content_format": "Programming Tip",
                "topic": "Python programming",
                "category": "Programming Tips",
                "funnel_stage": "Consideration",
                "impressions": 1000,
                "clicks": 50,
                "likes": 60,
                "comments": 5,
                "shares": 10,
                "conversions": 5,
                "engagement_rate": 7.5,
                "ctr": 5.0,
                "campaign_notes": "Great",
                "data_label": "Synthetic Demo Data",
            },
            {
                "content_id": "TN-002",
                "brand_name": "TechNova",
                "publish_date": "2026-08-08",
                "title": "New Post",
                "channel": "YouTube",
                "content_format": "Tutorial Video",
                "topic": "Artificial intelligence",
                "category": "Tutorial",
                "funnel_stage": "Consideration",
                "impressions": 2000,
                "clicks": 100,
                "likes": 120,
                "comments": 15,
                "shares": 25,
                "conversions": 12,
                "engagement_rate": 8.0,
                "ctr": 5.0,
                "campaign_notes": "Top video",
                "data_label": "Synthetic Demo Data",
            },
        ]
    )

    res = mgr.load_demo_data_to_hindsight("TechNova", profile, demo_df)
    assert res["ok"] is True
    assert res["imported_count"] == 1
    assert res["skipped_duplicates"] == 1
    assert mock_client.retain_batch.call_count == 1
    sent_items = mock_client.retain_batch.call_args.kwargs["items"]
    assert len(sent_items) == 1
    assert sent_items[0]["document_id"] == "TN-002"
    assert sent_items[0]["update_mode"] == "replace"


@patch("memory.Hindsight")
def test_comparison_feedback_persists_across_restarts(mock_hindsight_cls):
    # Simulate a persistent remote Hindsight store surviving app restarts
    remote_bank_store: dict[str, list[dict]] = {}

    class FakePersistentHindsight:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def retain(self, bank_id, content, **kwargs):
            remote_bank_store.setdefault(bank_id, []).append(
                {
                    "id": f"mem-{len(remote_bank_store.get(bank_id, [])) + 1}",
                    "text": content,
                    "context": kwargs.get("context", ""),
                    "tags": kwargs.get("tags", []),
                }
            )
            return SimpleNamespace(success=True, bank_id=bank_id, items_count=1)

        def recall(self, bank_id, query, **kwargs):
            items = [
                SimpleNamespace(
                    id=m["id"],
                    text=m["text"],
                    type="experience",
                    context=m["context"],
                    tags=m["tags"],
                    mentioned_at="2026-12-17",
                    occurred_start="2026-12-17",
                    metadata={},
                )
                for m in remote_bank_store.get(bank_id, [])
            ]
            return SimpleNamespace(
                results=items,
                to_prompt_string=lambda: "\n".join(i.text for i in items),
            )

    mock_hindsight_cls.side_effect = lambda **kwargs: FakePersistentHindsight(**kwargs)

    # Session 1: Retain comparison feedback and discard Session 1 manager
    session1_mgr = HindsightMemoryManager(api_key="hsk_test_key")
    fb_res = session1_mgr.retain_comparison_feedback(
        brand_name="TechNova",
        successful_recommendation="Python Asyncio Educational Carousel",
        unsuccessful_recommendation="Generic holiday discount post",
        updated_metrics="21,000 impressions, 6.9% ER",
        additional_feedback="Keep explanations simple for software developers",
    )
    assert fb_res["ok"] is True
    del session1_mgr

    # Session 2 (fresh instance simulating app restart): Recall persisted feedback
    session2_mgr = HindsightMemoryManager(api_key="hsk_test_key")
    recalled = session2_mgr.recall_memories("TechNova", "What feedback did we record?")
    assert recalled["ok"] is True
    assert len(recalled["results"]) == 1
    assert "Python Asyncio Educational Carousel" in recalled["results"][0]["text"]
    assert "Generic holiday discount post" in recalled["results"][0]["text"]
    assert "21,000 impressions, 6.9% ER" in recalled["results"][0]["text"]


def test_corrupted_brand_json_and_invalid_timeout(tmp_path):
    bad_json = tmp_path / "bad_brands.json"
    bad_json.write_text("{invalid json", encoding="utf-8")
    loaded = load_brand_profiles(bad_json)
    assert "TechNova" in loaded

    mgr_bad_timeout = HindsightMemoryManager(api_key="hsk_x", timeout=-5)
    assert mgr_bad_timeout.timeout == DEFAULT_HINDSIGHT_TIMEOUT


@patch("memory.Hindsight")
def test_brand_isolation_and_service_error(mock_hindsight_cls):
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_hindsight_cls.return_value = mock_client

    mock_client.retain.return_value = SimpleNamespace(success=True, bank_id="b", items_count=1)
    mgr = HindsightMemoryManager(api_key="hsk_test_key")

    mgr.retain_feedback("TechNova", "Rule", "Use Python examples")
    mgr.retain_feedback("GreenLeaf Wellness", "Rule", "Highlight eco packaging")

    bank_ids = [c.kwargs["bank_id"] for c in mock_client.retain.call_args_list]
    assert bank_ids == ["contentmind-technova", "contentmind-greenleaf-wellness"]

    mock_client.reflect.side_effect = ServiceException(status=503, reason="Service Unavailable")
    err_res = mgr.reflect_on_brand("TechNova", "Summary")
    assert err_res["ok"] is False
    assert "503" in err_res["error"]
