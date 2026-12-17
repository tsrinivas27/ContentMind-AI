"""Unit tests for ContentStrategyAgent (Groq + Hindsight Memory ON/OFF)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pandas as pd
from groq import APITimeoutError, AuthenticationError, RateLimitError

from agent import ContentStrategyAgent, _parse_strategy_json
from memory import HindsightMemoryManager


def _sample_profile() -> dict:
    return {
        "brand_name": "TechNova Cloud",
        "industry": "Cloud SaaS",
        "target_audience": "DevOps Leads",
        "brand_voice": "SECRET_VOICE_MARKER Technical and direct",
        "tone": "Analytical",
        "content_pillars": ["Cloud Security"],
        "preferred_channels": ["LinkedIn"],
        "avoid_guidelines": "SECRET_AVOID_MARKER Never use buzzwords",
        "primary_goal": "Drive demos",
    }


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "content_id": "CM-001",
                "brand_name": "TechNova Cloud",
                "publish_date": pd.Timestamp("2026-09-04"),
                "title": "SECRET_HISTORICAL_POST_TITLE FinServe Case Study",
                "channel": "LinkedIn",
                "content_format": "Case Study",
                "topic": "Customer Stories",
                "funnel_stage": "Decision",
                "target_audience": "DevOps Leads",
                "impressions": 10000,
                "clicks": 500,
                "likes": 300,
                "comments": 50,
                "shares": 50,
                "conversions": 25,
                "engagement_rate": 4.0,
                "ctr": 5.0,
                "campaign_notes": "SECRET_NOTES_MARKER Architecture diagram worked well",
            }
        ]
    )


def test_agent_missing_groq_key():
    mem = HindsightMemoryManager(api_key="")
    agent = ContentStrategyAgent(groq_api_key="", memory_manager=mem)
    assert not agent.is_configured()
    res = agent.generate_strategy(
        brand_profile=_sample_profile(),
        brand_df=_sample_df(),
        campaign_goal="Demos",
        target_channel="LinkedIn",
        funnel_stage="Decision",
        use_memory=False,
    )
    assert res["ok"] is False
    assert "GROQ_API_KEY" in res["error"]


@patch("agent.Groq")
def test_groq_error_and_timeout_handling(mock_groq_cls):
    mock_groq = MagicMock()
    mock_groq_cls.return_value = mock_groq
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    mock_groq.chat.completions.create.side_effect = APITimeoutError(request=req)
    agent = ContentStrategyAgent(groq_api_key="gsk_secret_key_value", timeout=12.0)
    res_timeout = agent.generate_strategy(
        brand_profile=_sample_profile(),
        brand_df=_sample_df(),
        campaign_goal="Demos",
        target_channel="LinkedIn",
        funnel_stage="Decision",
        use_memory=False,
    )
    assert res_timeout["ok"] is False
    assert "timed out" in res_timeout["error"].lower()
    assert "gsk_secret_key_value" not in res_timeout["error"]

    resp = httpx.Response(401, request=req)
    mock_groq.chat.completions.create.side_effect = AuthenticationError(
        message="Invalid API Key gsk_secret_key_value", response=resp, body=None
    )
    res_auth = agent.generate_strategy(
        brand_profile=_sample_profile(),
        brand_df=_sample_df(),
        campaign_goal="Demos",
        target_channel="LinkedIn",
        funnel_stage="Decision",
        use_memory=False,
    )
    assert res_auth["ok"] is False
    assert "401" in res_auth["error"]
    assert "gsk_secret_key_value" not in res_auth["error"]

    mock_groq.chat.completions.create.side_effect = RateLimitError(
        message="Rate limit exceeded", response=httpx.Response(429, request=req), body=None
    )
    res_rate = agent.generate_strategy(
        brand_profile=_sample_profile(),
        brand_df=_sample_df(),
        campaign_goal="Demos",
        target_channel="LinkedIn",
        funnel_stage="Decision",
        use_memory=False,
    )
    assert res_rate["ok"] is False
    assert "429" in res_rate["error"]


def test_strategy_json_fenced_and_invalid_fallback():
    fenced = (
        '```json\n{"strategy_summary":"Test",'
        '"recommended_formats":["Tutorial Video"],'
        '"repetition_guardrails":["Avoid repeating Asyncio intro"],'
        '"ideas":[{"suggested_topic":"A","content_format":"Video","platform":"YouTube","suggested_hook":"H","reason":"R","historical_evidence":"E"}],'
        '"seven_day_plan":[{"day":"Day 1","platform":"YouTube","content_format":"Tutorial Video","topic":"RAG","title":"Build RAG","hook":"Hook","funnel_stage":"Consideration","rationale":"Top format"}]}\n```'
    )
    parsed = _parse_strategy_json(fenced, use_memory=True)
    assert parsed is not None
    assert parsed["ideas"][0]["suggested_topic"] == "A"
    assert parsed["recommended_formats"] == ["Tutorial Video"]
    assert parsed["repetition_guardrails"] == ["Avoid repeating Asyncio intro"]
    assert len(parsed["seven_day_plan"]) == 1
    assert parsed["seven_day_plan"][0]["day"] == "Day 1"
    assert _parse_strategy_json("Plain markdown response", use_memory=True) is None


@patch("agent.Groq")
def test_memory_off_excludes_all_historical_context(mock_groq_cls):
    mock_groq = MagicMock()
    mock_groq_cls.return_value = mock_groq
    mock_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Stateless Strategy"))]
    )

    mock_mem = MagicMock(spec=HindsightMemoryManager)
    agent = ContentStrategyAgent(groq_api_key="gsk_test", memory_manager=mock_mem)
    res = agent.generate_strategy(
        brand_profile=_sample_profile(),
        brand_df=_sample_df(),
        campaign_goal="Demos",
        target_channel="LinkedIn",
        funnel_stage="Decision",
        use_memory=False,
    )
    assert res["ok"] is True
    mock_mem.recall_memories.assert_not_called()
    mock_mem.reflect_on_brand.assert_not_called()

    sent_messages = mock_groq.chat.completions.create.call_args.kwargs["messages"]
    combined_prompt = "\n".join(m["content"] for m in sent_messages)
    assert "SECRET_HISTORICAL_POST_TITLE" not in combined_prompt
    assert "SECRET_NOTES_MARKER" not in combined_prompt
    assert "SECRET_VOICE_MARKER" not in combined_prompt
    assert "SECRET_AVOID_MARKER" not in combined_prompt


@patch("agent.Groq")
def test_structured_strategy_recommendations_memory_on_vs_off(mock_groq_cls):
    mock_groq = MagicMock()
    mock_groq_cls.return_value = mock_groq
    mock_groq.chat.completions.create.side_effect = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"strategy_summary":"Focus on technical proof.",'
                            '"guardrails":["Include real benchmarks"],'
                            '"content_gaps":["Missing YouTube API development tutorials"],'
                            '"strategies_to_avoid":["Generic promotional posts got <1.3% ER"],'
                            '"ideas":[{"suggested_topic":"Zero-Trust Rollout",'
                            '"content_format":"Case Study",'
                            '"platform":"LinkedIn",'
                            '"suggested_hook":"How FinServe cut latency 42%",'
                            '"reason":"Matches DevOps buyers",'
                            '"historical_evidence":"CM-001 achieved 4.47% ER"}]}'
                        )
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"strategy_summary":"Generic outreach.",'
                            '"guardrails":["Post consistently"],'
                            '"content_gaps":["Should be stripped"],'
                            '"strategies_to_avoid":["Should be stripped"],'
                            '"ideas":[{"suggested_topic":"Cloud Tips",'
                            '"content_format":"Carousel",'
                            '"platform":"LinkedIn",'
                            '"suggested_hook":"5 cloud tips",'
                            '"reason":"General best practice",'
                            '"historical_evidence":"Should be overridden"}]}'
                        )
                    )
                )
            ]
        ),
    ]

    mock_mem = MagicMock(spec=HindsightMemoryManager)
    mock_mem.is_configured.return_value = True
    mock_mem.recall_memories.return_value = {
        "ok": True,
        "bank_id": "contentmind-technova-cloud",
        "results": [{"id": "1", "text": "Diagrams double saves", "type": "world"}],
        "prompt_context": "FACTS: Diagrams double saves",
    }
    mock_mem.reflect_on_brand.return_value = {
        "ok": True,
        "bank_id": "contentmind-technova-cloud",
        "text": "Use technical case studies with concrete benchmarks.",
        "based_on_facts": [],
    }

    agent = ContentStrategyAgent(groq_api_key="gsk_test", memory_manager=mock_mem)
    cmp_res = agent.compare_memory_on_off(
        brand_profile=_sample_profile(),
        brand_df=_sample_df(),
        campaign_goal="Increase enterprise demos",
        target_channel="LinkedIn",
        funnel_stage="Decision",
        target_audience="VP Engineering",
        num_ideas=1,
    )

    on_res = cmp_res["with_memory"]
    off_res = cmp_res["without_memory"]
    assert on_res["ok"] is True
    assert on_res["structured"]["ideas"][0]["suggested_topic"] == "Zero-Trust Rollout"
    assert on_res["structured"]["ideas"][0]["historical_evidence"] == "CM-001 achieved 4.47% ER"
    assert on_res["structured"]["content_gaps"] == ["Missing YouTube API development tutorials"]
    assert on_res["structured"]["strategies_to_avoid"] == ["Generic promotional posts got <1.3% ER"]
    assert on_res["computed_gaps"] is not None
    assert "Zero-Trust Rollout" in on_res["content"]

    assert off_res["ok"] is True
    assert off_res["structured"]["ideas"][0]["historical_evidence"] == "None (Memory OFF — stateless mode)"
    assert off_res["structured"]["content_gaps"] == []
    assert off_res["structured"]["strategies_to_avoid"] == []
    assert off_res["computed_gaps"] is None

    # Both panels must use the exact same model and generation settings
    calls = mock_groq.chat.completions.create.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["model"] == calls[1].kwargs["model"]
    assert calls[0].kwargs["temperature"] == calls[1].kwargs["temperature"]
    assert calls[0].kwargs["max_tokens"] == calls[1].kwargs["max_tokens"]
    assert calls[0].kwargs["response_format"] == calls[1].kwargs["response_format"]


@patch("agent.Groq")
def test_gap_recommendations(mock_groq_cls):
    mock_groq = MagicMock()
    mock_groq_cls.return_value = mock_groq
    mock_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Close Awareness & Retention gaps"))]
    )

    mock_mem = MagicMock(spec=HindsightMemoryManager)
    mock_mem.is_configured.return_value = False

    agent = ContentStrategyAgent(groq_api_key="gsk_test", memory_manager=mock_mem)
    res = agent.generate_gap_recommendations(_sample_profile(), _sample_df(), use_memory=True)
    assert res["ok"] is True
    assert "Awareness" in res["gaps"]["missing_funnel_stages"]
