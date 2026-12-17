r"""Live integration verification script for Hindsight Cloud and Groq API.

Run this after adding your real HINDSIGHT_API_KEY and GROQ_API_KEY to .env:
    .\.venv\Scripts\python.exe verify_integrations.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

from agent import ContentStrategyAgent
from analytics import filter_by_brand, load_content_data
from memory import HindsightMemoryManager, brand_to_bank_id, load_brand_profiles

BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    load_dotenv(BASE_DIR / ".env")

    memory = HindsightMemoryManager()
    agent = ContentStrategyAgent(memory_manager=memory)

    print("=== ContentMind AI Live Integration Verification ===")
    print(f"Hindsight Base URL : {memory.base_url}")
    print(f"Hindsight Key Set  : {'Yes' if memory.is_configured() else 'No'}")
    print(f"Groq Key Set       : {'Yes' if agent.is_configured() else 'No'}")
    print(f"Groq Model         : {agent.model}")

    if not memory.is_configured() or not agent.is_configured():
        print("\n[BLOCKED] Configure HINDSIGHT_API_KEY and GROQ_API_KEY in .env before running live verification.")
        return 1

    print("\n1. Testing Hindsight Cloud connection...")
    ver = memory.check_connection()
    if not ver.get("ok"):
        print(f"   [FAIL] {ver.get('error')}")
        return 1
    print(f"   [PASS] Connected to Hindsight API v{ver.get('api_version')}")

    profiles = load_brand_profiles(BASE_DIR / "data" / "local_brands.json")
    df = load_content_data(BASE_DIR / "data" / "sample_content.csv")

    brand_a = "TechNova"
    brand_b = "GreenLeaf Wellness"
    profile_a = profiles[brand_a]
    profile_b = profiles[brand_b]
    df_a = filter_by_brand(df, brand_a)

    print(f"\n2. Creating/configuring isolated bank and retaining Brand Profile ({brand_to_bank_id(brand_a)})...")
    p_res = memory.retain_brand_profile(profile_a)
    if not p_res.get("ok"):
        print(f"   [FAIL] {p_res.get('error')}")
        return 1
    print(f"   [PASS] Retained brand profile in {p_res.get('bank_id')}")

    print(f"\n3. Retaining published content history + campaign performance for {brand_a}...")
    h_res = memory.sync_content_history(brand_a, df_a)
    perf_res = memory.retain_campaign_performance(brand_a, df_a)
    if not h_res.get("ok") or not perf_res.get("ok"):
        print(f"   [FAIL] {h_res.get('error') or perf_res.get('error')}")
        return 1
    print(f"   [PASS] Retained {h_res.get('items_count')} content items + campaign performance summary")

    print("\n4. Retaining user feedback...")
    fb_res = memory.retain_feedback(
        brand_name=brand_a,
        feedback_type="Audience Preference",
        summary="LinkedIn technical architecture diagrams consistently outperform stock graphics.",
        outcome="Always pair Decision-stage LinkedIn Case Studies with a concrete architecture diagram.",
        extra_tags=["linkedin", "case_study"],
    )
    if not fb_res.get("ok"):
        print(f"   [FAIL] {fb_res.get('error')}")
        return 1
    print("   [PASS] Retained feedback")

    print(f"\n5. Verifying brand isolation ({brand_to_bank_id(brand_b)})...")
    b_bank = memory.ensure_brand_bank(profile_b)
    if not b_bank.get("ok"):
        print(f"   [FAIL] {b_bank.get('error')}")
        return 1
    print(f"   [PASS] Separate bank ready: {b_bank.get('bank_id')}")

    print("\n6. Testing recall(), reflect(), and list_memories()...")
    rec = memory.recall_memories(brand_a, "What works best on LinkedIn for TechNova Cloud?")
    ref = memory.reflect_on_brand(brand_a, "Summarize key learnings and editorial guardrails for TechNova Cloud.")
    lst = memory.list_brand_memories(brand_a, limit=10)
    if not rec.get("ok") or not ref.get("ok") or not lst.get("ok"):
        print(f"   [FAIL] {rec.get('error') or ref.get('error') or lst.get('error')}")
        return 1
    print(f"   [PASS] recall={len(rec.get('results', []))} results | list={lst.get('total')} total units")
    print(f"   [PASS] reflect preview: {ref.get('text', '')[:160]}...")

    print("\n7. Testing Groq LLM Memory ON vs Memory OFF comparison...")
    cmp_res = agent.compare_memory_on_off(
        brand_profile=profile_a,
        brand_df=df_a,
        campaign_goal="Drive enterprise demo requests from DevOps Leads",
        target_channel="LinkedIn",
        funnel_stage="Decision",
    )
    if not cmp_res["with_memory"].get("ok") or not cmp_res["without_memory"].get("ok"):
        print(
            f"   [FAIL] {cmp_res['with_memory'].get('error') or cmp_res['without_memory'].get('error')}"
        )
        return 1
    print("   [PASS] Memory ON & Memory OFF strategies generated successfully via Groq!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
