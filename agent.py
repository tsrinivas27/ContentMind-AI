"""Groq LLM Content Strategy Agent integrated with Hindsight persistent memory."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import pandas as pd
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)

from analytics import analyze_content_gaps, build_analytics_context_summary
from memory import (
    HindsightMemoryManager,
    _parse_timeout,
    format_brand_profile_memory,
    is_placeholder_key,
    sanitize_error_message,
)

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_TIMEOUT = 60.0

# Verified against https://console.groq.com/docs/models (Production Models)
SUPPORTED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]


def _parse_strategy_json(raw_text: str, use_memory: bool) -> dict[str, Any] | None:
    """Parse structured JSON recommendations from LLM output if valid."""
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None

    raw_ideas = parsed.get("ideas") or parsed.get("recommendations") or []
    normalized_ideas: list[dict[str, str]] = []
    if isinstance(raw_ideas, list):
        for idea in raw_ideas:
            if not isinstance(idea, dict):
                continue
            evidence = (
                str(idea.get("historical_evidence", "")).strip()
                if use_memory
                else "None (Memory OFF — stateless mode)"
            )
            normalized_ideas.append(
                {
                    "suggested_topic": str(idea.get("suggested_topic", "")).strip(),
                    "content_format": str(idea.get("content_format", "")).strip(),
                    "platform": str(idea.get("platform", "")).strip(),
                    "suggested_hook": str(idea.get("suggested_hook", "")).strip(),
                    "reason": str(idea.get("reason", "")).strip(),
                    "historical_evidence": evidence,
                }
            )

    guardrails = parsed.get("guardrails") or []
    if not isinstance(guardrails, list):
        guardrails = [str(guardrails)]

    raw_gaps = parsed.get("content_gaps") or [] if use_memory else []
    if not isinstance(raw_gaps, list):
        raw_gaps = [str(raw_gaps)]

    raw_avoid = parsed.get("strategies_to_avoid") or [] if use_memory else []
    if not isinstance(raw_avoid, list):
        raw_avoid = [str(raw_avoid)]

    raw_formats = parsed.get("recommended_formats") or []
    if not isinstance(raw_formats, list):
        raw_formats = [str(raw_formats)]

    raw_rep = parsed.get("repetition_guardrails") or [] if use_memory else []
    if not isinstance(raw_rep, list):
        raw_rep = [str(raw_rep)]

    raw_plan = parsed.get("seven_day_plan") or []
    normalized_plan: list[dict[str, str]] = []
    if isinstance(raw_plan, list):
        for idx, item in enumerate(raw_plan, start=1):
            if not isinstance(item, dict):
                continue
            normalized_plan.append(
                {
                    "day": str(item.get("day") or f"Day {idx}").strip(),
                    "platform": str(item.get("platform", "")).strip(),
                    "content_format": str(item.get("content_format", "")).strip(),
                    "topic": str(item.get("topic", "")).strip(),
                    "title": str(item.get("title", "")).strip(),
                    "hook": str(item.get("hook", "")).strip(),
                    "funnel_stage": str(item.get("funnel_stage", "")).strip(),
                    "rationale": str(item.get("rationale", "")).strip(),
                }
            )

    return {
        "strategy_summary": str(parsed.get("strategy_summary", "")).strip(),
        "guardrails": [str(g).strip() for g in guardrails if str(g).strip()],
        "recommended_formats": [str(f).strip() for f in raw_formats if str(f).strip()],
        "repetition_guardrails": [str(r).strip() for r in raw_rep if str(r).strip()],
        "content_gaps": [str(g).strip() for g in raw_gaps if str(g).strip()],
        "strategies_to_avoid": [str(a).strip() for a in raw_avoid if str(a).strip()],
        "ideas": normalized_ideas,
        "seven_day_plan": normalized_plan,
    }


def _structured_to_markdown(structured: dict[str, Any]) -> str:
    """Render structured strategy JSON into clean readable markdown."""
    parts: list[str] = []
    if structured.get("strategy_summary"):
        parts.append(f"### Strategic Direction\n{structured['strategy_summary']}")

    if structured.get("recommended_formats"):
        parts.append(
            "### Recommended High-Performing Formats\n"
            + "\n".join(f"- {fmt}" for fmt in structured["recommended_formats"])
        )

    ideas = structured.get("ideas") or []
    if ideas:
        parts.append("### Content Recommendations")
        for idx, idea in enumerate(ideas, start=1):
            parts.append(
                f"**{idx}. {idea.get('suggested_topic', 'Content Idea')}**\n"
                f"- **Platform:** {idea.get('platform', '')} | **Format:** {idea.get('content_format', '')}\n"
                f"- **Suggested Hook:** {idea.get('suggested_hook', '')}\n"
                f"- **Reason for Recommendation:** {idea.get('reason', '')}\n"
                f"- **Relevant Historical Evidence:** {idea.get('historical_evidence', '')}"
            )

    seven_day = structured.get("seven_day_plan") or []
    if seven_day:
        parts.append("### Seven-Day Content Plan")
        for day_item in seven_day:
            parts.append(
                f"- **{day_item.get('day', '')}** ({day_item.get('platform', '')} · {day_item.get('content_format', '')} · {day_item.get('funnel_stage', '')}): "
                f"**{day_item.get('title', '')}** — {day_item.get('hook', '')}"
            )

    if structured.get("repetition_guardrails"):
        parts.append(
            "### Repetition Guardrails\n"
            + "\n".join(f"- {r}" for r in structured["repetition_guardrails"])
        )

    if structured.get("content_gaps"):
        parts.append("### Content Gaps\n" + "\n".join(f"- {g}" for g in structured["content_gaps"]))

    if structured.get("strategies_to_avoid"):
        parts.append(
            "### Previously Unsuccessful Strategies to Avoid\n"
            + "\n".join(f"- {a}" for a in structured["strategies_to_avoid"])
        )

    guardrails = structured.get("guardrails") or []
    if guardrails:
        parts.append("### Brand Guardrails & Metrics\n" + "\n".join(f"- {g}" for g in guardrails))

    return "\n\n".join(parts)


class ContentStrategyAgent:
    """AI Content Strategy Agent combining Groq LLM reasoning with Hindsight memory."""

    def __init__(
        self,
        groq_api_key: str | None = None,
        model: str | None = None,
        memory_manager: HindsightMemoryManager | None = None,
        timeout: float | None = None,
    ) -> None:
        self.groq_api_key = (
            groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "")
        ).strip()
        self.model = (
            model if model is not None else os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        ).strip() or DEFAULT_GROQ_MODEL
        self.timeout = _parse_timeout(
            timeout if timeout is not None else os.getenv("GROQ_TIMEOUT", DEFAULT_GROQ_TIMEOUT),
            default=DEFAULT_GROQ_TIMEOUT,
        )
        self.memory_manager = memory_manager or HindsightMemoryManager()

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Groq API key is available."""
        return not is_placeholder_key(self.groq_api_key)

    def _format_groq_exception(self, exc: Exception) -> str:
        """Convert Groq SDK exceptions into safe, user-friendly error messages."""
        if isinstance(exc, AuthenticationError):
            raw = "Groq authentication failed (401). Verify your GROQ_API_KEY."
        elif isinstance(exc, RateLimitError):
            raw = "Groq API rate limit reached (429). Please wait a moment and try again."
        elif isinstance(exc, APITimeoutError):
            raw = f"Groq API request timed out after {self.timeout:.0f}s."
        elif isinstance(exc, APIConnectionError):
            raw = f"Could not connect to Groq API: {exc}"
        elif isinstance(exc, BadRequestError):
            raw = f"Groq rejected the request (400) for model '{self.model}': {exc}"
        elif isinstance(exc, APIStatusError):
            raw = f"Groq API error ({exc.status_code}): {exc.message}"
        else:
            raw = f"Groq API error: {exc}"
        return sanitize_error_message(raw, self.groq_api_key)

    def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.5,
        max_tokens: int = 2000,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        """Execute a chat completion request against the Groq API."""
        if not self.is_configured():
            return {
                "ok": False,
                "content": "",
                "error": "GROQ_API_KEY is not configured. Add it to your .env file or Settings page.",
            }

        try:
            client = Groq(api_key=self.groq_api_key, timeout=self.timeout)
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            completion = client.chat.completions.create(**kwargs)
            text = completion.choices[0].message.content or ""
            return {
                "ok": True,
                "content": text,
                "model": self.model,
            }
        except Exception as exc:
            return {
                "ok": False,
                "content": "",
                "error": self._format_groq_exception(exc),
            }

    def _gather_hindsight_context(
        self,
        brand_name: str,
        query: str,
        reflect_query: str,
    ) -> dict[str, Any]:
        """Retrieve relevant Hindsight recall results and a synthesized reflection."""
        if not self.memory_manager.is_configured():
            return {
                "ok": False,
                "error": "HINDSIGHT_API_KEY is not configured.",
                "bank_id": "",
                "recalled_memories": [],
                "recall_prompt_context": "",
                "reflection_text": "",
                "reflection_facts": [],
            }

        recall_res = self.memory_manager.recall_memories(
            brand_name=brand_name,
            query=query,
            budget="mid",
            max_tokens=2048,
        )
        reflect_res = self.memory_manager.reflect_on_brand(
            brand_name=brand_name,
            query=reflect_query,
            budget="low",
            include_facts=True,
        )

        errors = [err for err in [recall_res.get("error"), reflect_res.get("error")] if err]

        return {
            "ok": recall_res.get("ok", False) or reflect_res.get("ok", False),
            "error": " | ".join(errors) if errors else "",
            "bank_id": recall_res.get("bank_id") or reflect_res.get("bank_id", ""),
            "recalled_memories": recall_res.get("results", []),
            "recall_prompt_context": recall_res.get("prompt_context", ""),
            "reflection_text": reflect_res.get("text", ""),
            "reflection_facts": reflect_res.get("based_on_facts", []),
        }

    def generate_strategy(
        self,
        brand_profile: dict[str, Any],
        brand_df: pd.DataFrame,
        campaign_goal: str,
        target_channel: str,
        funnel_stage: str = "Consideration",
        additional_notes: str = "",
        use_memory: bool = True,
        target_audience: str = "",
        num_ideas: int = 3,
        include_seven_day_plan: bool = True,
    ) -> dict[str, Any]:
        """Generate a personalized content strategy with structured idea cards and optional 7-day plan."""
        brand_name = str(brand_profile.get("brand_name", "Brand"))
        idea_count = max(1, min(int(num_ideas), 6))
        audience_label = target_audience.strip() or (
            str(brand_profile.get("target_audience", "")) if use_memory else "Target B2B/B2C buyers"
        )

        memory_context: dict[str, Any] = {
            "recalled_memories": [],
            "reflection_text": "",
            "reflection_facts": [],
            "bank_id": "",
            "error": "",
        }

        seven_day_schema_block = (
            '  "seven_day_plan": [\n'
            "    {\n"
            '      "day": "Day 1",\n'
            f'      "platform": "{target_channel}",\n'
            '      "content_format": "High-performing format",\n'
            '      "topic": "Specific non-repetitive topic",\n'
            '      "title": "Working title for the post",\n'
            '      "hook": "Opening hook",\n'
            f'      "funnel_stage": "{funnel_stage}",\n'
            '      "rationale": "How this builds on the 7-day arc and historical winners"\n'
            "    }\n"
            "  ]\n"
            if include_seven_day_plan
            else '  "seven_day_plan": []\n'
        )
        seven_day_instruction = (
            "Include exactly 7 sequential entries (Day 1 through Day 7) in `seven_day_plan` with varied topics and no unnecessary repetition."
            if include_seven_day_plan
            else "Leave `seven_day_plan` as an empty array []."
        )

        json_schema_instructions = (
            f"Return valid JSON only with this exact structure and {idea_count} items in `ideas`. {seven_day_instruction}\n"
            "{\n"
            '  "strategy_summary": "2-3 sentence strategic direction",\n'
            '  "recommended_formats": ["Top format 1 with why it wins", "Top format 2"],\n'
            '  "repetition_guardrails": ["Recent topic/angle to avoid repeating 1", "Recent angle 2"],\n'
            '  "guardrails": ["guardrail or KPI 1", "guardrail or KPI 2"],\n'
            '  "content_gaps": ["content gap 1 from historical data", "content gap 2"],\n'
            '  "strategies_to_avoid": ["unsuccessful past tactic 1 to avoid", "unsuccessful tactic 2"],\n'
            '  "ideas": [\n'
            "    {\n"
            '      "suggested_topic": "Specific topic or title",\n'
            '      "content_format": "Format such as Educational Carousel, Tutorial Video, Programming Tip",\n'
            f'      "platform": "{target_channel}",\n'
            '      "suggested_hook": "Compelling opening hook tailored to the audience",\n'
            '      "reason": "Why this fits the campaign goal and audience",\n'
            '      "historical_evidence": "Specific past campaign metric, feedback, or Hindsight fact (or None if Memory OFF)"\n'
            "    }\n"
            "  ],\n"
            f"{seven_day_schema_block}"
            "}"
        )

        if use_memory:
            recall_query = (
                f"Content strategy for {brand_name} on {target_channel} ({funnel_stage} stage) "
                f"targeting {audience_label}: {campaign_goal}. Past performance, brand voice, "
                "content gaps, unsuccessful posts, recent titles to avoid repeating, and feedback."
            )
            reflect_query = (
                f"Based on what we remember about {brand_name}'s brand voice, audience reactions, "
                f"winning and unsuccessful campaigns, content gaps, recent posts, and team feedback, what content angles, "
                f"high-performing formats, repetition guardrails, and strategies to avoid should guide a {funnel_stage} campaign on {target_channel} "
                f"targeting {audience_label} for goal: {campaign_goal}?"
            )
            memory_context = self._gather_hindsight_context(
                brand_name=brand_name,
                query=recall_query,
                reflect_query=reflect_query,
            )

            analytics_summary = build_analytics_context_summary(brand_df)
            profile_text = format_brand_profile_memory(brand_profile)

            recalled_block = memory_context.get("recall_prompt_context") or "No Hindsight memories recalled yet."
            reflection_block = memory_context.get("reflection_text") or "No Hindsight reflection available yet."

            system_prompt = (
                "You are ContentMind AI, a senior content strategist with persistent memory.\n"
                "Ground every recommendation in the brand's Hindsight memories, synthesized reflection, "
                "brand voice rules, and campaign analytics. Recommend high-performing formats, avoid unnecessary repetition "
                "of recent titles/topics, and cite ONLY real observed metrics or facts from context—"
                "never invent improvement percentages. Populate `content_gaps`, `strategies_to_avoid`, and `repetition_guardrails` from history. Output strict JSON."
            )
            user_prompt = (
                f"=== CAMPAIGN BRIEF ===\n"
                f"Brand: {brand_name}\n"
                f"Campaign Goal: {campaign_goal}\n"
                f"Platform: {target_channel}\n"
                f"Funnel Stage: {funnel_stage}\n"
                f"Target Audience: {audience_label}\n"
                f"Number of Content Ideas: {idea_count}\n"
                f"Additional Notes: {additional_notes or 'None'}\n\n"
                f"=== BRAND PROFILE ===\n{profile_text}\n\n"
                f"=== HINDSIGHT REFLECTION (SYNTHESIZED LEARNINGS) ===\n{reflection_block}\n\n"
                f"=== HINDSIGHT RECALLED MEMORIES ===\n{recalled_block}\n\n"
                f"=== CAMPAIGN ANALYTICS SNAPSHOT ===\n{analytics_summary}\n\n"
                f"{json_schema_instructions}"
            )
        else:
            # Strictly stateless: no Hindsight calls, no campaign history, no stored brand voice/feedback
            system_prompt = (
                "You are a helpful marketing strategist answering without access to historical "
                "brand memory, past campaign metrics, or stored audience feedback. Output strict JSON."
            )
            user_prompt = (
                f"Create a content strategy for a brand with the following current request only:\n"
                f"- Brand Name: {brand_name}\n"
                f"- Industry: {brand_profile.get('industry', 'General')}\n"
                f"- Campaign Goal: {campaign_goal}\n"
                f"- Platform: {target_channel}\n"
                f"- Funnel Stage: {funnel_stage}\n"
                f"- Target Audience: {audience_label}\n"
                f"- Number of Content Ideas: {idea_count}\n"
                f"- Additional Notes: {additional_notes or 'None'}\n\n"
                f"Set `historical_evidence` to \"None (Memory OFF — stateless mode)\" for every idea, "
                f"and set `content_gaps`, `strategies_to_avoid`, and `repetition_guardrails` to empty arrays [].\n\n"
                f"{json_schema_instructions}"
            )

        llm_res = self._call_groq(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.5,
            max_tokens=3200 if include_seven_day_plan else 2000,
            json_mode=True,
        )
        raw_content = llm_res.get("content", "")
        structured = _parse_strategy_json(raw_content, use_memory=use_memory) if llm_res.get("ok") else None
        rendered_markdown = _structured_to_markdown(structured) if structured else raw_content

        return {
            "ok": llm_res["ok"],
            "content": rendered_markdown,
            "structured": structured,
            "error": llm_res.get("error", ""),
            "model": llm_res.get("model", self.model),
            "use_memory": use_memory,
            "memory_context": memory_context,
            "computed_gaps": analyze_content_gaps(brand_df, brand_profile=brand_profile) if use_memory else None,
        }

    def compare_memory_on_off(
        self,
        brand_profile: dict[str, Any],
        brand_df: pd.DataFrame,
        campaign_goal: str,
        target_channel: str,
        funnel_stage: str = "Consideration",
        additional_notes: str = "",
        target_audience: str = "",
        num_ideas: int = 3,
    ) -> dict[str, Any]:
        """Run the same brief with Memory ON vs Memory OFF for side-by-side comparison."""
        with_memory = self.generate_strategy(
            brand_profile=brand_profile,
            brand_df=brand_df,
            campaign_goal=campaign_goal,
            target_channel=target_channel,
            funnel_stage=funnel_stage,
            additional_notes=additional_notes,
            use_memory=True,
            target_audience=target_audience,
            num_ideas=num_ideas,
            include_seven_day_plan=False,
        )
        without_memory = self.generate_strategy(
            brand_profile=brand_profile,
            brand_df=brand_df,
            campaign_goal=campaign_goal,
            target_channel=target_channel,
            funnel_stage=funnel_stage,
            additional_notes=additional_notes,
            use_memory=False,
            target_audience=target_audience,
            num_ideas=num_ideas,
            include_seven_day_plan=False,
        )
        return {
            "with_memory": with_memory,
            "without_memory": without_memory,
        }

    def generate_gap_recommendations(
        self,
        brand_profile: dict[str, Any],
        brand_df: pd.DataFrame,
        use_memory: bool = True,
    ) -> dict[str, Any]:
        """Generate prioritized content gap recommendations using analytics + Hindsight."""
        brand_name = str(brand_profile.get("brand_name", "Brand"))
        gaps = analyze_content_gaps(brand_df, brand_profile=brand_profile)
        analytics_summary = build_analytics_context_summary(brand_df)

        memory_context: dict[str, Any] = {
            "recalled_memories": [],
            "reflection_text": "",
            "error": "",
        }
        if use_memory:
            memory_context = self._gather_hindsight_context(
                brand_name=brand_name,
                query=(
                    f"Content topics, formats, channels, and audience pain points for {brand_name}. "
                    "What topics performed well and what gaps or requests came from feedback?"
                ),
                reflect_query=(
                    f"Where are the highest-leverage content gaps for {brand_name} considering "
                    "its brand goals, audience preferences, and past campaign outcomes?"
                ),
            )

        underperf_formats_str = (
            ", ".join(
                f"{u['content_format']} ({u['avg_engagement_rate']}% ER across {u['posts']} posts)"
                for u in gaps.get("underperforming_formats", [])
            )
            or "None"
        )

        system_prompt = (
            "You are ContentMind AI's Content Gap Strategist. Analyze quantitative coverage gaps, "
            "unexplored topics, underperforming formats, and qualitative Hindsight memory to recommend "
            "the highest-ROI content pieces to create next."
        )
        user_prompt = (
            f"Brand: {brand_name}\n"
            f"Primary Goal: {brand_profile.get('primary_goal', '')}\n\n"
            f"=== GAP ANALYSIS DATA ===\n"
            f"- Unexplored Topics: {', '.join(gaps.get('unexplored_topics', [])) or 'None'}\n"
            f"- Low-Coverage Topics: {', '.join(gaps.get('low_coverage_topics', [])) or 'None'}\n"
            f"- Underperforming Formats: {underperf_formats_str}\n"
            f"- Missing Channels: {', '.join(gaps['missing_channels']) or 'None'}\n"
            f"- Missing Formats: {', '.join(gaps['missing_formats']) or 'None'}\n"
            f"- Missing Funnel Stages: {', '.join(gaps['missing_funnel_stages']) or 'None'}\n"
            f"- Underrepresented Funnel Stages: {', '.join(gaps['underrepresented_funnel_stages']) or 'None'}\n"
            f"- Opportunity Signals: {chr(10).join(gaps.get('new_opportunities', [])) or 'None'}\n"
            f"- High-Opportunity Signals: {chr(10).join(gaps['high_opportunity_areas']) or 'None'}\n\n"
            f"=== ANALYTICS SUMMARY ===\n{analytics_summary}\n\n"
            f"=== HINDSIGHT REFLECTION ===\n{memory_context.get('reflection_text') or 'Not available'}\n\n"
            f"=== HINDSIGHT RECALLED MEMORIES ===\n{memory_context.get('recall_prompt_context') or 'Not available'}\n\n"
            f"Recommend:\n"
            f"1. **Top 3 High-Priority Gaps to Close** (unexplored topics & funnel gaps tied to metrics & memory)\n"
            f"2. **4 Ready-to-Produce Content Briefs** filling those gaps (Title, Channel, Format, Funnel Stage, Hook)\n"
            f"3. **Underperforming Formats to Deprioritize or Rework** based on past low-performing patterns"
        )

        llm_res = self._call_groq(system_prompt=system_prompt, user_prompt=user_prompt)
        return {
            "ok": llm_res["ok"],
            "content": llm_res.get("content", ""),
            "error": llm_res.get("error", ""),
            "gaps": gaps,
            "memory_context": memory_context,
        }
