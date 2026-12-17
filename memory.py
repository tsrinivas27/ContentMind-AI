"""Hindsight Cloud memory integration and persistent brand profile storage for ContentMind AI."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import aiohttp
import pandas as pd
from hindsight_client import Hindsight
from hindsight_client_api.exceptions import (
    ApiException,
    BadRequestException,
    ForbiddenException,
    NotFoundException,
    ServiceException,
    UnauthorizedException,
)

from analytics import build_analytics_context_summary

DEFAULT_HINDSIGHT_BASE_URL = "https://api.hindsight.vectorize.io"
DEFAULT_HINDSIGHT_TIMEOUT = 60.0

DEFAULT_BRAND_PROFILES: dict[str, dict[str, Any]] = {
    "TechNova": {
        "brand_name": "TechNova",
        "industry": "Technology",
        "target_audience": "Software developers and IT professionals",
        "brand_voice": "Professional, educational, and simple. Teach with clear, practical developer examples.",
        "tone": "Professional, educational and simple",
        "content_pillars": [
            "Python programming",
            "Artificial intelligence",
            "Cloud computing",
            "Cybersecurity",
            "Developer productivity",
            "Software testing",
            "DevOps",
            "API development",
        ],
        "preferred_channels": ["LinkedIn", "Instagram", "YouTube"],
        "avoid_guidelines": "Avoid generic promotional posts without practical technical value or code examples.",
        "primary_goal": "Educate software developers and IT professionals while growing organic developer trust.",
    },
    "GreenLeaf Wellness": {
        "brand_name": "GreenLeaf Wellness",
        "industry": "D2C Sustainable Skincare & Personal Care",
        "target_audience": "Eco-conscious millennials, ingredient-savvy skincare shoppers, and repeat D2C subscribers",
        "brand_voice": "Warm, transparent, science-backed, and sustainability-first without greenwashing.",
        "tone": "Authentic, educational, reassuring",
        "content_pillars": [
            "Clean Ingredients & Formulation",
            "Sustainability & Refillable Packaging",
            "Skincare Routines & Tutorials",
            "Real Customer Transformations",
        ],
        "preferred_channels": ["Instagram", "YouTube", "Email Newsletter", "Blog"],
        "avoid_guidelines": "Avoid overly salesy generic promo posts without an educational or ingredient story.",
        "primary_goal": "Increase repeat subscription retention and first-time D2C bundle conversions.",
    },
    "FinPulse AI": {
        "brand_name": "FinPulse AI",
        "industry": "Consumer & Freelancer Fintech App",
        "target_audience": "Independent consultants, remote workers, and early-career professionals",
        "brand_voice": "Smart, empowering, jargon-free, and focused on actionable money math.",
        "tone": "Direct, practical, relatable",
        "content_pillars": [
            "Personal Finance Automation",
            "Freelancer Tax & Cashflow",
            "Transparent Fee Comparisons",
            "Customer Savings Milestones",
        ],
        "preferred_channels": ["YouTube", "LinkedIn", "Instagram", "Blog"],
        "avoid_guidelines": "Avoid patronizing financial advice or unverified investment claims.",
        "primary_goal": "Drive app signups and automated savings rule activations.",
    },
}


def is_placeholder_key(value: str | None) -> bool:
    """Return True if an API key is blank or an unedited template placeholder."""
    text = (value or "").strip()
    if not text:
        return True
    lowered = text.lower()
    return lowered.startswith("your_") or lowered.endswith("_here") or "placeholder" in lowered


def sanitize_error_message(message: str, *secrets: str) -> str:
    """Redact API keys, Bearer tokens, and secret substrings from error text."""
    cleaned = str(message)
    for secret in secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(r"Bearer\s+[A-Za-z0-9._\-]+", "Bearer [REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(hsk|gsk)_[A-Za-z0-9_\-]+", r"\1_[REDACTED]", cleaned)
    return cleaned


def _parse_timeout(raw_value: Any, default: float = DEFAULT_HINDSIGHT_TIMEOUT) -> float:
    """Parse a positive float timeout from env or argument."""
    try:
        val = float(raw_value)
        return val if val > 0 else default
    except (TypeError, ValueError):
        return default


def brand_to_bank_id(brand_name: str) -> str:
    """Convert a brand name into a deterministic, URL-safe Hindsight memory bank ID."""
    cleaned = brand_name.strip()
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned.lower()).strip("-")
    if not slug:
        digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:8] if cleaned else "default"
        slug = f"brand-{digest}"
    return f"contentmind-{slug}"


def load_brand_profiles(storage_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load brand profiles from disk, seeded with realistic default brands."""
    profiles = {k: dict(v) for k, v in DEFAULT_BRAND_PROFILES.items()}
    path = Path(storage_path)
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for name, profile in saved.items():
                    if isinstance(profile, dict):
                        profiles[name] = profile
        except (OSError, json.JSONDecodeError):
            pass
    return profiles


def save_brand_profile(storage_path: str | Path, profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Save or update a brand profile on disk and return the full profiles map."""
    path = Path(storage_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profiles = load_brand_profiles(path)
    brand_name = str(profile["brand_name"]).strip()
    cleaned = dict(profile)
    cleaned["brand_name"] = brand_name
    profiles[brand_name] = cleaned
    path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    return profiles


def format_brand_profile_memory(profile: dict[str, Any]) -> str:
    """Format a brand profile dictionary into rich descriptive text for Hindsight retain()."""
    pillars = profile.get("content_pillars", [])
    pillars_str = ", ".join(str(p) for p in pillars if p) if isinstance(pillars, list) else str(pillars)

    channels = profile.get("preferred_channels", [])
    channels_str = ", ".join(str(c) for c in channels if c) if isinstance(channels, list) else str(channels)

    return (
        f"Brand Profile for {profile.get('brand_name', '')}:\n"
        f"- Industry: {profile.get('industry', '')}\n"
        f"- Target Audience: {profile.get('target_audience', '')}\n"
        f"- Brand Voice: {profile.get('brand_voice', '')}\n"
        f"- Tone: {profile.get('tone', '')}\n"
        f"- Content Pillars: {pillars_str}\n"
        f"- Preferred Channels: {channels_str}\n"
        f"- Guidelines / Things to Avoid: {profile.get('avoid_guidelines', '')}\n"
        f"- Primary Business Goal: {profile.get('primary_goal', '')}"
    )


def format_content_memory(item: dict[str, Any]) -> str:
    """Format a published content record into structured memory text for Hindsight retain()."""
    label = item.get("data_label") or "Published Content"
    return (
        f"Published Content [{item.get('content_id', 'N/A')}] ({label}) for brand {item.get('brand_name', '')}:\n"
        f"Title: {item.get('title', '')}\n"
        f"Published Date: {item.get('publish_date', '')} | Platform: {item.get('channel', '')} | "
        f"Format: {item.get('content_format', '')} | Category: {item.get('category', '')} | "
        f"Topic: {item.get('topic', '')} | Funnel Stage: {item.get('funnel_stage', '')}\n"
        f"Performance Metrics: {item.get('impressions', 0)} impressions, {item.get('clicks', 0)} clicks "
        f"({item.get('ctr', 0)}% CTR), {item.get('likes', 0)} likes, {item.get('comments', 0)} comments, "
        f"{item.get('shares', 0)} shares, {item.get('engagement_rate', 0)}% engagement rate, "
        f"{item.get('conversions', 0)} conversions.\n"
        f"Performance Feedback: {item.get('campaign_notes', '')}"
    )


def _to_iso_timestamp(date_str: Any) -> str | None:
    """Convert YYYY-MM-DD or timestamp string into ISO-8601 UTC string if valid."""
    if not date_str:
        return None
    text = str(date_str).strip()
    if not text or text.lower() == "nat":
        return None
    if len(text) == 10 and re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        return f"{text}T00:00:00Z"
    return text


def _run_outside_running_loop(func, *args, **kwargs):
    """Run sync Hindsight SDK calls safely even if called from a thread with a running loop."""
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(func, *args, **kwargs).result()
    except RuntimeError:
        return func(*args, **kwargs)


class HindsightMemoryManager:
    """Wrapper around the official hindsight-client SDK with per-brand memory banks."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("HINDSIGHT_API_KEY", "")).strip()
        raw_url = (
            base_url if base_url is not None else os.getenv("HINDSIGHT_BASE_URL", DEFAULT_HINDSIGHT_BASE_URL)
        ).strip()
        self.base_url = raw_url.rstrip("/") or DEFAULT_HINDSIGHT_BASE_URL
        self.timeout = _parse_timeout(
            timeout if timeout is not None else os.getenv("HINDSIGHT_TIMEOUT", DEFAULT_HINDSIGHT_TIMEOUT)
        )

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Hindsight API key is present."""
        return not is_placeholder_key(self.api_key)

    def _client(self) -> Hindsight:
        if not self.is_configured():
            raise ValueError(
                "HINDSIGHT_API_KEY is not configured. Add it to your .env file or sidebar API Settings."
            )
        return Hindsight(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
            user_agent="contentmind-ai/1.0.0",
        )

    def _format_exception(self, exc: Exception, bank_id: str | None = None) -> str:
        """Map SDK, HTTP, and timeout exceptions to safe, actionable user messages."""
        if isinstance(exc, ValueError):
            raw = str(exc)
        elif isinstance(exc, UnauthorizedException):
            raw = "Hindsight authentication failed (401). Check your HINDSIGHT_API_KEY."
        elif isinstance(exc, ForbiddenException):
            raw = "Hindsight permission denied (403). Verify your API key scopes."
        elif isinstance(exc, NotFoundException):
            bank_hint = f" Bank '{bank_id}' may not exist yet—sync the brand profile first." if bank_id else ""
            raw = f"Hindsight resource not found (404).{bank_hint}"
        elif isinstance(exc, BadRequestException):
            raw = f"Hindsight rejected the request (400): {getattr(exc, 'reason', '') or exc}"
        elif isinstance(exc, ServiceException):
            raw = f"Hindsight Cloud service error ({getattr(exc, 'status', 500)}). Please retry shortly."
        elif isinstance(exc, ApiException):
            raw = f"Hindsight API error ({getattr(exc, 'status', 'unknown')}): {getattr(exc, 'reason', exc)}"
        elif isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            raw = f"Hindsight Cloud request timed out after {self.timeout:.0f}s."
        elif isinstance(exc, aiohttp.ClientResponseError):
            if exc.status in (401, 403):
                raw = f"Hindsight authentication/permission error ({exc.status}). Check your HINDSIGHT_API_KEY."
            else:
                raw = f"Hindsight HTTP error ({exc.status}): {exc.message}"
        elif isinstance(exc, aiohttp.ClientError):
            raw = f"Hindsight network connection error: {exc}"
        else:
            raw = f"Hindsight error: {exc}"

        return sanitize_error_message(raw, self.api_key)

    def check_connection(self) -> dict[str, Any]:
        """Verify live connectivity to Hindsight Cloud using get_version()."""
        if not self.is_configured():
            return {"ok": False, "error": "Missing HINDSIGHT_API_KEY."}

        def _check():
            with self._client() as client:
                ver = client.get_version()
                return {
                    "ok": True,
                    "api_version": getattr(ver, "api_version", "unknown"),
                    "base_url": self.base_url,
                }

        try:
            return _run_outside_running_loop(_check)
        except Exception as exc:
            return {"ok": False, "error": self._format_exception(exc)}

    def ensure_brand_bank(self, profile: dict[str, Any]) -> dict[str, Any]:
        """Create and configure an isolated Hindsight memory bank for the given brand."""
        brand_name = str(profile.get("brand_name", "Default Brand"))
        bank_id = brand_to_bank_id(brand_name)

        def _create():
            with self._client() as client:
                res = client.create_bank(
                    bank_id=bank_id,
                    name=brand_name,
                    reflect_mission=(
                        f"You are the persistent content strategy memory for {brand_name}. "
                        f"Synthesize brand voice ({profile.get('brand_voice', '')}), "
                        f"audience preferences ({profile.get('target_audience', '')}), "
                        "past campaign performance, and team feedback to guide future content decisions."
                    ),
                    retain_mission=(
                        f"Extract durable facts, audience preferences, brand voice rules, "
                        f"winning formats, campaign benchmarks, and underperforming patterns for {brand_name}."
                    ),
                    retain_extraction_mode="concise",
                    enable_observations=True,
                    observations_mission=(
                        f"Consolidate durable content marketing insights for {brand_name}, including "
                        "top-performing channels, content formats, audience pain points, and editorial rules."
                    ),
                    enable_text_search=True,
                    enable_temporal_retrieval=True,
                    enable_graph_retrieval=True,
                    enable_reranking=True,
                    background=format_brand_profile_memory(profile),
                )
                return {"ok": True, "bank_id": res.bank_id, "name": res.name}

        try:
            return _run_outside_running_loop(_create)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

    def get_bank_configuration(self, brand_name: str) -> dict[str, Any]:
        """Fetch live configuration of a brand's isolated Hindsight memory bank."""
        bank_id = brand_to_bank_id(brand_name)

        def _get():
            with self._client() as client:
                cfg = client.get_bank_config(bank_id=bank_id)
                return {"ok": True, "bank_id": bank_id, "config": cfg}

        try:
            return _run_outside_running_loop(_get)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "config": {}, "error": self._format_exception(exc, bank_id)}

    def retain_brand_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        """Create/configure the brand bank and retain the brand profile memory."""
        brand_name = str(profile.get("brand_name", ""))
        bank_id = brand_to_bank_id(brand_name)

        bank_res = self.ensure_brand_bank(profile)
        if not bank_res.get("ok"):
            return bank_res

        def _retain():
            with self._client() as client:
                res = client.retain(
                    bank_id=bank_id,
                    content=format_brand_profile_memory(profile),
                    context="brand_profile_definition",
                    document_id=f"brand-profile-{bank_id}",
                    tags=["brand_profile", "brand_voice", "audience"],
                    metadata={"brand_name": brand_name, "record_type": "brand_profile"},
                    update_mode="replace",
                )
                return {
                    "ok": bool(res.success),
                    "bank_id": res.bank_id,
                    "items_count": res.items_count,
                }

        try:
            return _run_outside_running_loop(_retain)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

    def retain_content_item(self, brand_name: str, item: dict[str, Any]) -> dict[str, Any]:
        """Store a single published content piece and its campaign metrics in Hindsight."""
        bank_id = brand_to_bank_id(brand_name)
        channel = str(item.get("channel", "")).strip().lower().replace(" ", "_")
        fmt = str(item.get("content_format", "")).strip().lower().replace(" ", "_")
        topic = str(item.get("topic", "")).strip().lower().replace(" ", "_")
        tags = [t for t in ["published_content", "campaign_performance", channel, fmt, topic] if t]

        def _retain():
            with self._client() as client:
                res = client.retain(
                    bank_id=bank_id,
                    content=format_content_memory(item),
                    timestamp=_to_iso_timestamp(item.get("publish_date")),
                    context=f"published_campaign:{item.get('channel', 'general')}",
                    document_id=str(item.get("content_id") or "") or None,
                    tags=tags,
                    metadata={
                        "brand_name": brand_name,
                        "content_id": str(item.get("content_id", "")),
                        "channel": str(item.get("channel", "")),
                        "content_format": str(item.get("content_format", "")),
                        "funnel_stage": str(item.get("funnel_stage", "")),
                    },
                    update_mode="replace",
                )
                return {
                    "ok": bool(res.success),
                    "bank_id": res.bank_id,
                    "items_count": res.items_count,
                }

        try:
            return _run_outside_running_loop(_retain)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

    def sync_content_history(self, brand_name: str, df: pd.DataFrame) -> dict[str, Any]:
        """Batch-retain all published content items for a brand into its Hindsight bank."""
        bank_id = brand_to_bank_id(brand_name)
        if df.empty:
            return {"ok": True, "bank_id": bank_id, "items_count": 0}

        items: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            record = row.to_dict()
            if hasattr(record.get("publish_date"), "strftime"):
                record["publish_date"] = record["publish_date"].strftime("%Y-%m-%d")
            channel = str(record.get("channel", "")).strip().lower().replace(" ", "_")
            fmt = str(record.get("content_format", "")).strip().lower().replace(" ", "_")
            tags = [t for t in ["published_content", "campaign_performance", channel, fmt] if t]
            items.append(
                {
                    "content": format_content_memory(record),
                    "timestamp": _to_iso_timestamp(record.get("publish_date")),
                    "context": f"published_campaign:{record.get('channel', 'general')}",
                    "document_id": str(record.get("content_id", "")),
                    "tags": tags,
                    "update_mode": "replace",
                    "metadata": {
                        "brand_name": brand_name,
                        "content_id": str(record.get("content_id", "")),
                        "channel": str(record.get("channel", "")),
                        "content_format": str(record.get("content_format", "")),
                        "category": str(record.get("category", "")),
                        "data_label": str(record.get("data_label", "")),
                    },
                }
            )

        def _batch():
            with self._client() as client:
                res = client.retain_batch(
                    bank_id=bank_id,
                    items=items,
                    document_tags=["published_content", "campaign_history"],
                )
                return {
                    "ok": bool(res.success),
                    "bank_id": res.bank_id,
                    "items_count": res.items_count,
                }

        try:
            return _run_outside_running_loop(_batch)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

    def load_demo_data_to_hindsight(
        self,
        brand_name: str,
        profile: dict[str, Any],
        demo_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Idempotently import synthetic demo records into Hindsight without creating duplicates."""
        bank_id = brand_to_bank_id(brand_name)
        profile_res = self.retain_brand_profile(profile)
        if not profile_res.get("ok"):
            return profile_res

        if demo_df.empty:
            return {
                "ok": True,
                "bank_id": bank_id,
                "imported_count": 0,
                "skipped_duplicates": 0,
                "total_demo_records": 0,
            }

        def _import_new():
            with self._client() as client:
                existing_doc_ids: set[str] = set()
                try:
                    docs_resp = client.list_documents(bank_id=bank_id, limit=500)
                    for doc in getattr(docs_resp, "items", None) or []:
                        doc_id = getattr(doc, "id", None) or getattr(doc, "document_id", None)
                        if doc_id:
                            existing_doc_ids.add(str(doc_id))
                except NotFoundException:
                    existing_doc_ids = set()

                new_items: list[dict[str, Any]] = []
                skipped_count = 0
                for _, row in demo_df.iterrows():
                    record = row.to_dict()
                    doc_id = str(record.get("content_id", "")).strip()
                    if doc_id and doc_id in existing_doc_ids:
                        skipped_count += 1
                        continue
                    if hasattr(record.get("publish_date"), "strftime"):
                        record["publish_date"] = record["publish_date"].strftime("%Y-%m-%d")
                    channel = str(record.get("channel", "")).strip().lower().replace(" ", "_")
                    fmt = str(record.get("content_format", "")).strip().lower().replace(" ", "_")
                    cat = str(record.get("category", "")).strip().lower().replace(" ", "_")
                    tags = [
                        t
                        for t in [
                            "synthetic_demo",
                            "published_content",
                            "campaign_performance",
                            channel,
                            fmt,
                            cat,
                        ]
                        if t
                    ]
                    new_items.append(
                        {
                            "content": format_content_memory(record),
                            "timestamp": _to_iso_timestamp(record.get("publish_date")),
                            "context": f"synthetic_demo_campaign:{record.get('channel', 'general')}",
                            "document_id": doc_id or None,
                            "tags": tags,
                            "update_mode": "replace",
                            "metadata": {
                                "brand_name": brand_name,
                                "content_id": doc_id,
                                "channel": str(record.get("channel", "")),
                                "content_format": str(record.get("content_format", "")),
                                "category": str(record.get("category", "")),
                                "data_label": str(record.get("data_label", "Synthetic Demo Data")),
                            },
                        }
                    )

                imported_count = 0
                if new_items:
                    res = client.retain_batch(
                        bank_id=bank_id,
                        items=new_items,
                        document_tags=["synthetic_demo", "published_content", "campaign_history"],
                    )
                    imported_count = int(getattr(res, "items_count", len(new_items)))

                return {
                    "ok": True,
                    "bank_id": bank_id,
                    "imported_count": imported_count,
                    "skipped_duplicates": skipped_count,
                    "total_demo_records": len(demo_df),
                }

        try:
            result = _run_outside_running_loop(_import_new)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

        if result.get("ok"):
            perf_res = self.retain_campaign_performance(brand_name, demo_df)
            if not perf_res.get("ok"):
                result["warning"] = perf_res.get("error", "")
        return result

    def retain_campaign_performance(self, brand_name: str, df: pd.DataFrame) -> dict[str, Any]:
        """Retain aggregated campaign performance benchmarks and winners/losers for a brand."""
        bank_id = brand_to_bank_id(brand_name)
        if df.empty:
            return {"ok": True, "bank_id": bank_id, "items_count": 0}

        summary_text = f"Campaign Performance Benchmark Summary for {brand_name}:\n{build_analytics_context_summary(df)}"

        def _retain():
            with self._client() as client:
                res = client.retain(
                    bank_id=bank_id,
                    content=summary_text,
                    context="campaign_performance_summary",
                    document_id=f"campaign-performance-{bank_id}",
                    tags=["campaign_performance", "analytics_summary", "benchmarks"],
                    metadata={"brand_name": brand_name, "record_type": "campaign_performance"},
                    update_mode="replace",
                )
                return {
                    "ok": bool(res.success),
                    "bank_id": res.bank_id,
                    "items_count": res.items_count,
                }

        try:
            return _run_outside_running_loop(_retain)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

    def retain_feedback(
        self,
        brand_name: str,
        feedback_type: str,
        summary: str,
        outcome: str = "",
        extra_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Retain marketing team feedback, audience reaction, or strategy learning."""
        bank_id = brand_to_bank_id(brand_name)
        tag_type = re.sub(r"[^a-z0-9_]+", "_", feedback_type.strip().lower()).strip("_") or "general"
        tags = ["feedback", tag_type]
        if extra_tags:
            tags.extend([t.strip().lower() for t in extra_tags if t and t.strip()])

        content = (
            f"Marketing Team Feedback ({feedback_type}) for {brand_name}:\n"
            f"Observation / Decision: {summary.strip()}\n"
        )
        if outcome.strip():
            content += f"Observed Outcome / Preference Rule: {outcome.strip()}\n"

        def _retain():
            with self._client() as client:
                res = client.retain(
                    bank_id=bank_id,
                    content=content,
                    context=f"team_feedback:{tag_type}",
                    tags=tags,
                    metadata={"brand_name": brand_name, "feedback_type": feedback_type},
                )
                return {
                    "ok": bool(res.success),
                    "bank_id": res.bank_id,
                    "items_count": res.items_count,
                }

        try:
            return _run_outside_running_loop(_retain)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

    def retain_comparison_feedback(
        self,
        brand_name: str,
        successful_recommendation: str = "",
        unsuccessful_recommendation: str = "",
        updated_metrics: str = "",
        additional_feedback: str = "",
        extra_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Retain structured Memory Comparison feedback and updated metrics into Hindsight."""
        bank_id = brand_to_bank_id(brand_name)
        parts = [f"Strategy Comparison Feedback for {brand_name}:"]
        if successful_recommendation.strip():
            parts.append(f"Successful Recommendation: {successful_recommendation.strip()}")
        if unsuccessful_recommendation.strip():
            parts.append(
                f"Unsuccessful Recommendation (Avoid Repeating): {unsuccessful_recommendation.strip()}"
            )
        if updated_metrics.strip():
            parts.append(f"Updated Performance Metrics: {updated_metrics.strip()}")
        if additional_feedback.strip():
            parts.append(f"Additional Editorial Feedback: {additional_feedback.strip()}")

        if len(parts) == 1:
            return {"ok": False, "bank_id": bank_id, "error": "Please provide at least one feedback field."}

        tags = ["feedback", "comparison_feedback", "strategy_learning"]
        if extra_tags:
            tags.extend([t.strip().lower() for t in extra_tags if t and t.strip()])

        content = "\n".join(parts)

        def _retain():
            with self._client() as client:
                res = client.retain(
                    bank_id=bank_id,
                    content=content,
                    context="memory_comparison_feedback",
                    tags=tags,
                    metadata={
                        "brand_name": brand_name,
                        "record_type": "comparison_feedback",
                    },
                )
                return {
                    "ok": bool(res.success),
                    "bank_id": res.bank_id,
                    "items_count": res.items_count,
                }

        try:
            return _run_outside_running_loop(_retain)
        except Exception as exc:
            return {"ok": False, "bank_id": bank_id, "error": self._format_exception(exc, bank_id)}

    def recall_memories(
        self,
        brand_name: str,
        query: str,
        types: list[str] | None = None,
        tags: list[str] | None = None,
        budget: str = "mid",
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Recall relevant memories for a brand using Hindsight multi-strategy search."""
        bank_id = brand_to_bank_id(brand_name)

        def _recall():
            with self._client() as client:
                resp = client.recall(
                    bank_id=bank_id,
                    query=query,
                    types=types,
                    tags=tags,
                    budget=budget,
                    max_tokens=max_tokens,
                    include_entities=True,
                )
                results = []
                for item in resp.results or []:
                    results.append(
                        {
                            "id": item.id,
                            "text": item.text,
                            "type": item.type or "fact",
                            "context": item.context or "",
                            "tags": item.tags or [],
                            "mentioned_at": item.mentioned_at or "",
                            "occurred_start": item.occurred_start or "",
                            "metadata": item.metadata or {},
                        }
                    )
                return {
                    "ok": True,
                    "bank_id": bank_id,
                    "results": results,
                    "prompt_context": resp.to_prompt_string() if results else "",
                }

        try:
            return _run_outside_running_loop(_recall)
        except Exception as exc:
            return {
                "ok": False,
                "bank_id": bank_id,
                "results": [],
                "prompt_context": "",
                "error": self._format_exception(exc, bank_id),
            }

    def reflect_on_brand(
        self,
        brand_name: str,
        query: str,
        context: str | None = None,
        budget: str = "low",
        include_facts: bool = True,
    ) -> dict[str, Any]:
        """Use Hindsight reflect() to reason across accumulated brand memories."""
        bank_id = brand_to_bank_id(brand_name)

        def _reflect():
            with self._client() as client:
                resp = client.reflect(
                    bank_id=bank_id,
                    query=query,
                    context=context,
                    budget=budget,
                    include_facts=include_facts,
                )
                facts = []
                if resp.based_on and resp.based_on.memories:
                    for fact in resp.based_on.memories:
                        facts.append(
                            {
                                "id": fact.id or "",
                                "text": fact.text,
                                "type": fact.type or "fact",
                                "context": fact.context or "",
                                "tags": fact.tags or [],
                            }
                        )
                return {
                    "ok": True,
                    "bank_id": bank_id,
                    "text": resp.text,
                    "based_on_facts": facts,
                }

        try:
            return _run_outside_running_loop(_reflect)
        except Exception as exc:
            return {
                "ok": False,
                "bank_id": bank_id,
                "text": "",
                "based_on_facts": [],
                "error": self._format_exception(exc, bank_id),
            }

    def list_brand_memories(
        self,
        brand_name: str,
        memory_type: str | None = None,
        search_query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List stored memory units inside a brand's Hindsight bank."""
        bank_id = brand_to_bank_id(brand_name)

        def _list():
            with self._client() as client:
                resp = client.list_memories(
                    bank_id=bank_id,
                    type=memory_type or None,
                    search_query=search_query or None,
                    limit=limit,
                    offset=offset,
                )
                items = []
                for unit in resp.items or []:
                    items.append(
                        {
                            "id": unit.id,
                            "text": unit.text or "",
                            "fact_type": unit.fact_type or "",
                            "context": unit.context or "",
                            "date": unit.var_date or unit.mentioned_at or unit.updated_at or "",
                            "tags": unit.tags or [],
                            "entities": unit.entities or "",
                            "state": unit.state or "valid",
                        }
                    )
                return {
                    "ok": True,
                    "bank_id": bank_id,
                    "total": resp.total,
                    "items": items,
                }

        try:
            return _run_outside_running_loop(_list)
        except Exception as exc:
            return {
                "ok": False,
                "bank_id": bank_id,
                "total": 0,
                "items": [],
                "error": self._format_exception(exc, bank_id),
            }
