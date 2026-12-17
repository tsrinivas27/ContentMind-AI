# How I Built a Content Strategist With Hindsight

Every time I opened a fresh LLM chat to plan a weekly content calendar, I felt like I was onboarding an amnesiac contractor on Monday morning. I had to paste our brand voice guide again, explain who our readers were, remind the model that our last promotional post flopped, and warn it not to pitch the exact same Python tutorial we published two weeks earlier. Five prompts later, the chat ended—and everything the model had learned vanished.

That frustration led me to build **ContentMind AI**, an open-source content strategy agent built with **Python**, **Streamlit**, **Pandas**, **Plotly**, **Groq**, and **Hindsight Cloud**. Here is how I designed its architecture, integrated persistent agent memory, enforced strict stateless-versus-stateful comparisons, and what I learned along the way.

---

## The Problem With Traditional Content Strategy Tools

Marketing teams usually bounce between two disconnected workflows:

1. **Analytics dashboards and spreadsheets**, which report historical numbers (impressions, click-through rates, engagement rates) but offer no editorial reasoning.
2. **Stateless LLM chat interfaces**, which write fluent copy quickly but forget brand voice rules, audience preferences, and past campaign outcomes the moment a session resets.

Without persistent context, an LLM falls back to generic advice like *"Post consistently"* or *"Share a product update."* Worse, when teams manage multiple brands in ad-hoc prompts, guidelines and metrics easily bleed across accounts.

---

## Why Persistent Agent Memory Matters

I wanted something stronger than stuffing chat transcripts into a system prompt or querying a naive vector index. Marketing memory is temporal, entity-aware, and cumulative: if developers engage with code walkthroughs and ignore discount announcements, that observation should shape recommendations months later across sessions and app restarts.

Exploring [what agent memory actually means](https://vectorize.io/what-is-agent-memory) pointed me to [Hindsight](https://github.com/vectorize-io/hindsight). Rather than treating memory as passive text chunks, Hindsight separates storage, multi-strategy retrieval, and synthesis into three explicit operations—`retain`, `recall`, and `reflect`—inside isolated memory banks.

---

## ContentMind AI Architecture

I structured the project into four focused Python modules so each layer remains testable:

- `analytics.py`: Normalizes CSV data (`data/sample_content.csv`, `data/custom_content.csv`), computes KPIs, detects content gaps, and builds Plotly charts.
- `memory.py`: Wraps `hindsight-client` in `HindsightMemoryManager`, maps per-brand bank IDs, stores local brand profiles (`data/local_brands.json`), and redacts secrets.
- `agent.py`: Wraps `groq` in `ContentStrategyAgent`, parses JSON recommendations, builds 7-day plans, and runs Memory ON/OFF comparisons.
- `app.py`: A 10-page Streamlit app (`Dashboard`, `Brand Profile`, `Content History`, `Performance Analytics`, `Generate Strategy`, `Memory Comparison`, `Content Gap Analysis`, `Memory Explorer`, `Feedback`, and `Settings`).

![Screenshot placeholder: ContentMind AI Dashboard](docs/screenshots/dashboard.png)
*Screenshot placeholder: The dark-navy Streamlit Dashboard showing five KPI cards (Total Published Content, Total Impressions, Average Engagement Rate, Best Performing Format, and Hindsight Memory Status), four Plotly charts, and the "Load Demo Data" button.*

To make evaluation concrete without using private client data, I created a 30-record **synthetic demo dataset** in `data/sample_content.csv` for a fictional technology brand named **TechNova** (targeting software developers and IT professionals across LinkedIn, Instagram, and YouTube). Every row is labeled `Synthetic Demo Data`, and its metrics encode clear patterns: educational carousels, AI tutorial videos, and programming tips outperform generic promotional posts.

---

## Hindsight Integration: Isolated Banks Per Brand

Brand isolation was non-negotiable: TechNova's tone and metrics must never leak into another brand's bank. In `memory.py`, `brand_to_bank_id` maps each brand deterministically (`"TechNova"` becomes `contentmind-technova`, with a SHA-1 fallback for non-ASCII names).

When initializing a bank through the [Hindsight Cloud](https://hindsight.vectorize.io/) SDK, `ensure_brand_bank` configures extraction missions and multi-strategy retrieval:

```python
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
                    enable_text_search=True,
                    enable_temporal_retrieval=True,
                    enable_graph_retrieval=True,
                    enable_reranking=True,
                    background=format_brand_profile_memory(profile),
                )
                return {"ok": True, "bank_id": res.bank_id, "name": res.name}
```

---

## Retain, Recall, and Reflect in Practice

All three Hindsight primitives drive the workflow:

1. **Retain (`retain` & `retain_batch`)**: Stores brand profiles (`update_mode="replace"` via `brand-profile-<bank_id>`), published content items with timestamps and platform/format tags, aggregated campaign performance summaries (`retain_campaign_performance`), and team feedback.
2. **Recall (`recall`)**: Retrieves relevant campaign history, audience reactions, and feedback matching the target platform, funnel stage, audience, and goal, formatted via `resp.to_prompt_string()`.
3. **Reflect (`reflect`)**: Synthesizes accumulated observations into brand voice rules, winning formats, repetition guardrails, and tactics to avoid, returning `based_on` facts (`include_facts=True`) so the UI shows supporting evidence.

Early on, I realized clicking **Load Demo Data** twice could re-ingest the same 30 sample records. To keep demo imports idempotent, `load_demo_data_to_hindsight` checks `client.list_documents` first to skip existing `document_id`s and sets `update_mode="replace"` on batch items:

```python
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
```

![Screenshot placeholder: Hindsight Memory Explorer](docs/screenshots/memory_explorer.png)
*Screenshot placeholder: The Memory Explorer view showing live Hindsight Cloud API status, stored units from `list_memories`, semantic `recall` matches, and synthesized `reflect` output.*

---

## Actual Memory ON/OFF Comparison

To verify whether persistent memory genuinely changes strategy quality, the **Memory Comparison** page runs `compare_memory_on_off` with the identical brief, Groq model (`llama-3.3-70b-versatile` by default), `temperature=0.5`, and `response_format={"type": "json_object"}`:

```python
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
```

The **Without Hindsight Memory** panel skips Hindsight completely and leaves recalled memories, content gaps, and strategies to avoid empty. The **With Hindsight Memory** panel renders actual recalled memories, `reflect` synthesis, content gaps, and patterns to avoid alongside the recommendation cards.

![Screenshot placeholder: Memory Comparison Side-by-Side Panels](docs/screenshots/memory_comparison.png)
*Screenshot placeholder: Side-by-side "Without Hindsight Memory" and "With Hindsight Memory" panels displaying recalled facts, content gaps, strategies to avoid, and the "New Session" control.*

---

## Performance Feedback and Continuous Learning

Beneath the comparison panels (and on the **Feedback** page), a structured form captures **Successful recommendation**, **Unsuccessful recommendation**, **Updated performance metrics**, and **Additional feedback**, retaining them via `retain_comparison_feedback`.

To prove persistence lives outside Streamlit's temporary session dictionary, I added a **New Session** button (`clear_temporary_ui_state()`) that clears UI outputs without touching Hindsight, paired with **Verify Persistent Memory** to re-query `list_brand_memories` and `recall_memories` directly from Hindsight Cloud.

---

## Lessons Learned

- **Guard against event-loop collisions**: Wrapping `hindsight-client` sync calls in `_run_outside_running_loop` prevents `RuntimeError` if an active event loop exists in the thread.
- **Sanitize errors before UI rendering**: `sanitize_error_message` redacts `Bearer`, `hsk_`, and `gsk_` tokens so API failures never expose credentials.
- **Catch strict Pandas & regex edge cases**: Testing on Pandas 3.1 caught an `int64`/`float64` `ctr` assignment error, and switching `Content History` search to `str.contains(..., regex=False)` prevented crashes on queries like `"C++ (v2)"`.
- **Enforce statelessness in code**: Explicitly clearing historical fields when `use_memory=False` keeps the baseline honest.

---

## Current Limitations and Future Improvements

### Current Limitations (Implemented State)
- **Live credentials required**: End-to-end cloud memory and strategy generation require valid `HINDSIGHT_API_KEY` and `GROQ_API_KEY` environment variables.
- **Synthetic demo dataset**: The 30 TechNova records are synthetic sample data, and local brand/post additions also persist to JSON/CSV files.
- **Mocked automated tests**: The 28 `pytest` tests mock `Hindsight` and `Groq` to verify analytics math, duplicate prevention, brand isolation, error handling, simulated restart persistence, and Streamlit `AppTest` rendering; live network checks run via `verify_integrations.py` once keys are set.

### Planned Future Improvements
- Direct social platform integrations (LinkedIn, YouTube, Instagram) for automated metrics ingestion.
- Scheduled background jobs to refresh Hindsight mental models and flag engagement shifts.
- Multi-user authentication and Markdown/PDF strategy exports.

If you're building agents that need to remember across sessions, explore the [Hindsight documentation](https://hindsight.vectorize.io/) and the [Hindsight GitHub repository](https://github.com/vectorize-io/hindsight).
