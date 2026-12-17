# ContentMind AI

**Remember. Learn. Create Better.**

An AI-powered **Content Strategy Agent** for marketing teams built with **Python**, **Streamlit**, **Hindsight Cloud** persistent memory, and the **Groq LLM API**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Proposed Solution](#3-proposed-solution)
4. [Core Features](#4-core-features)
5. [Technology Stack](#5-technology-stack)
6. [System Architecture](#6-system-architecture)
7. [Hindsight Memory Workflow](#7-hindsight-memory-workflow)
8. [Windows Installation Instructions](#8-windows-installation-instructions)
9. [Environment Variable Configuration](#9-environment-variable-configuration)
10. [How to Run the Application](#10-how-to-run-the-application)
11. [Example Usage](#11-example-usage)
12. [Memory ON/OFF Comparison](#12-memory-onoff-comparison)
13. [Screenshots](#13-screenshots)
14. [Testing Instructions](#14-testing-instructions)
15. [Known Limitations](#15-known-limitations)
16. [Future Enhancements](#16-future-enhancements)
17. [Team Members](#17-team-members)
18. [References](#18-references)

---

## 1. Project Overview

**ContentMind AI** helps marketing and developer-relations teams plan better content by combining fast LLM reasoning (**Groq**) with persistent, brand-isolated agent memory (**Hindsight Cloud**). Instead of generating generic ideas from scratch on every prompt, ContentMind AI remembers each brand's voice, published content history, engagement metrics, content gaps, and editorial feedback across sessions and application restarts.

The repository includes a pre-seeded **synthetic demo dataset** (`data/sample_content.csv`) for a fictional technology brand named **TechNova** (30 records across `LinkedIn`, `Instagram`, and `YouTube`).

---

## 2. Problem Statement

Standard LLM prompts for content marketing are **stateless**:
- They forget brand voice guidelines, target audience nuances, and past campaign outcomes as soon as a chat session ends.
- They cannot recall which content formats (e.g., educational carousels vs. generic promotional posts) actually performed well for a specific brand.
- Marketing teams repeatedly re-explain context and manually audit spreadsheets to avoid repeating low-performing tactics.
- Multi-brand teams risk mixing brand guidelines when context is managed ad hoc.

---

## 3. Proposed Solution

ContentMind AI pairs a **Streamlit SaaS marketing dashboard** with **Hindsight Cloud** memory banks (`contentmind-<brand-slug>`) and **Groq** inference:
- **Isolated Memory Per Brand:** Each brand gets its own dedicated Hindsight memory bank (`create_bank`), keeping TechNova's memories completely separate from other brands.
- **Persistent Learning Loop:** Brand profiles, published content, aggregated campaign performance, and team feedback are stored via `retain` / `retain_batch`, retrieved via multi-strategy `recall`, and synthesized via `reflect`.
- **Evidence-Grounded Recommendations:** Retrieved memories and reflections are passed to the Groq LLM to produce structured content recommendations citing historical evidence, content gaps, and strategies to avoid.

---

## 4. Core Features

1. **Dashboard** — Five SaaS KPI cards (*Total Published Content*, *Total Views & Likes*, *Average Engagement Rate*, *Best-Performing Content*, *Hindsight Memory Status*), four interactive Plotly charts, recent campaigns table, and **Load Demo Data** / **Sync Brand & History** actions.
2. **Brand Profile** — Edit brand voice, tone, target audience, content pillars, preferred platforms, and guardrails; create new brands, each backed by its own isolated Hindsight memory bank and persisted locally in `data/local_brands.json`.
3. **Content History** — Filter published content by platform, format, category, or keyword; log new published posts (persisted to `data/custom_content.csv`); and idempotently import synthetic demo records into Hindsight (`Load Demo Data` deduplicates by `Content ID` / `document_id`).
4. **Performance Analytics** — Interactive dark-themed Plotly charts (*Content Performance by Format*, *Engagement Trends Over Time*, *Top Performing Topics*, *Platform Performance*, and *Topic vs. Platform Heatmap*) plus top/underperforming content tables.
5. **Generate Strategy** — Structured strategy generator with platform selector, campaign goal selector, target audience, number of ideas (`1–6`), a **7-Day Content Plan** generator, repetition-avoidance guardrails, and a **Memory ON/OFF** toggle. Outputs recommendation cards showing *Suggested Topic*, *Content Format*, *Platform*, *Suggested Hook*, *Reason for Recommendation*, and *Relevant Historical Evidence*, plus recommended high-performing formats and a 7-day schedule.
6. **Memory Comparison** — Dedicated side-by-side workspace (**LEFT: Without Hindsight Memory** vs. **RIGHT: With Hindsight Memory**) sending the identical request using the same Groq model and settings, plus actual recalled memories, historical evidence, content gaps, strategies to avoid, a comparison feedback form, a **New Session** button, and a **Verify Persistent Memory** check.
7. **Content Gap Analysis** — Detects unexplored topics, underperforming formats, missing platforms/formats/funnel stages, and new content opportunities, paired with AI-generated gap-closing briefs.
8. **Memory Explorer** — Live inspector for Hindsight Cloud API status, stored memory units (`list_memories`), semantic recall (`recall`), synthesized reflection (`reflect`), bank configuration (`get_bank_config`), and a **How Memory Influences Recommendations** trace.
9. **Feedback** — Capture audience preferences, brand voice corrections, A/B test learnings, and editorial rules into Hindsight and verify learning via `reflect`.
10. **Settings** — Runtime API key overrides (masked password inputs, never persisted to disk or echoed in UI), Groq production model selection, live Hindsight connection check (`get_version`), and bank configuration inspection.

---

## 5. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend UI | **Streamlit** (`>=1.38.0`) | Dark-navy SaaS dashboard, multi-page navigation, forms |
| Persistent Memory | **Hindsight Cloud** (`hindsight-client>=0.4.0`) | Isolated brand memory banks (`retain`, `recall`, `reflect`) |
| LLM Inference | **Groq API** (`groq>=0.11.0`) | Fast structured JSON strategy generation |
| Data Processing | **Pandas** (`>=2.2.0`) | CSV ingestion, KPI aggregation, gap analysis |
| Visualization | **Plotly** (`>=5.24.0`) | Interactive dark-themed marketing charts |
| Configuration | **Python-dotenv** (`>=1.0.1`) | Secure `.env` credential loading |
| Testing | **Pytest** (`>=8.3.0`) | Unit, integration-contract, and Streamlit `AppTest` UI tests |

---

## 6. System Architecture

```mermaid
flowchart TD
    U["Marketing User (Browser)"] --> UI["Streamlit SaaS Dashboard (app.py)"]
    UI --> AN["Analytics & Gap Engine (analytics.py)"]
    UI --> AG["Content Strategy Agent (agent.py)"]
    UI --> MEM["Hindsight Memory Manager (memory.py)"]

    AN --> CSV["data/sample_content.csv & data/custom_content.csv"]
    MEM --> JSON["data/local_brands.json"]

    AG -->|"Memory ON: recall + reflect"| MEM
    MEM -->|"create_bank / retain / recall / reflect / list_memories"| HS["Hindsight Cloud API (Per-Brand Banks)"]
    AG -->|"Chat Completions (JSON mode)"| GQ["Groq LLM API"]
    AG -->|"Memory OFF: stateless prompt only"| GQ
```

---

## 7. Hindsight Memory Workflow

1. **Bank Initialization (`create_bank`)**: Every brand is mapped deterministically to an isolated bank (`contentmind-<brand-slug>`, e.g., `contentmind-technova`) configured with `reflect_mission`, `retain_mission`, `observations_mission`, and multi-strategy retrieval (`text`, `temporal`, `graph`, `reranking`).
2. **Retain (`retain` / `retain_batch`)**:
   - **Brand Profile**: Voice, tone, audience, pillars, and guardrails (`update_mode="replace"`).
   - **Published Content & Demo Data**: Campaign records tagged by platform, format, and category; `Load Demo Data` checks `list_documents` and uses `document_id` + `update_mode="replace"` to prevent duplicates.
   - **Campaign Performance**: Aggregated KPIs, top formats/channels, and top/underperforming posts.
   - **User Feedback**: Audience reactions, editorial rules, and comparison feedback.
3. **Recall (`recall`)**: Fetches relevant historical facts, past campaign outcomes, and feedback matching the current campaign brief.
4. **Reflect (`reflect`)**: Synthesizes accumulated observations and brand rules into strategic guidance (`based_on` facts).
5. **Apply & Learn**: Retrieved context is injected into the Groq prompt; outcomes from new campaigns and the comparison feedback form are retained back into Hindsight so future sessions—and restarted app instances—continue improving.

---

## 8. Windows Installation Instructions

### Prerequisites
- Python 3.11 or 3.12 installed on Windows
- A **Hindsight Cloud** API key from [hindsight.vectorize.io](https://hindsight.vectorize.io/)
- A **Groq** API key from [console.groq.com](https://console.groq.com/)

### Setup Steps (Windows PowerShell)

```powershell
# 1. Clone the repository and enter the project directory
git clone <your-repo-url>
cd ContentMind-AI

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt
```

*(If PowerShell execution policy blocks `Activate.ps1`, you can invoke the virtual environment Python directly via `.\.venv\Scripts\python.exe`.)*

---

## 9. Environment Variable Configuration

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your credentials:

```env
# Hindsight Cloud Credentials
# Docs: https://hindsight.vectorize.io/
HINDSIGHT_API_KEY=your_hindsight_api_key_here
HINDSIGHT_BASE_URL=https://api.hindsight.vectorize.io
HINDSIGHT_TIMEOUT=60

# Groq LLM API Credentials
# Docs: https://console.groq.com/docs
# Supported Production Models: llama-3.3-70b-versatile, llama-3.1-8b-instant, openai/gpt-oss-120b, openai/gpt-oss-20b
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TIMEOUT=60
```

> **Security Note:** `.env` is excluded by `.gitignore`. Never commit `.env` or paste real API keys into source files. Error handlers automatically redact `Bearer`, `hsk_`, and `gsk_` tokens.

---

## 10. How to Run the Application

1. *(Optional)* Verify live Hindsight Cloud and Groq API connectivity after configuring `.env`:
   ```powershell
   .\.venv\Scripts\python.exe verify_integrations.py
   ```
2. Launch the Streamlit application:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
3. Open `http://localhost:8501` in your browser.

---

## 11. Example Usage

1. Open **Settings** and click **Test Hindsight Connection** to verify live Hindsight Cloud connectivity.
2. Go to **Dashboard** (with **TechNova** selected) and click **Load Demo Data** to import the 30 synthetic sample records into `contentmind-technova` without creating duplicates.
3. Open **Memory Explorer** to inspect stored memory units (`list_memories`), test semantic search (`recall`), and run `reflect`.
4. Visit **Generate Strategy** or **Memory Comparison** to generate personalized recommendations for LinkedIn, Instagram, or YouTube.
5. Submit outcomes in the **Feedback Loop** form, click **New Session** (or restart Streamlit), and re-run **Memory Comparison** to observe Hindsight retaining and applying your feedback across restarts.

---

## 12. Memory ON/OFF Comparison

The **Memory Comparison** page runs the exact same strategy request against the same Groq model and generation settings (`temperature=0.5`, `max_tokens=2000`, `response_format={"type": "json_object"}`) in two side-by-side panels:

| Aspect | LEFT: Without Hindsight Memory | RIGHT: With Hindsight Memory |
|---|---|---|
| Historical Brand Context | None (stateless prompt only) | Brand profile, voice, pillars, and guardrails |
| Hindsight Operations | Not called (`0` recalled memories) | `recall` + `reflect` on `contentmind-<brand-slug>` |
| Recommendations | Generic best-practice suggestions | Grounded in past winners, metrics, and feedback |
| Content Gaps | Not available without historical data | Computed coverage gaps + LLM gap analysis |
| Strategies to Avoid | Not available without historical data | Underperforming patterns (e.g., generic promo posts) |

---

## 13. Screenshots

*Screenshots are intentionally omitted until captured from a live environment configured with your Hindsight Cloud and Groq API keys.*

After running `.\.venv\Scripts\streamlit.exe run app.py`, you can capture and place screenshots under `docs/screenshots/` for:
- `dashboard.png` — Dark-navy SaaS KPI cards & 4 interactive Plotly charts
- `memory_comparison.png` — Side-by-side Without vs. With Hindsight Memory panels
- `memory_explorer.png` — Live Hindsight `list_memories`, `recall`, and `reflect` outputs

---

## 14. Testing Instructions

Run the automated test suite (uses mocked `Hindsight` and `Groq` SDK clients plus Streamlit `AppTest` UI rendering across all 10 pages):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Run live end-to-end API verification after configuring real credentials in `.env`:

```powershell
.\.venv\Scripts\python.exe verify_integrations.py
```

---

## 15. Known Limitations

- **API Keys Required for Live AI & Memory:** Live strategy generation requires a valid `GROQ_API_KEY`, and persistent cloud memory operations require a valid `HINDSIGHT_API_KEY`.
- **Synthetic Demo Dataset:** The included `data/sample_content.csv` contains 30 synthetic records for the fictional **TechNova** brand for demonstration purposes.
- **Automated Test Scope:** The `pytest` suite verifies SDK contracts, error/timeout handling, engagement math, duplicate prevention, brand isolation, and UI rendering using mocked `Hindsight` and `Groq` clients; live network calls are verified separately via `verify_integrations.py` once credentials are supplied.
- **Local Brand & Custom Post Storage:** Custom brand profiles (`data/local_brands.json`) and locally added posts (`data/custom_content.csv`) are stored on the local filesystem alongside Hindsight Cloud sync.

---

## 16. Future Enhancements

- Direct social platform integrations (LinkedIn, YouTube, Instagram APIs) for automated metrics ingestion.
- Scheduled background sync and periodic Hindsight mental model refreshes.
- Multi-user authentication and role-based team workspaces.
- Exportable strategy briefs (Markdown / PDF) and calendar scheduling view.

---

## 17. Team Members

| Name | Role | GitHub |
|---|---|---|
| *[Add Name]* | Full-Stack & AI Agent Developer | `[@handle](https://github.com/handle)` |
| *[Add Name]* | Marketing / QA & Testing | `[@handle](https://github.com/handle)` |

---

## 18. References

- **Hindsight Official Documentation:** https://hindsight.vectorize.io/
- **Hindsight GitHub Repository:** https://github.com/vectorize-io/hindsight
- **Groq API Documentation:** https://console.groq.com/docs
- **Groq Production Models:** https://console.groq.com/docs/models
- **Streamlit Documentation:** https://docs.streamlit.io/
- **Plotly Python Documentation:** https://plotly.com/python/
