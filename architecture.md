# Pipeline Architecture

`cvHandler` operates as an asynchronous four-node **LangGraph** workflow (`main.py`) passing a typed `AgentState` (`state.py`) across specialized modules for scraping (`scraper.py`), LaTeX compilation (`latex_engine.py`), and LLM/browser orchestration (`agents.py`).

## Workflow Graph

```mermaid
flowchart LR
    START((START)) --> A["analyzer\n(job_analyzer_node)"]
    A --> B["optimizer\n(cv_optimizer_node)"]
    B --> C["human_review\n(human_review_node)"]
    C -->|"Confirmed"| D["submitter\n(submitter_node)"]
    C -->|"Cancelled / --no-submit / [k]"| END((END))
    D --> END
```

---

## Shared State Schema (`AgentState`)

```json
{
  "job_url": "string (target job posting URL)",
  "job_text": "string | null (scraped or user-supplied job description)",
  "demo_mode": "boolean",
  "user_profile": {
    "personal_info": {},
    "experiences": [],
    "education": [],
    "skills": []
  },
  "is_dummy_profile": "boolean (true when profile.json contains placeholder @example.com data)",
  "cv_latex_source": "string | null (existing .tex resume when --cv is used)",
  "analysis_result": {
    "job_title": "string",
    "company": "string",
    "required_hard_skills": ["string"],
    "required_soft_skills": ["string"],
    "match_points": ["string"],
    "skill_gaps": ["string"],
    "extracted_candidate_info": {}
  },
  "candidate_personal_info": {
    "first_name": "string",
    "last_name": "string",
    "email": "string",
    "phone": "string",
    "linkedin": "string",
    "github": "string",
    "location": "string"
  },
  "cv_pdf_path": "string (absolute path to output/cv_optimized.pdf)",
  "cv_tex_path": "string (absolute path to output/cv_optimized.tex)",
  "output_dir": "string",
  "skip_submit": "boolean",
  "non_interactive": "boolean",
  "model_name": "string | null",
  "submission_status": "string",
  "submission_result": {
    "status": "SUCCESS | FAILED | REQUIRES_MANUAL_INTERVENTION | CANCELLED_BY_USER | SKIPPED",
    "message": "string",
    "timestamp": "ISO-8601 UTC string",
    "blocker_type": "string | null"
  }
}
```

---

## Module Breakdown

### 1. Job Scraper & Candidate Identity (`scraper.py`)
- **Job Extraction (`fetch_job_description` & `extract_job_from_html`)**:
  - Fetches live URLs via `httpx` with redirect handling.
  - Parses embedded `application/ld+json` `schema.org/JobPosting` payloads (used by Greenhouse, Lever, SmartRecruiters, Ashby, etc.) alongside cleaned main-content Markdown (`BeautifulSoup` + `markdownify`).
  - Detects anti-bot challenges (Cloudflare Turnstile, CAPTCHA) and login walls (LinkedIn `/authwall`), failing fast with guidance to use `--job-file` rather than feeding invalid HTML to the analyzer.
- **Candidate Identity Resolution (`resolve_candidate_personal_info`)**:
  - Detects placeholder profiles (`mario.rossi@example.com`) via `is_dummy_profile()`.
  - Deterministically parses candidate name, email, phone, URLs, and location from the `.tex` header (`extract_contact_from_latex`) so `--cv` mode never contaminates analysis or browser submission with placeholder data.

### 2. Dual-Engine LaTeX Compiler (`latex_engine.py`)
- **Safe Output Normalization (`unescape_llm_latex` & `prepare_latex_document`)**:
  - Uses single-pass token-aware unescaping so single-line escaped LLM outputs unescape cleanly without corrupting `\newcommand`, `\noindent`, `\newpage`, or `\\` line breaks.
  - Prepends `% !TEX program = xelatex` when `fontspec` is used, guards pdfTeX-only primitives (`\glyphtounicode`, `\pdfgentounicode`) behind `\ifPDFTeX`, and normalizes invalid `article` options (`10.5pt` -> `10pt`).
- **Isolated Multi-Pass Compilation (`compile_latex_to_pdf`)**:
  - Compiles inside a fresh `tempfile.TemporaryDirectory`, runs a second pass automatically if `hyperref` labels changed, verifies `returncode == 0` and non-empty PDF output before updating `output/cv_optimized.pdf`, and leaves zero auxiliary build clutter in `output/`.

### 3. Multi-Agent Nodes & Resilience (`agents.py`)
- **Model Resilience (`_invoke_with_fallbacks`)**:
  - Retries only transient errors (`429`, `500`–`504`, `UNAVAILABLE`, `RESOURCE_EXHAUSTED`, network timeouts) and fails fast on `401`/`403` auth errors.
  - Automatically fails over across `GEMINI_MODEL` -> `GEMINI_FALLBACK_MODELS` (`gemini-3.8-flash` -> `gemini-4-hydrogen` -> `gemini-3.6-flash` -> `gemini-3.5-flash-lite`).
- **Self-Healing Optimizer (`cv_optimizer_node`)**:
  - If initial LaTeX compilation fails due to an unescaped character or macro mismatch, feeds the extracted `file:line:error` diagnostics back to Gemini for up to 2 automatic repair passes.
- **Verified Browser Submitter (`submitter_node`)**:
  - Lazily imports `browser-use`, whitelists `[cv_pdf_path]` via `available_file_paths`, blocks placeholder `@example.com` submissions outside `--demo`, enforces strict non-bypass rules for CAPTCHAs/2FA, and validates `BrowserSubmissionOutput` against `history.is_done()` / `history.is_successful()`.
