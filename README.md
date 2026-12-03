# cvHandler

An end-to-end multi-agent pipeline built with **LangGraph**, **Google Gemini**, **XeLaTeX / pdfLaTeX**, and **browser-use** to scrape and analyze job postings, tailor ATS-friendly LaTeX resumes (by refining an existing `.tex` CV or generating one from scratch), pause at an interactive human review breakpoint, and optionally submit applications via browser automation.

---

## Architecture & Workflow

The pipeline runs as a compiled **LangGraph** workflow over a typed `AgentState` with a dedicated **human-in-the-loop review breakpoint** prior to any browser action:

```mermaid
flowchart TD
    A["1. Job Analyzer Agent\n(Scrapes URL / JSON-LD or reads file + maps verified skills & gaps)"] --> B["2. CV Optimizer Agent\n(Tailors or generates LaTeX CV + isolated compile + self-healing repair)"]
    B --> C["⏸️ 3. Human Review Breakpoint\n(Previews PDF, live edit & verified recompile)"]
    C -->|"Confirm & Submit [s]"| D["4. Submitter Agent\n(Whitelisted PDF upload & structured verification via browser-use)"]
    C -->|"Keep CV Only [k] / --no-submit"| E["Saved Locally\n(SKIPPED)"]
    C -->|"Cancel [n]"| F["Pipeline Terminated\n(CANCELLED_BY_USER)"]
```

1. **Job Analyzer Agent (`job_analyzer_node`)**:
   - Acquires the job posting from `--url` (via `httpx`, `schema.org/JobPosting` JSON-LD extraction, and Markdown conversion) or directly from `--job-file` / `--job-text` (for login-gated portals such as LinkedIn).
   - Evaluates requirements strictly against the candidate's verified LaTeX CV and/or JSON profile, separating real `match_points` from missing `skill_gaps` to prevent skill hallucination.
   - Synchronizes candidate contact details directly from the LaTeX CV when `--cv` is used so placeholder `profile.json` entries never leak into analysis or form submission.

2. **CV Optimizer Agent (`cv_optimizer_node`)**:
   - **Edit Mode (`--cv FILE.tex`)**: Refines bullet points and project ordering in your existing LaTeX CV while preserving layout, factual history, and personal details.
   - **Generate Mode (no `--cv`)**: Generates a complete resume from `profile.json` using a dual-engine (`XeLaTeX` + `pdfLaTeX`) Jake's Resume template.
   - Compiles inside an isolated temporary directory (running 2 passes when needed to resolve `hyperref` labels, keeping `output/` free of `.aux`/`.log` clutter) and automatically performs **up to 2 LLM self-repair passes** if a LaTeX syntax/escaping error occurs.

3. **Human Review Breakpoint (`human_review_node`)**:
   - Displays company, role, candidate identity, match points, and non-fabricated `skill_gaps`, and opens `output/cv_optimized.pdf` in the native viewer.
   - Supports live `.tex` editing and verified recompilation (preventing stale PDFs from masking LaTeX errors), plus `[k]` to save the tailored CV locally without launching browser submission.

4. **Executor / Submitter Agent (`submitter_node`)**:
   - Lazily loads **`browser-use`** with `available_file_paths` security whitelisting for `cv_optimized.pdf`, automatic Gemini fallback models, dummy-profile safety blocking, and structured `BrowserSubmissionOutput` verification.
   - Immediately stops and flags `REQUIRES_MANUAL_INTERVENTION` if CAPTCHA, Cloudflare Turnstile, 2FA, or mandatory login walls appear.

---

## Project Structure

```text
cvHandler/
├── cv/
│   └── cv.tex               # Candidate LaTeX CV source
├── output/                  # Generated & compiled CVs (git-ignored)
│   ├── cv_optimized.pdf     # Compiled PDF resume
│   └── cv_optimized.tex     # Tailored LaTeX source code
├── tests/
│   └── test_pipeline.py     # Automated unit & integration test suite
├── main.py                  # CLI entrypoint & LangGraph builder
├── agents.py                # Analyzer, Optimizer, Review Breakpoint, and Submitter nodes
├── scraper.py               # Job HTML/JSON-LD scraper & LaTeX contact extractor
├── latex_engine.py          # LaTeX sanitization, dual-engine preamble & isolated compiler
├── state.py                 # Pydantic schemas & LangGraph AgentState TypedDict
├── profile.json             # Base candidate profile JSON (used in Generate Mode)
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variables template
├── architecture.md          # Detailed technical architecture specification
└── README.md                # User guide
```

---

## Prerequisites

- **Python**: 3.11+ (tested on Python 3.13)
- **Google Gemini API Key**: Obtainable via [Google AI Studio](https://aistudio.google.com/)
- **LaTeX Compiler (`xelatex` recommended, `pdflatex` also supported in Generate Mode)**:
  - macOS: `brew install --cask mactex-no-gui`
  - Linux: `sudo apt-get install texlive-xetex texlive-fonts-recommended`

---

## Installation & Setup

1. **Clone the repository & create a virtual environment**:
   ```bash
   git clone https://github.com/riccardoranazziPolito/cvHandler.git
   cd cvHandler
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Install Chromium for `browser-use`** *(only needed for automated browser submission)*:
   ```bash
   browser-use install
   ```

4. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL` / `GEMINI_FALLBACK_MODELS` for automatic failover on `503`/`429` overload):
   ```env
   GEMINI_API_KEY="your-gemini-api-key-here"
   GEMINI_MODEL="gemini-3.8-flash"
   GEMINI_FALLBACK_MODELS="gemini-4-hydrogen,gemini-3.6-flash,gemini-3.5-flash-lite"
   ```

---

## CLI Options & Usage

```text
usage: main.py [-h] [--url URL] [--job-file FILE.txt] [--job-text TEXT]
               [--cv FILE.tex] [--profile FILE.json] [--output-dir DIR]
               [--model MODEL] [--no-submit] [--yes] [--demo]
```

| Option | Description |
|---|---|
| `--url`, `-u URL` | Target job posting URL (wrap in quotes in `zsh`/`bash`). |
| `--job-file`, `-j FILE` | Local `.txt`/`.md` file containing the job description (ideal for LinkedIn or login-walled portals). |
| `--job-text TEXT` | Inline raw job description text. |
| `--cv`, `-c FILE.tex` | Existing LaTeX CV to tailor in Edit Mode. If omitted, generates from `profile.json`. |
| `--profile`, `-p FILE` | Candidate profile JSON path (default: `profile.json`). |
| `--output-dir`, `-o DIR` | Output directory for `cv_optimized.pdf` and `cv_optimized.tex` (default: `output`). |
| `--model`, `-m MODEL` | Override primary Gemini model (default: `GEMINI_MODEL` or `gemini-3.8-flash`). |
| `--no-submit` | Optimize and compile the CV without running automated browser submission. |
| `--yes`, `-y` | Skip interactive terminal prompt (combine with `--no-submit` for non-interactive runs). |
| `--demo` | Run with a built-in sample job description (`--no-submit` enabled automatically if `--url` is omitted). |

### Examples

```bash
# 1. Tailor an existing LaTeX CV for a live job URL and review before submitting
python main.py --cv ./cv/cv.tex --url "https://boards.greenhouse.io/company/jobs/12345"

# 2. Tailor a CV from a saved LinkedIn job description file (compile & review only, no browser submission)
python main.py --cv ./cv/cv.tex --job-file ./job_description.txt --no-submit

# 3. Quick end-to-end demo run
python main.py --cv ./cv/cv.tex --demo
```

---

## Human Review Breakpoint Controls

| Key | Action | Description |
|---|---|---|
| **`s`** (or Enter) | **Confirm & Submit** | Recompiles if `.tex` changed (aborting if syntax errors exist) and proceeds to browser submission (or finishes if `--no-submit` is active). |
| **`k`** | **Keep CV Only** | Saves the tailored PDF/LaTeX and exits cleanly (`SKIPPED`) without launching browser submission. |
| **`e`** | **Edit LaTeX** | Opens `output/cv_optimized.tex` in your default editor. |
| **`r`** | **Recompile** | Runs isolated LaTeX compilation and refreshes the PDF viewer. |
| **`v`** | **View PDF** | Re-opens `output/cv_optimized.pdf` in the system viewer. |
| **`t`** | **Terminal Source** | Prints `output/cv_optimized.tex` to stdout. |
| **`o`** | **Open Folder** | Opens `output/` in Finder / file manager. |
| **`n`** | **Cancel & Exit** | Terminates the pipeline without submitting (`CANCELLED_BY_USER`). |

---

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
