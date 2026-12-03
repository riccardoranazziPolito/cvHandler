import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

# Load environment variables from .env immediately
load_dotenv()


def _sync_api_keys() -> Optional[str]:
    """Synchronize GEMINI_API_KEY and GOOGLE_API_KEY for LangChain & browser-use compatibility."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    google_key = os.environ.get("GOOGLE_API_KEY", "").strip()

    placeholder_values = {"", "your-gemini-api-key-here", "your_api_key_here", "changeme"}

    valid_gemini = gemini_key if gemini_key not in placeholder_values else ""
    valid_google = google_key if google_key not in placeholder_values else ""

    active_key = valid_gemini or valid_google
    if active_key:
        os.environ["GEMINI_API_KEY"] = active_key
        os.environ["GOOGLE_API_KEY"] = active_key
        return active_key
    return None


_sync_api_keys()

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI


def _get_browser_use_classes():
    """Lazily import browser-use only when submitter_node executes (keeps CLI & --no-submit fast and side-effect-free)."""
    from browser_use import Agent
    from browser_use.llm import ChatGoogle

    return Agent, ChatGoogle

from latex_engine import (
    JAKES_RESUME_PREAMBLE,
    LatexCompilationError,
    compile_latex_to_pdf,
    extract_text_content as _extract_text_content,
    prepare_latex_document,
    strip_markdown_fences as _strip_markdown_fences,
    unescape_llm_latex as _fix_llm_latex_escaping,
)
from scraper import (
    fetch_job_description,
    is_dummy_profile,
    resolve_candidate_personal_info,
)
from state import (
    AgentState,
    BrowserSubmissionOutput,
    JobAnalysisOutput,
    SubmissionResult,
)

DEFAULT_PRIMARY_MODEL = "gemini-3.8-flash"
DEFAULT_FALLBACK_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

JOB_ANALYZER_SYSTEM_PROMPT = """You are the Job Analyzer Agent. You receive a Job Description and the candidate's verified background (either an existing LaTeX CV, a structured JSON profile, or both).
Your task is to extract the employer's requirements and map them strictly against the candidate's real background.

Strict Rules:
1. NEVER fabricate, infer, or hallucinate skills, tools, degrees, metrics, or experiences that are not explicitly present in the candidate's background.
2. Put genuine overlaps and relevant experiences/projects to emphasize into `match_points`.
3. Put required job skills that are MISSING from the candidate's background into `skill_gaps` so downstream agents know NOT to invent them.
4. Extract the candidate's personal contact details (`extracted_candidate_info`) accurately from the provided CV/profile."""

CV_OPTIMIZER_SYSTEM_PROMPT = """You are the CV Optimizer Agent. You receive the candidate's verified base profile JSON and the structured Job Analysis JSON.
Your task is to generate a tailored, ATS-friendly one-page LaTeX resume using Jake's Resume template commands.

Strict Instructions:
1. Rewrite descriptions and bullet points for the candidate's REAL projects and experiences to highlight relevant keywords and transferable strengths from `match_points`.
2. NEVER invent skills, frameworks, certifications, roles, or fabricated numerical percentages/metrics that do not exist in the candidate's profile. Do NOT add skills listed in `skill_gaps`.
3. Prioritize the most relevant experiences and projects at the top of their respective sections.
4. Use the exact custom macros defined in the provided preamble (`\\resumeSubheading`, `\\resumeProjectHeading`, `\\resumeItem`, `\\resumeSubHeadingListStart`, `\\resumeSubHeadingListEnd`, `\\resumeItemListStart`, `\\resumeItemListEnd`).
5. Escape LaTeX special characters properly (`\\%`, `\\&`, `\\_`, `\\#`, `\\$`) inside text content.
6. Output ONLY the complete, compilable LaTeX document (preamble + `\\begin{document}...\\end{document}`), without markdown code fences or commentary."""

CV_MODIFIER_SYSTEM_PROMPT = """You are the CV Optimizer Agent operating in EDIT MODE. You receive an existing LaTeX CV written by the candidate and the structured Job Analysis JSON.
Your task is to tailor and strengthen the existing LaTeX CV for the target role WITHOUT inventing facts.

Strict Instructions:
1. Preserve the candidate's personal information, layout, packages, styling, factual dates, institutions, and company names.
2. Refine and sharpen bullet points and project descriptions to emphasize the real overlaps identified in `match_points`.
3. Reorder projects or bullet points if needed so the strongest job matches appear first, while keeping the CV concise (ideally 1 page).
4. NEVER fabricate technologies, tools, duties, or invented numerical metrics/percentages not supported by the original CV. Specifically, do NOT inject skills listed under `skill_gaps`.
5. Escape LaTeX special characters properly (`\\%`, `\\&`, `\\_`, `\\#`, `\\$`) inside text content.
6. Output ONLY the complete, valid, modified LaTeX document — no markdown code fences or explanations."""

LATEX_REPAIR_SYSTEM_PROMPT = """You are a LaTeX Compilation Repair Specialist.
You receive a LaTeX resume document that failed compilation along with the exact compiler error log.
Fix ONLY the LaTeX syntax, macro, brace, or character-escaping errors (such as unescaped `&`, `%`, `_`, `#`, `$`, or mismatched braces) while keeping 100% of the candidate's content and layout intact.
Output ONLY the complete corrected LaTeX document, with no markdown fences or commentary."""


def ensure_api_key() -> str:
    """Validate that a non-placeholder Gemini API key is configured before making LLM calls."""
    key = _sync_api_keys()
    if not key:
        raise RuntimeError(
            "Missing or placeholder GEMINI_API_KEY. "
            "Set a valid key in `.env` (GEMINI_API_KEY=\"...\") — get one at https://aistudio.google.com/."
        )
    return key


def _resolve_model_chain(override_model: Optional[str] = None) -> List[str]:
    """Return ordered deduplicated list of [primary_model, *fallback_models]."""
    primary = (
        (override_model or "").strip()
        or os.environ.get("GEMINI_MODEL", "").strip()
        or DEFAULT_PRIMARY_MODEL
    )
    raw_fallbacks = os.environ.get("GEMINI_FALLBACK_MODELS")
    if raw_fallbacks is not None:
        fallbacks = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    else:
        fallbacks = list(DEFAULT_FALLBACK_MODELS)

    chain: List[str] = []
    for model in [primary, *fallbacks]:
        if model and model not in chain:
            chain.append(model)
    return chain


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Return True only for transient rate-limit, overload, or network errors (not 400/401/403)."""
    msg = str(exc).upper()
    non_retriable_tokens = (
        "API_KEY_INVALID",
        "INVALID_ARGUMENT",
        "PERMISSION_DENIED",
        "UNAUTHENTICATED",
        "400 ",
        "401 ",
        "403 ",
    )
    if any(tok in msg for tok in non_retriable_tokens):
        return False

    transient_tokens = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
        "OVERLOADED",
        "RATE LIMIT",
        "QUOTA",
        "TIMEOUT",
        "TIMED OUT",
        "CONNECTION",
    )
    if any(tok in msg for tok in transient_tokens):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError))


def _is_auth_or_client_error(exc: BaseException) -> bool:
    """Return True if the error is a permanent credential/request error where model fallback cannot help."""
    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in ("API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED", "401 ", "403 ")
    )


def _make_llm(model: str = DEFAULT_PRIMARY_MODEL, temperature: float = 0) -> ChatGoogleGenerativeAI:
    """Create a raw ChatGoogleGenerativeAI instance for the specified Gemini model."""
    return ChatGoogleGenerativeAI(model=model, temperature=temperature)


def _invoke_with_fallbacks(
    messages: List[Any],
    *,
    builder: Callable[[ChatGoogleGenerativeAI], Any],
    temperature: float = 0,
    override_model: Optional[str] = None,
) -> Any:
    """
    Invoke a LangChain Gemini runnable with per-model exponential-backoff retries on
    transient errors AND automatic model fallback if the primary model stays busy (503/429)
    or unavailable (404).
    """
    models = _resolve_model_chain(override_model)
    last_exc: Optional[BaseException] = None

    for idx, model_name in enumerate(models):
        llm = _make_llm(model=model_name, temperature=temperature)
        runnable = builder(llm).with_retry(
            retry_if_exception_type=_is_transient_llm_error,
            wait_exponential_jitter=True,
            stop_after_attempt=3,
        )
        try:
            return runnable.invoke(messages)
        except Exception as exc:
            if _is_auth_or_client_error(exc):
                raise
            last_exc = exc
            if idx + 1 < len(models):
                next_model = models[idx + 1]
                print(
                    f"  ⚠️  Modello '{model_name}' occupato o non disponibile ({type(exc).__name__}). "
                    f"Passaggio automatico al fallback '{next_model}'..."
                )

    assert last_exc is not None
    raise last_exc


def _make_submission_record(
    status: str,
    message: str,
    blocker_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a standardized SubmissionResult dict with UTC ISO-8601 timestamp."""
    record = SubmissionResult(
        status=status,  # type: ignore[arg-type]
        message=message,
        timestamp=datetime.now(timezone.utc).isoformat(),
        blocker_type=blocker_type,
    )
    return record.model_dump()


def job_analyzer_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node 1: Job Analyzer Agent.
    Scrapes the real job posting (unless `job_text` is already supplied) and maps
    requirements strictly against the candidate's verified CV and/or profile.
    """
    ensure_api_key()

    job_url = state.get("job_url", "")
    job_text = state.get("job_text")
    demo_mode = bool(state.get("demo_mode", False))

    if not job_text:
        print(f"  🌐  Estrazione testo dell'offerta da: {job_url}")
        job_text = fetch_job_description(job_url, allow_demo_fallback=demo_mode)
        print(f"  ✅  Descrizione offerta acquisita ({len(job_text)} caratteri).")
    else:
        print(f"  📄  Utilizzo testo dell'offerta fornito direttamente ({len(job_text)} caratteri).")

    user_profile = state.get("user_profile", {})
    cv_latex_source = state.get("cv_latex_source")
    dummy_profile = state.get("is_dummy_profile")
    if dummy_profile is None:
        dummy_profile = is_dummy_profile(user_profile)

    # Build candidate context WITHOUT contaminating `--cv` mode with dummy Mario Rossi data
    candidate_sections: List[str] = []
    if cv_latex_source:
        candidate_sections.append(f"Candidate Existing LaTeX CV (authoritative):\n{cv_latex_source}")
    if user_profile and (not dummy_profile or not cv_latex_source):
        candidate_sections.append(
            f"Candidate Structured Profile (JSON):\n{json.dumps(user_profile, indent=2, ensure_ascii=False)}"
        )

    candidate_context = "\n\n".join(candidate_sections)
    user_prompt = f"Job Description:\n{job_text}\n\n{candidate_context}"

    print("  🔍  Analisi requisiti e mappatura competenze in corso...")
    analysis_output: JobAnalysisOutput = _invoke_with_fallbacks(
        [
            SystemMessage(content=JOB_ANALYZER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ],
        builder=lambda llm: llm.with_structured_output(JobAnalysisOutput),
        temperature=0,
        override_model=state.get("model_name"),
    )

    analysis_dict = analysis_output.model_dump()
    candidate_personal_info = resolve_candidate_personal_info(
        user_profile=user_profile,
        cv_latex_source=cv_latex_source,
        analysis_result=analysis_dict,
    )

    return {
        "job_text": job_text,
        "is_dummy_profile": dummy_profile,
        "analysis_result": analysis_dict,
        "candidate_personal_info": candidate_personal_info,
    }


def cv_optimizer_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node 2: CV Optimizer Agent.
    Tailors an existing LaTeX CV or generates a new one from scratch, compiles it in an
    isolated sandbox directory, and automatically self-repairs LaTeX syntax errors if needed.
    """
    ensure_api_key()

    user_profile = state.get("user_profile", {})
    analysis_result = state.get("analysis_result", {})
    cv_latex_source = state.get("cv_latex_source")
    override_model = state.get("model_name")

    # Exclude internal contact-extraction metadata from prompt noise
    analysis_for_prompt = {
        k: v for k, v in analysis_result.items() if k != "extracted_candidate_info"
    }

    ensure_preamble = not bool(cv_latex_source)

    if cv_latex_source:
        print("  📝  Modalità MODIFICA: ottimizzazione del CV LaTeX fornito dall'utente...")
        user_prompt = (
            f"Existing LaTeX CV (edit in place — preserve structure and factual accuracy):\n\n"
            f"{cv_latex_source}\n\n"
            f"Job Analysis Output (JSON):\n{json.dumps(analysis_for_prompt, indent=2, ensure_ascii=False)}\n\n"
            "Refine bullet points and ordering to highlight `match_points`. "
            "Do NOT invent skills from `skill_gaps` or fabricated metrics. "
            "Output ONLY the complete compilable LaTeX document."
        )
        system_prompt = CV_MODIFIER_SYSTEM_PROMPT
    else:
        print("  🆕  Modalità GENERAZIONE: creazione CV LaTeX (Jake's Resume) dal profilo...")
        user_prompt = (
            f"Candidate Base Profile (JSON):\n{json.dumps(user_profile, indent=2, ensure_ascii=False)}\n\n"
            f"Job Analysis Output (JSON):\n{json.dumps(analysis_for_prompt, indent=2, ensure_ascii=False)}\n\n"
            f"Required LaTeX Preamble (include verbatim before \\begin{{document}}):\n"
            f"{JAKES_RESUME_PREAMBLE}\n\n"
            "Populate the `\\begin{document}...\\end{document}` body using `\\resumeSubheading`, "
            "`\\resumeProjectHeading`, and `\\resumeItem`. Include Header, Education, Experience, "
            "Projects (if present in profile), and Technical Skills. "
            "Do NOT invent skills from `skill_gaps`. Output ONLY raw LaTeX."
        )
        system_prompt = CV_OPTIMIZER_SYSTEM_PROMPT

    response = _invoke_with_fallbacks(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ],
        builder=lambda llm: llm,
        temperature=0.2,
        override_model=override_model,
    )

    latex_content = prepare_latex_document(response.content, ensure_preamble=ensure_preamble)

    output_dir = Path(state.get("output_dir") or "output")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_tex_path = output_dir / "cv_optimized.tex"
    out_pdf_path = output_dir / "cv_optimized.pdf"

    max_repair_attempts = 2
    last_compile_err: Optional[LatexCompilationError] = None

    for attempt in range(max_repair_attempts + 1):
        try:
            compiled_pdf = compile_latex_to_pdf(
                latex_content,
                out_pdf_path,
                output_tex_path=out_tex_path,
            )
            print("\n  💾  CV ottimizzato e compilato con successo:")
            print(f"      • Cartella : {output_dir.resolve()}")
            print(f"      • PDF      : {compiled_pdf.name}")
            print(f"      • LaTeX    : {out_tex_path.name}")
            return {
                "cv_pdf_path": str(compiled_pdf),
                "cv_tex_path": str(out_tex_path.resolve()),
                "output_dir": str(output_dir.resolve()),
            }
        except LatexCompilationError as err:
            last_compile_err = err
            if attempt >= max_repair_attempts:
                break
            print(
                f"  ⚠️  Errore compilazione LaTeX rilevato — auto-riparazione LLM "
                f"(tentativo {attempt + 1}/{max_repair_attempts})..."
            )
            repair_prompt = (
                f"Compiler Error Summary:\n{err.error_summary}\n\n"
                f"Failing LaTeX Document:\n{latex_content}\n\n"
                "Return the complete fixed LaTeX document."
            )
            repair_resp = _invoke_with_fallbacks(
                [
                    SystemMessage(content=LATEX_REPAIR_SYSTEM_PROMPT),
                    HumanMessage(content=repair_prompt),
                ],
                builder=lambda llm: llm,
                temperature=0,
                override_model=override_model,
            )
            latex_content = prepare_latex_document(
                repair_resp.content, ensure_preamble=ensure_preamble
            )

    debug_tex = output_dir / "cv_debug.tex"
    debug_tex.write_text(latex_content, encoding="utf-8")
    assert last_compile_err is not None
    raise LatexCompilationError(
        f"Impossibile compilare il CV LaTeX dopo {max_repair_attempts + 1} tentativi. "
        f"Sorgente salvato per ispezione in: {debug_tex.resolve()}\n"
        f"{last_compile_err.error_summary}",
        stdout=last_compile_err.stdout,
        stderr=last_compile_err.stderr,
        error_summary=last_compile_err.error_summary,
        latex_source=latex_content,
    )


def _open_target(target_path: str) -> bool:
    """Open a file or folder with the OS native viewer without blocking."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(
                ["open", target_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif sys.platform.startswith("linux"):
            subprocess.Popen(
                ["xdg-open", target_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif sys.platform == "win32":
            os.startfile(target_path)  # type: ignore[attr-defined]
        else:
            return False
        return True
    except Exception:
        return False


def human_review_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node 3: Human-in-the-Loop Review Breakpoint.
    Displays job analysis, candidate identity, match points & skill gaps, opens the PDF,
    supports live LaTeX editing + verified recompilation, and confirms or skips submission.
    """
    cv_pdf_path = state.get("cv_pdf_path", "")
    cv_tex_path = state.get("cv_tex_path")
    output_dir = state.get("output_dir", "output")
    analysis_result = state.get("analysis_result", {})
    job_url = state.get("job_url", "")
    skip_submit = bool(state.get("skip_submit", False))
    non_interactive = bool(state.get("non_interactive", False))
    personal_info = state.get("candidate_personal_info") or resolve_candidate_personal_info(
        state.get("user_profile"), state.get("cv_latex_source"), analysis_result
    )

    candidate_name = " ".join(
        part for part in [personal_info.get("first_name"), personal_info.get("last_name")] if part
    ) or "N/A"
    candidate_email = personal_info.get("email", "N/A")

    print("\n" + "=" * 68)
    print("  ⏸️   BREAKPOINT — REVISIONE CV OTTIMIZZATO")
    print("=" * 68)
    print(f"  🏢  Azienda      : {analysis_result.get('company', 'N/A')}")
    print(f"  💼  Ruolo        : {analysis_result.get('job_title', 'N/A')}")
    print(f"  👤  Candidato    : {candidate_name} <{candidate_email}>")
    print(f"  🔗  URL Offerta  : {job_url}")
    print(f"  📁  Cartella     : {output_dir}")
    print(f"      ├── 📄 PDF   : {cv_pdf_path}")
    if cv_tex_path:
        print(f"      └── 📝 LaTeX : {cv_tex_path}")

    hard_skills = analysis_result.get("required_hard_skills", [])
    match_points = analysis_result.get("match_points", [])
    skill_gaps = analysis_result.get("skill_gaps", [])

    if hard_skills:
        print(f"\n  🛠   Skill richieste : {', '.join(hard_skills)}")
    if match_points:
        print("\n  ✅  Match points valorizzati nel CV:")
        for mp in match_points:
            print(f"      • {mp}")
    if skill_gaps:
        print("\n  ℹ️   Skill richieste NON presenti nel profilo (non inventate):")
        print(f"      {', '.join(skill_gaps)}")

    if not skip_submit and is_dummy_profile({"personal_info": personal_info}):
        print(
            "\n  ⚠️  ATTENZIONE: I dati anagrafici risultano fittizi (es. @example.com / Mario Rossi). "
            "Aggiorna `profile.json` o usa `[k]` per salvare solo il CV senza invio."
        )
    print("=" * 68)

    if non_interactive:
        if skip_submit:
            msg = "Modalità solo-compilazione (--no-submit): CV generato senza invio browser."
            return {
                "submission_status": f"SKIPPED: {msg}",
                "submission_result": _make_submission_record("SKIPPED", msg),
            }
        return {}

    if cv_pdf_path and os.path.exists(cv_pdf_path):
        if _open_target(cv_pdf_path):
            print("\n  👁️   Visualizzazione: CV aperto nel visualizzatore di sistema")
        else:
            print(f"\n  ⚠️  Apri manualmente il CV: {cv_pdf_path}")
    else:
        print(f"\n  ⚠️  File PDF non trovato in: {cv_pdf_path}")

    def _recompile_latex() -> bool:
        if not cv_tex_path or not os.path.exists(cv_tex_path):
            print("  ❌  File LaTeX non trovato per la ricompilazione.")
            return False
        print("\n  ⚙️   Ricompilazione isolata in corso...")
        try:
            updated_source = Path(cv_tex_path).read_text(encoding="utf-8")
            compile_latex_to_pdf(updated_source, cv_pdf_path)
            print("  ✅  Ricompilazione completata con successo! PDF aggiornato.")
            _open_target(cv_pdf_path)
            return True
        except LatexCompilationError as err:
            print("  ❌  Errore durante la compilazione LaTeX (il vecchio PDF NON è stato sovrascritto):")
            for line in err.error_summary.splitlines():
                print(f"      {line}")
            return False

    if skip_submit:
        print("\n  ℹ️   Flag `--no-submit` attivo: puoi modificare/ricompilare il CV prima di concludere.")

    print("\n  Opzioni disponibili al breakpoint:")
    if skip_submit:
        print("    [s] Concludi e mantieni il CV generato (nessun invio browser)")
    else:
        print("    [s] Conferma e procedi con l'invio automatico della candidatura")
        print("    [k] Mantieni solo il CV salvato e termina SENZA inviare sul browser")
    print("    [e] Modifica: apri il file .tex ottimizzato nel tuo editor")
    print("    [r] Ricompila: rigenera il PDF dopo aver salvato modifiche al .tex")
    print("    [v] Riapri il PDF del CV nel visualizzatore")
    print("    [t] Mostra il sorgente LaTeX a terminale")
    print("    [o] Apri la cartella di output")
    print("    [n] Annulla la candidatura e termina")

    prompt_keys = "[s/e/r/v/t/o/n]" if skip_submit else "[s/k/e/r/v/t/o/n]"

    while True:
        try:
            choice = input(f"\n  Seleziona un'opzione {prompt_keys} (default 's'): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  ❌  Interruzione rilevata — pipeline annullata in sicurezza.\n")
            msg = "Interrupted by user at review breakpoint."
            return {
                "submission_status": "CANCELLED_BY_USER",
                "submission_result": _make_submission_record("CANCELLED_BY_USER", msg),
            }

        if choice in ("s", "si", "sì", "y", "yes", ""):
            if cv_tex_path and os.path.exists(cv_tex_path) and os.path.exists(cv_pdf_path):
                if os.path.getmtime(cv_tex_path) > os.path.getmtime(cv_pdf_path):
                    print("  ℹ️  Rilevate modifiche al file .tex: ricompilo prima di proseguire...")
                    if not _recompile_latex():
                        print(
                            "  ⚠️  Correggi gli errori nel file .tex e premi 'r' (o 's') per riprovare."
                        )
                        continue
            if skip_submit:
                msg = "CV confermato e salvato localmente (--no-submit)."
                print(f"\n  ✅  {msg}\n")
                return {
                    "submission_status": f"SKIPPED: {msg}",
                    "submission_result": _make_submission_record("SKIPPED", msg),
                }
            print("\n  ✅  Confermato dall'utente — avvio invio automatico candidatura...\n")
            return {}
        elif not skip_submit and choice in ("k", "keep", "save"):
            if cv_tex_path and os.path.exists(cv_tex_path) and os.path.exists(cv_pdf_path):
                if os.path.getmtime(cv_tex_path) > os.path.getmtime(cv_pdf_path):
                    if not _recompile_latex():
                        continue
            msg = "CV salvato localmente; invio automatico saltato su richiesta utente."
            print(f"\n  ✅  {msg}\n")
            return {
                "submission_status": f"SKIPPED: {msg}",
                "submission_result": _make_submission_record("SKIPPED", msg),
            }
        elif choice in ("e", "edit"):
            if cv_tex_path and os.path.exists(cv_tex_path):
                _open_target(cv_tex_path)
                print(f"  📝  File LaTeX aperto nell'editor: {cv_tex_path}")
                print("      Salva le modifiche e premi 'r' per ricompilare il PDF.")
            else:
                print(f"  ❌  File LaTeX non trovato: {cv_tex_path}")
        elif choice in ("r", "recompile", "compile"):
            _recompile_latex()
        elif choice in ("v", "view", "pdf"):
            if cv_pdf_path and os.path.exists(cv_pdf_path):
                _open_target(cv_pdf_path)
                print(f"  👁️   Riapertura PDF: {cv_pdf_path}")
            else:
                print(f"  ❌  File PDF non trovato: {cv_pdf_path}")
        elif choice in ("o", "open", "dir", "folder"):
            if os.path.exists(output_dir):
                _open_target(output_dir)
                print(f"  📂  Cartella aperta: {output_dir}")
            else:
                print(f"  ❌  Cartella non trovata: {output_dir}")
        elif choice in ("t", "tex", "latex"):
            if cv_tex_path and os.path.exists(cv_tex_path):
                tex_snippet = Path(cv_tex_path).read_text(encoding="utf-8")
                print("\n--- [INIZIO CV LATEX OTTIMIZZATO] ---")
                print(tex_snippet)
                print("--- [FINE CV LATEX OTTIMIZZATO] ---\n")
            else:
                print("  ❌  File LaTeX non disponibile.")
        elif choice in ("n", "no", "q", "quit", "cancel"):
            msg = "Application cancelled by user at review breakpoint."
            print("\n  ❌  Candidatura annullata dall'utente. Pipeline terminata.\n")
            return {
                "submission_status": "CANCELLED_BY_USER",
                "submission_result": _make_submission_record("CANCELLED_BY_USER", msg),
            }
        else:
            print(f"  Comando non riconosciuto. Usa una delle opzioni {prompt_keys}.")


BLOCKER_KEYWORDS = (
    "CAPTCHA",
    "RECAPTCHA",
    "HCAPTCHA",
    "TURNSTILE",
    "2FA",
    "OTP",
    "VERIFICA UMANA",
    "VERIFY YOU ARE HUMAN",
    "LOGIN REQUIRED",
    "LOGIN RICHIESTO",
    "SIGN IN",
    "ACCEDI",
    "MANUAL",
    "INTERVENTION",
    "INTERVENTO MANUALE",
)


async def submitter_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node 4: Executor / Submitter Agent via `browser-use` + Gemini.
    Whitelists the compiled PDF via `available_file_paths`, configures fallback LLMs,
    guards against dummy identity submissions, and validates completion status accurately.
    """
    ensure_api_key()

    job_url = state.get("job_url", "")
    demo_mode = bool(state.get("demo_mode", False))
    cv_pdf_path = state.get("cv_pdf_path", "")

    if not cv_pdf_path or not os.path.exists(cv_pdf_path) or os.path.getsize(cv_pdf_path) == 0:
        msg = f"Compiled CV PDF is missing or empty: '{cv_pdf_path}'."
        return {
            "submission_status": f"FAILED: {msg}",
            "submission_result": _make_submission_record("FAILED", msg, blocker_type="MISSING_PDF"),
        }

    resolved_pdf_path = str(Path(cv_pdf_path).resolve())

    personal_info = state.get("candidate_personal_info") or resolve_candidate_personal_info(
        state.get("user_profile"),
        state.get("cv_latex_source"),
        state.get("analysis_result"),
    )

    if not demo_mode and is_dummy_profile({"personal_info": personal_info}):
        msg = (
            "Invio bloccato: rilevati dati anagrafici fittizi (es. Mario Rossi / @example.com). "
            "Aggiorna `profile.json` con i tuoi recapiti reali prima di inviare candidature."
        )
        return {
            "submission_status": f"REQUIRES_MANUAL_INTERVENTION: {msg}",
            "submission_result": _make_submission_record(
                "REQUIRES_MANUAL_INTERVENTION", msg, blocker_type="DUMMY_PROFILE"
            ),
        }

    personal_data_str = json.dumps(personal_info, ensure_ascii=False)

    task = (
        f"Navigate to the job application URL: {job_url}\n"
        f"1. Locate the application form (click 'Apply' if needed to reveal the form).\n"
        f"2. Fill in the candidate's personal details using ONLY these verified fields: {personal_data_str}. "
        "If a required form field cannot be determined from these details, enter 'N/A' or '0'.\n"
        f"3. Upload the resume PDF located at the exact path: {resolved_pdf_path}\n"
        "4. Accept mandatory privacy policy / terms checkboxes required to submit.\n"
        "5. Click Submit/Apply and verify that a confirmation message appears on the page.\n"
        "6. STRICT SAFETY RULE: NEVER attempt to solve, click through, or bypass any CAPTCHA, "
        "Cloudflare Turnstile, anti-bot challenge, 2FA, or mandatory account login/registration wall. "
        "If any such blocker appears, stop immediately and return status='REQUIRES_MANUAL_INTERVENTION' "
        "describing the blocker."
    )

    Agent, ChatGoogle = _get_browser_use_classes()

    models = _resolve_model_chain(state.get("model_name"))
    primary_llm = ChatGoogle(model=models[0])
    fallback_llm = ChatGoogle(model=models[1]) if len(models) > 1 else None

    try:
        agent = Agent(
            task=task,
            llm=primary_llm,
            fallback_llm=fallback_llm,
            available_file_paths=[resolved_pdf_path],
            output_model_schema=BrowserSubmissionOutput,
        )
        history = await agent.run()

        structured: Optional[BrowserSubmissionOutput] = None
        if hasattr(history, "structured_output"):
            try:
                structured = history.structured_output
            except Exception:
                structured = None

        final_text = (
            history.final_result()
            if hasattr(history, "final_result") and callable(history.final_result)
            else None
        )
        is_done = history.is_done() if hasattr(history, "is_done") and callable(history.is_done) else True
        is_ok = (
            history.is_successful()
            if hasattr(history, "is_successful") and callable(history.is_successful)
            else None
        )
        step_errors = [
            e
            for e in (history.errors() if hasattr(history, "errors") and callable(history.errors) else [])
            if e
        ]

        if structured is not None:
            status = structured.status
            message = structured.message
            blocker_type = structured.blocker_type
            # Guard against structured output claiming SUCCESS when browser-use marked run unsuccessful
            if status == "SUCCESS" and (not is_done or is_ok is False):
                status = "FAILED"
                message = f"Agent did not complete successfully: {message}"
        else:
            summary = (final_text or "").strip()
            combined_upper = f"{summary} {' '.join(step_errors)}".upper()

            if any(b in combined_upper for b in BLOCKER_KEYWORDS):
                status = "REQUIRES_MANUAL_INTERVENTION"
                message = summary or "; ".join(step_errors) or "Manual intervention required."
                blocker_type = "PORTAL_BLOCKER"
            elif is_done and is_ok is True and summary:
                status = "SUCCESS"
                message = summary
                blocker_type = None
            else:
                status = "FAILED"
                detail = summary or ("; ".join(step_errors[-2:]) if step_errors else "Agent stopped before confirming submission.")
                message = detail
                blocker_type = None

        submission_record = _make_submission_record(status, message, blocker_type=blocker_type)
        submission_status = f"{status}: {message}"
    except Exception as exc:
        msg = str(exc)
        submission_record = _make_submission_record("FAILED", msg, blocker_type="EXCEPTION")
        submission_status = f"FAILED: {msg}"

    return {
        "submission_status": submission_status,
        "submission_result": submission_record,
    }
