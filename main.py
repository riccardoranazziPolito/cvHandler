import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from .env immediately before importing local modules
load_dotenv()

from langgraph.graph import END, START, StateGraph

from agents import (
    cv_optimizer_node,
    ensure_api_key,
    human_review_node,
    job_analyzer_node,
    submitter_node,
)
from latex_engine import LatexCompilationError
from scraper import JobExtractionError, is_dummy_profile
from state import AgentState

DEFAULT_PROFILE_PATH = "profile.json"
DEMO_PLACEHOLDER_URL = "https://example.com/jobs/ai-data-engineer-demo"


def build_graph():
    """Build and compile the LangGraph workflow for CV optimization and job submission."""
    workflow = StateGraph(AgentState)

    workflow.add_node("analyzer", job_analyzer_node)
    workflow.add_node("optimizer", cv_optimizer_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("submitter", submitter_node)

    def route_after_review(state: AgentState) -> str:
        status = state.get("submission_status", "")
        if (
            state.get("skip_submit")
            or status == "CANCELLED_BY_USER"
            or status.startswith("SKIPPED")
        ):
            return "__end__"
        return "submitter"

    workflow.add_edge(START, "analyzer")
    workflow.add_edge("analyzer", "optimizer")
    workflow.add_edge("optimizer", "human_review")
    workflow.add_conditional_edges(
        "human_review",
        route_after_review,
        {"submitter": "submitter", "__end__": END},
    )
    workflow.add_edge("submitter", END)

    return workflow.compile()


def load_profile(filepath: str = DEFAULT_PROFILE_PATH, *, explicit: bool = False) -> dict:
    """
    Load candidate profile JSON.
    Creates a sample `profile.json` ONLY when using the default path and no file exists;
    fails fast with a clear error if an explicitly supplied `--profile` path is missing.
    """
    path = Path(filepath)
    if not path.exists():
        if explicit:
            print(f"  ❌  File profilo non trovato: {filepath}", file=sys.stderr)
            sys.exit(1)
        dummy_profile = {
            "personal_info": {
                "first_name": "Mario",
                "last_name": "Rossi",
                "email": "mario.rossi@example.com",
                "phone": "+39 333 1234567",
                "linkedin": "https://linkedin.com/in/mariorossi",
                "github": "https://github.com/mariorossi",
            },
            "experiences": [
                {
                    "role": "AI & Data Engineering Intern",
                    "company": "DataLab Srl",
                    "period": "2025 - 2026",
                    "description": "Sviluppo di pipeline dati distribuite in PySpark e modelli ML in Python.",
                }
            ],
            "education": [
                {
                    "degree": "M.Sc. in Computer Engineering - AI & Data Analytics",
                    "institution": "Politecnico di Torino",
                    "year": "2026",
                }
            ],
            "skills": ["Python", "PySpark", "Machine Learning", "Docker", "SQL"],
        }
        path.write_text(json.dumps(dummy_profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"  ❌  JSON non valido in '{filepath}': {exc}", file=sys.stderr)
        sys.exit(1)


def load_latex_cv(filepath: str) -> str:
    """Read an existing `.tex` CV file and return its source code."""
    path = Path(filepath)
    if not path.exists():
        print(f"  ❌  File LaTeX non trovato: {filepath}", file=sys.stderr)
        sys.exit(1)
    if path.suffix.lower() not in (".tex", ".latex"):
        print(f"  ⚠️  Attenzione: '{filepath}' non ha estensione .tex — verrà caricato comunque.")
    content = path.read_text(encoding="utf-8")
    print(f"  📂  CV LaTeX caricato: {filepath} ({len(content)} caratteri)")
    return content


def load_job_text_file(filepath: str) -> str:
    """Read a local job description text/markdown file."""
    path = Path(filepath)
    if not path.exists():
        print(f"  ❌  File descrizione offerta non trovato: {filepath}", file=sys.stderr)
        sys.exit(1)
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        print(f"  ❌  Il file '{filepath}' è vuoto.", file=sys.stderr)
        sys.exit(1)
    return content


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="cvHandler — pipeline multi-agente per ottimizzazione CV LaTeX e candidature automatizzate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Esempi di utilizzo:
  # Modifica di un CV LaTeX esistente da URL reale
  python main.py --cv ./cv/cv.tex --url "https://boards.greenhouse.io/company/jobs/123"

  # Solo generazione/ottimizzazione CV da file di testo (es. LinkedIn) senza invio browser
  python main.py --cv ./cv/cv.tex --job-file ./jd.txt --no-submit

  # Test rapido end-to-end con annuncio dimostrativo integrato
  python main.py --cv ./cv/cv.tex --demo
        """,
    )
    parser.add_argument(
        "--url",
        "-u",
        type=str,
        default=None,
        help="URL dell'offerta di lavoro (racchiudi sempre tra virgolette in zsh/bash)",
    )
    parser.add_argument(
        "--job-file",
        "-j",
        type=str,
        default=None,
        metavar="FILE.txt",
        help="Percorso a un file .txt/.md con il testo dell'annuncio (utile per portali con login come LinkedIn)",
    )
    parser.add_argument(
        "--job-text",
        type=str,
        default=None,
        metavar="TEXT",
        help="Testo grezzo dell'offerta passato direttamente da riga di comando",
    )
    parser.add_argument(
        "--cv",
        "-c",
        type=str,
        default=None,
        metavar="FILE.tex",
        help="Percorso al CV LaTeX esistente da ottimizzare (se omesso, genera da zero usando profile.json)",
    )
    parser.add_argument(
        "--profile",
        "-p",
        type=str,
        default=None,
        metavar="FILE.json",
        help=f"Percorso al file profilo JSON (default: {DEFAULT_PROFILE_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="output",
        metavar="DIR",
        help="Cartella dove salvare il CV ottimizzato (default: output)",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Modello Gemini primario da usare (default: GEMINI_MODEL o gemini-3.8-flash)",
    )
    parser.add_argument(
        "--no-submit",
        action="store_true",
        help="Genera, compila e revisiona il CV senza avviare l'invio automatico sul browser",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Salta la pausa interattiva al breakpoint (consigliato insieme a --no-submit per esecuzioni batch)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Esegue la pipeline con un'offerta dimostrativa integrata (attiva --no-submit automaticamente se non c'è --url)",
    )

    args = parser.parse_args(argv)

    if not any([args.url, args.job_file, args.job_text, args.demo]):
        parser.error(
            "Specifica almeno una sorgente per l'offerta di lavoro: "
            "`--url URL`, `--job-file FILE.txt`, `--job-text \"...\"`, oppure `--demo`."
        )

    return args


async def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    try:
        ensure_api_key()
    except RuntimeError as err:
        print(f"\n  ❌  {err}\n", file=sys.stderr)
        return 1

    profile_path = args.profile or DEFAULT_PROFILE_PATH
    user_profile = load_profile(profile_path, explicit=args.profile is not None)
    dummy_prof = is_dummy_profile(user_profile)

    cv_latex_source = load_latex_cv(args.cv) if args.cv else None

    job_text: Optional[str] = None
    if args.job_file:
        job_text = load_job_text_file(args.job_file)
    elif args.job_text:
        job_text = args.job_text.strip()

    effective_url = args.url or (DEMO_PLACEHOLDER_URL if args.demo else "")
    # Automatically disable browser submission when no real URL exists to submit to
    skip_submit = bool(args.no_submit or not args.url)

    print("\n" + "=" * 64)
    print("  🚀  cvHandler — Avvio Pipeline")
    print("=" * 64)
    if args.url:
        print(f"  🔗  URL offerta : {args.url}")
    elif args.job_file:
        print(f"  📄  File offerta: {args.job_file}")
    elif args.demo:
        print("  🧪  Offerta     : Modalità DEMO integrata")
    else:
        print("  📝  Offerta     : Testo inline (--job-text)")

    if cv_latex_source:
        print(f"  📄  CV LaTeX    : {args.cv}  →  modalità MODIFICA")
        if dummy_prof and args.profile is None:
            print("  👤  Profilo     : estratto dal CV LaTeX (profile.json fittizio ignorato)")
        else:
            print(f"  👤  Profilo     : {profile_path}")
    else:
        print("  📄  CV LaTeX    : non fornito  →  modalità GENERAZIONE da zero")
        print(f"  👤  Profilo     : {profile_path}" + (" (⚠️ dati fittizi di esempio)" if dummy_prof else ""))

    print(f"  📁  Output dir  : {args.output_dir}/")
    print(f"  🤖  Invio web   : {'DISATTIVATO (--no-submit / solo CV)' if skip_submit else 'ATTIVO (dopo revisione)'}")
    print("=" * 64 + "\n")

    initial_state: AgentState = {
        "job_url": effective_url,
        "job_text": job_text,
        "demo_mode": bool(args.demo),
        "user_profile": user_profile,
        "is_dummy_profile": dummy_prof,
        "cv_latex_source": cv_latex_source,
        "analysis_result": {},
        "cv_pdf_path": "",
        "output_dir": args.output_dir,
        "skip_submit": skip_submit,
        "non_interactive": bool(args.yes),
        "model_name": args.model,
        "submission_status": "PENDING",
    }

    app = build_graph()

    try:
        final_state = await app.ainvoke(initial_state)
    except (JobExtractionError, LatexCompilationError, RuntimeError) as err:
        print(f"\n  ❌  Errore pipeline: {err}\n", file=sys.stderr)
        return 1

    print("\n" + "=" * 64)
    print("  🏁  PIPELINE COMPLETATA — RIEPILOGO FINALE")
    print("=" * 64)
    if final_state.get("cv_pdf_path"):
        print(f"  📄  CV PDF salvato    : {final_state['cv_pdf_path']}")
    if final_state.get("cv_tex_path"):
        print(f"  📝  CV LaTeX salvato  : {final_state['cv_tex_path']}")
    print(f"  📬  Stato candidatura : {final_state.get('submission_status', 'N/A')}")
    print("=" * 64 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
