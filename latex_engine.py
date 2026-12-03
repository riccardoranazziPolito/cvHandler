import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional


class LatexCompilationError(RuntimeError):
    """Raised when LaTeX compilation fails to produce a valid PDF."""

    def __init__(
        self,
        message: str,
        *,
        stdout: str = "",
        stderr: str = "",
        error_summary: str = "",
        latex_source: str = "",
    ):
        super().__init__(message)
        self.stdout = stdout
        self.stderr = stderr
        self.error_summary = error_summary
        self.latex_source = latex_source


# Dual-engine (XeLaTeX + pdfLaTeX) compatible Jake's Resume preamble.
# Guards pdfTeX-only primitives (\glyphtounicode, \pdfgentounicode) behind \ifPDFTeX
# so compilation succeeds cleanly on XeLaTeX, LuaLaTeX, AND pdfLaTeX.
JAKES_RESUME_PREAMBLE = r"""% !TEX program = xelatex
%-------------------------
% Jake's Resume LaTeX Template
% Dual-engine compatible (XeLaTeX / LuaLaTeX / pdfLaTeX)
%-------------------------
\documentclass[letterpaper,11pt]{article}

\usepackage{iftex}
\ifPDFTeX
  \usepackage[T1]{fontenc}
  \usepackage[utf8]{inputenc}
  \input{glyphtounicode}
  \pdfgentounicode=1
\else
  \usepackage{fontspec}
\fi

\usepackage{latexsym}
\usepackage[empty]{fullpage}
\usepackage{titlesec}
\usepackage{marvosym}
\usepackage[usenames,dvipsnames]{color}
\usepackage{verbatim}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{fancyhdr}
\usepackage[english]{babel}
\usepackage{tabularx}

\pagestyle{fancy}
\fancyhf{}
\fancyfoot{}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}

\addtolength{\oddsidemargin}{-0.5in}
\addtolength{\evensidemargin}{-0.5in}
\addtolength{\textwidth}{1in}
\addtolength{\topmargin}{-.5in}
\addtolength{\textheight}{1.0in}

\urlstyle{same}
\raggedbottom
\raggedright
\setlength{\tabcolsep}{0in}

\titleformat{\section}{
  \vspace{-4pt}\scshape\raggedright\large
}{}{0em}{}[\color{black}\titlerule \vspace{-5pt}]

%--- Custom commands ---
\newcommand{\resumeItem}[1]{\item\small{{#1 \vspace{-2pt}}}}

\newcommand{\resumeSubheading}[4]{
  \vspace{-2pt}\item
  \begin{tabular*}{0.97\textwidth}[t]{l@{\extracolsep{\fill}}r}
    \textbf{#1} & #2 \\
    \textit{\small#3} & \textit{\small #4} \\
  \end{tabular*}\vspace{-7pt}
}

\newcommand{\resumeProjectHeading}[2]{
  \item
  \begin{tabular*}{0.97\textwidth}{l@{\extracolsep{\fill}}r}
    \small#1 & #2 \\
  \end{tabular*}\vspace{-7pt}
}

\newcommand{\resumeSubItem}[1]{\resumeItem{#1}\vspace{-4pt}}
\renewcommand\labelitemii{$\vcenter{\hbox{\tiny$\bullet$}}$}
\newcommand{\resumeSubHeadingListStart}{\begin{itemize}[leftmargin=0.15in, label={}]}
\newcommand{\resumeSubHeadingListEnd}{\end{itemize}}
\newcommand{\resumeItemListStart}{\begin{itemize}}
\newcommand{\resumeItemListEnd}{\end{itemize}\vspace{-5pt}}
"""


def extract_text_content(content: Any) -> str:
    """Extract plain string content from LangChain str or multimodal block lists."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def strip_markdown_fences(text: Any) -> str:
    """Strip markdown ```latex ... ``` fences and any surrounding LLM commentary."""
    raw = extract_text_content(text).strip()

    # If wrapped in a fenced block anywhere in the output, extract the fenced content
    fence_match = re.search(r"```(?:latex|tex)?\s*\n(.*?)```", raw, re.S | re.I)
    if fence_match:
        raw = fence_match.group(1).strip()
    elif raw.startswith("```"):
        lines = raw.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()

    return raw


_ESCAPE_MAP = {
    "\\": "\\",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    '"': '"',
}


def unescape_llm_latex(text: str) -> str:
    """
    Safely unescape single-line Python/JSON-escaped LaTeX returned by some LLMs
    WITHOUT corrupting valid LaTeX commands starting with 'n'/'t'/'r' (e.g., \\newcommand,
    \\noindent, \\newpage, \\textbf) or line breaks followed by text (\\\\Next).
    """
    cleaned = text.strip()

    # Case A: Entire response is a valid JSON string literal
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, str):
                return parsed
        except Exception:
            pass

    # Case B: Single-line output containing literal \n escape sequences
    if "\n" not in cleaned and "\\n" in cleaned:
        cleaned = re.sub(r'\\(\\|n|r|t|")', lambda m: _ESCAPE_MAP[m.group(1)], cleaned)

    return cleaned


def prepare_latex_document(raw_llm_output: Any, *, ensure_preamble: bool = False) -> str:
    """
    Normalize, sanitize, and finalize LLM-generated LaTeX source code for compilation.
    """
    text = unescape_llm_latex(strip_markdown_fences(raw_llm_output))

    # Trim any conversational chatter after \end{document}
    end_idx = text.rfind(r"\end{document}")
    if end_idx != -1:
        text = text[: end_idx + len(r"\end{document}")]

    # Trim any conversational chatter before % !TEX / \documentclass / \begin{document}
    doc_match = re.search(r"(%\s*!TEX[^\n]*\n|\\documentclass\b|\\begin\{document\})", text)
    if doc_match and doc_match.start() > 0:
        prefix = text[: doc_match.start()]
        # Only trim if prefix is non-comment prose
        if not all(line.strip().startswith("%") or not line.strip() for line in prefix.splitlines()):
            text = text[doc_match.start() :]

    # Prepend Jake's Resume preamble in Generate Mode if model emitted only the body
    if ensure_preamble and r"\documentclass" not in text:
        if r"\begin{document}" not in text:
            text = f"\\begin{{document}}\n{text}\n\\end{{document}}"
        text = JAKES_RESUME_PREAMBLE.rstrip() + "\n\n" + text.lstrip()

    # Fix standard article invalid 10.5pt option (article supports 10pt, 11pt, 12pt)
    text = re.sub(
        r"(\\documentclass\[[^\]]*?)\b10\.5pt\b([^\]]*\]\{article\})",
        r"\g<1>10pt\g<2>",
        text,
    )

    # Replace Noto Sans with Helvetica when fontspec is used on macOS
    text = text.replace("{Noto Sans}", "{Helvetica}")

    # Guard pdfTeX-only primitives if an LLM repeated an unguarded glyphtounicode block
    if r"\input{glyphtounicode}" in text and r"\ifPDFTeX" not in text:
        if r"\usepackage{iftex}" not in text:
            text = re.sub(
                r"(\\documentclass[^\n]*\n)",
                r"\1\\usepackage{iftex}\n",
                text,
                count=1,
            )
        text = text.replace(r"\input{glyphtounicode}", r"\ifPDFTeX\input{glyphtounicode}\fi")
        text = text.replace(r"\pdfgentounicode=1", r"\ifPDFTeX\pdfgentounicode=1\fi")

    # Add XeLaTeX magic comment when fontspec is used so external editors don't run pdflatex
    if r"\usepackage{fontspec}" in text and "!TEX program" not in text[:200]:
        text = "% !TEX program = xelatex\n" + text

    return text.strip() + "\n"


def extract_latex_errors(log_text: str, max_lines: int = 25) -> str:
    """Extract concise, actionable LaTeX error lines from compiler output."""
    if not log_text:
        return "No compiler output captured."

    lines = log_text.splitlines()
    captured: List[str] = []
    file_line_err = re.compile(r"^.*:\d+: .+")

    for idx, line in enumerate(lines):
        if line.startswith("!") or file_line_err.match(line) or "Fatal error" in line:
            start = max(0, idx - 1)
            end = min(len(lines), idx + 4)
            for ctx in lines[start:end]:
                if ctx not in captured:
                    captured.append(ctx)
            if len(captured) >= max_lines:
                break

    if captured:
        return "\n".join(captured[:max_lines])
    return "\n".join(lines[-max_lines:])


def resolve_latex_compiler(latex_source: str) -> str:
    """Select an available TeX engine compatible with the document."""
    uses_fontspec = r"\usepackage{fontspec}" in latex_source and r"\ifPDFTeX" not in latex_source
    candidates = ["xelatex", "lualatex"] if uses_fontspec else ["xelatex", "lualatex", "pdflatex"]

    for engine in candidates:
        path = shutil.which(engine)
        if path:
            return path

    # Check standard macOS MacTeX location even if PATH isn't updated in GUI/IDE shell
    for engine in candidates:
        mactex_bin = Path("/Library/TeX/texbin") / engine
        if mactex_bin.exists():
            return str(mactex_bin)

    needed = "xelatex or lualatex (required by fontspec)" if uses_fontspec else "xelatex / pdflatex"
    raise LatexCompilationError(
        f"No compatible LaTeX compiler found ({needed}). "
        "Install MacTeX (`brew install --cask mactex-no-gui`) or TeX Live."
    )


def compile_latex_to_pdf(
    latex_source: str,
    output_pdf_path: Path | str,
    *,
    output_tex_path: Optional[Path | str] = None,
    timeout: int = 60,
) -> Path:
    """
    Compile `latex_source` inside an isolated temporary directory (up to 2 passes
    to resolve hyperref labels), verify zero exit status and non-empty PDF output,
    and copy only the clean PDF to `output_pdf_path`.
    """
    out_pdf = Path(output_pdf_path)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    if output_tex_path is not None:
        out_tex = Path(output_tex_path)
        out_tex.parent.mkdir(parents=True, exist_ok=True)
        out_tex.write_text(latex_source, encoding="utf-8")

    compiler = resolve_latex_compiler(latex_source)

    with tempfile.TemporaryDirectory(prefix="cvhandler_tex_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        tmp_tex = tmp_path / "cv.tex"
        tmp_pdf = tmp_path / "cv.pdf"
        tmp_tex.write_text(latex_source, encoding="utf-8")

        cmd = [
            compiler,
            "-interaction=nonstopmode",
            "-file-line-error",
            f"-output-directory={tmp_path}",
            str(tmp_tex),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        # Run second pass if cross-references / hyperref page labels changed
        if (
            result.returncode == 0
            and tmp_pdf.exists()
            and ("Rerun to get" in result.stdout or "has changed" in result.stdout)
        ):
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

        if result.returncode != 0 or not tmp_pdf.exists() or tmp_pdf.stat().st_size == 0:
            combined_log = (result.stdout or "") + "\n" + (result.stderr or "")
            summary = extract_latex_errors(combined_log)
            raise LatexCompilationError(
                f"LaTeX compilation failed (exit code {result.returncode}):\n{summary}",
                stdout=result.stdout or "",
                stderr=result.stderr or "",
                error_summary=summary,
                latex_source=latex_source,
            )

        shutil.copy2(tmp_pdf, out_pdf)

    return out_pdf.resolve()
