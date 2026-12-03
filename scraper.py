import json
import re
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md


class JobExtractionError(RuntimeError):
    """Raised when a job description cannot be extracted from the target URL."""


DUMMY_EMAIL_DOMAINS = {"example.com", "example.org", "example.net", "test.com"}
PLACEHOLDER_HOSTS = {"example.com", "www.example.com", "jobs.example.com", "localhost"}

DEFAULT_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,it-IT;q=0.8,it;q=0.7",
}

ANTIBOT_PATTERNS = (
    "cf-turnstile",
    "verify you are human",
    "just a moment...",
    "enable javascript and cookies to continue",
    "g-recaptcha",
    "hcaptcha",
)

DEMO_JOB_TEXT = (
    "Job Posting (DEMO MODE)\n"
    "Position: AI & Data Engineer\n"
    "Company: TechCorp AI\n"
    "Location: Turin / Hybrid\n"
    "Requirements: Python, Machine Learning, PyTorch, Scikit-learn, RAG / LLM pipelines, "
    "Apache Spark, SQL (PostgreSQL), Git. Strong problem-solving, teamwork, and clear "
    "technical communication."
)


def is_placeholder_url(url: str) -> bool:
    """Return True if the URL is empty or points to a dummy example domain."""
    if not url or not url.strip():
        return True
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return True
    host = parsed.hostname.lower() if parsed.hostname else ""
    return host in PLACEHOLDER_HOSTS or host.endswith(".example.com")


def is_dummy_profile(profile: Optional[Dict[str, Any]]) -> bool:
    """Detect whether the loaded profile JSON is the default Mario Rossi placeholder."""
    if not profile:
        return True
    personal = profile.get("personal_info") if isinstance(profile.get("personal_info"), dict) else profile
    email = str(personal.get("email", "")).strip().lower()
    first = str(personal.get("first_name", "")).strip().lower()
    last = str(personal.get("last_name", "")).strip().lower()

    if email and "@" in email:
        domain = email.rsplit("@", 1)[-1]
        if domain in DUMMY_EMAIL_DOMAINS:
            return True
    if first == "mario" and last == "rossi":
        return True
    return False


def _strip_latex_commands(value: str, *, preserve_newlines: bool = False) -> str:
    """Convert a short LaTeX snippet into clean plain text."""
    # Remove LaTeX line comments (ignoring escaped \%)
    cleaned = re.sub(r"(?<!\\)%[^\n]*", "", value)
    # Remove environment markers and spacing commands with arguments
    cleaned = re.sub(r"\\(?:begin|end|vspace|hspace)\*?\{[^}]*\}", "\n", cleaned)
    cleaned = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", cleaned)
    cleaned = re.sub(
        r"\\(?:textbf|textit|emph|textsc|large|Large|LARGE|huge|Huge|small|footnotesize|centering)\b\s*",
        "",
        cleaned,
    )
    cleaned = cleaned.replace(r"\&", "&").replace(r"\_", "_").replace(r"\%", "%")
    cleaned = cleaned.replace("$|$", "|").replace("\\\\", "\n")
    cleaned = re.sub(r"[{}]", "", cleaned)
    if preserve_newlines:
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        return cleaned.strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" |-•")
    return cleaned


def extract_contact_from_latex(latex_source: str) -> Dict[str, str]:
    """
    Deterministically extract candidate personal details from a LaTeX CV.
    Prevents fallback to placeholder profiles when `--cv` is provided.
    """
    if not latex_source:
        return {}

    info: Dict[str, str] = {}

    # Extract body before first \section to isolate the header block
    body_match = re.search(r"\\begin\{document\}(.*?)(?:\\section\*?\{|\\end\{document\})", latex_source, re.S)
    header = body_match.group(1) if body_match else latex_source[:1500]

    # Email (prefer mailto:, fallback to plain email pattern)
    mailto_match = re.search(r"mailto:([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})", latex_source)
    email_match = mailto_match or re.search(
        r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b", header
    )
    if email_match:
        info["email"] = email_match.group(1)

    # LinkedIn & GitHub URLs
    linkedin_match = re.search(r"(https?://(?:[\w\-]+\.)?linkedin\.com/[^\s\}\]|]+)", latex_source, re.I)
    if linkedin_match:
        info["linkedin"] = linkedin_match.group(1).rstrip(".,;)")

    github_match = re.search(r"(https?://(?:www\.)?github\.com/[^\s\}\]|]+)", latex_source, re.I)
    if github_match:
        info["github"] = github_match.group(1).rstrip(".,;)")

    # Phone number (international or local digits inside header)
    phone_match = re.search(r"(\+\d{1,3}[\s.\-]?\(?\d{2,4}\)?[\s.\-]?\d{3,4}[\s.\-]?\d{3,5})", header)
    if phone_match:
        info["phone"] = re.sub(r"\s+", " ", phone_match.group(1)).strip()

    # Candidate Name: look for prominent bold/large command in header
    name_patterns = [
        r"\\textbf\{\\(?:huge|Huge|LARGE|Large)\s+([^}]+)\}",
        r"\{\\(?:huge|Huge|LARGE|Large)\s*\\textbf\{([^}]+)\}\}",
        r"\\(?:huge|Huge|LARGE|Large)\s*\\textbf\{([^}]+)\}",
        r"\\textbf\{\\(?:scshape\s+)?\\?(?:Huge|huge|LARGE|Large)?\s*([^}]+)\}",
    ]
    full_name = ""
    for pat in name_patterns:
        m = re.search(pat, header)
        if m:
            candidate = _strip_latex_commands(m.group(1))
            if candidate and "@" not in candidate and len(candidate.split()) >= 2:
                full_name = candidate
                break

    if full_name:
        parts = full_name.split()
        info["first_name"] = parts[0]
        info["last_name"] = " ".join(parts[1:])

    # Location: check pipe- or line-separated segments in header (e.g., "email | Turin, Italy")
    plain_header = _strip_latex_commands(header, preserve_newlines=True)
    for segment in re.split(r"\||•|\n", plain_header):
        seg = segment.strip()
        if (
            "," in seg
            and "@" not in seg
            and "http" not in seg.lower()
            and not any(ch.isdigit() for ch in seg)
            and 4 <= len(seg) <= 45
        ):
            info["location"] = seg
            break

    return info


def resolve_candidate_personal_info(
    user_profile: Optional[Dict[str, Any]],
    cv_latex_source: Optional[str] = None,
    analysis_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build verified personal contact details for form submission.
    Priority:
      1. Explicit non-dummy `user_profile["personal_info"]`
      2. Deterministic extraction from `cv_latex_source`
      3. LLM-extracted `extracted_candidate_info` from `analysis_result`
      4. Fallback to `user_profile` only when no CV source was provided
    """
    dummy = is_dummy_profile(user_profile)
    profile_personal: Dict[str, Any] = {}
    if user_profile and not dummy:
        raw_p = user_profile.get("personal_info", user_profile)
        if isinstance(raw_p, dict):
            profile_personal = {k: v for k, v in raw_p.items() if v}

    latex_personal = extract_contact_from_latex(cv_latex_source) if cv_latex_source else {}

    llm_personal: Dict[str, Any] = {}
    if analysis_result and isinstance(analysis_result.get("extracted_candidate_info"), dict):
        llm_personal = {
            k: v for k, v in analysis_result["extracted_candidate_info"].items() if v
        }

    merged: Dict[str, Any] = {}
    # Lowest to highest priority merge
    for source in (llm_personal, latex_personal, profile_personal):
        for key, value in source.items():
            if value:
                merged[key] = value

    # Only fall back to dummy profile if neither real profile nor LaTeX CV exists (e.g., demo mode)
    if not merged and user_profile:
        raw_p = user_profile.get("personal_info", user_profile)
        if isinstance(raw_p, dict):
            merged = dict(raw_p)

    return merged


def _iter_jsonld_objects(data: Any) -> Iterable[Dict[str, Any]]:
    """Yield all dict nodes inside a parsed JSON-LD payload (including @graph)."""
    if isinstance(data, dict):
        yield data
        graph = data.get("@graph")
        if isinstance(graph, list):
            for item in graph:
                yield from _iter_jsonld_objects(item)
    elif isinstance(data, list):
        for item in data:
            yield from _iter_jsonld_objects(item)


def _extract_jsonld_job_posting(soup: BeautifulSoup) -> Optional[str]:
    """Extract structured schema.org/JobPosting metadata when embedded in HTML."""
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw = script.string or script.get_text()
        if not raw or not raw.strip():
            continue
        try:
            parsed = json.loads(raw)
        except Exception:
            continue

        for obj in _iter_jsonld_objects(parsed):
            obj_type = obj.get("@type")
            types = [obj_type] if isinstance(obj_type, str) else (obj_type if isinstance(obj_type, list) else [])
            if not any("JobPosting" in str(t) for t in types):
                continue

            lines: List[str] = []
            if obj.get("title"):
                lines.append(f"Job Title: {obj['title']}")
            org = obj.get("hiringOrganization")
            if isinstance(org, dict) and org.get("name"):
                lines.append(f"Company: {org['name']}")
            elif isinstance(org, str):
                lines.append(f"Company: {org}")

            loc = obj.get("jobLocation")
            if isinstance(loc, dict):
                addr = loc.get("address")
                if isinstance(addr, dict):
                    loc_parts = [
                        str(addr.get(k))
                        for k in ("addressLocality", "addressRegion", "addressCountry")
                        if addr.get(k)
                    ]
                    if loc_parts:
                        lines.append(f"Location: {', '.join(loc_parts)}")

            for field_key, label in (
                ("employmentType", "Employment Type"),
                ("skills", "Skills"),
                ("qualifications", "Qualifications"),
                ("experienceRequirements", "Experience Requirements"),
                ("responsibilities", "Responsibilities"),
            ):
                val = obj.get(field_key)
                if val:
                    val_str = ", ".join(str(x) for x in val) if isinstance(val, list) else str(val)
                    lines.append(f"{label}: {_html_fragment_to_text(val_str)}")

            desc = obj.get("description")
            if desc:
                lines.append("Description:\n" + _html_fragment_to_text(str(desc)))

            if lines:
                return "\n".join(lines)
    return None


def _html_fragment_to_text(fragment: str) -> str:
    """Convert an HTML fragment (e.g., inside JSON-LD description) into clean Markdown text."""
    if "<" in fragment and ">" in fragment:
        cleaned = md(fragment, heading_style="ATX").strip()
    else:
        cleaned = fragment.strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def extract_job_from_html(html: str, url: str = "", max_chars: int = 25000) -> str:
    """
    Parse raw HTML from a job portal into clean, structured text suitable for LLM analysis.
    Raises JobExtractionError if blocked by an anti-bot gate, login wall, or empty SPA shell.
    """
    if not html or not html.strip():
        raise JobExtractionError("Empty HTML response received from job URL.")

    lower_html = html.lower()
    if "/authwall" in lower_html and "linkedin.com" in lower_html:
        raise JobExtractionError(
            "LinkedIn redirected to a login wall (/authwall). "
            "Save or paste the job description using `--job-file jd.txt` or `--job-text \"...\"`."
        )

    soup = BeautifulSoup(html, "html.parser")

    # 1. Try schema.org/JobPosting JSON-LD first (cleanest structured signal on Greenhouse/Lever/etc.)
    jsonld_text = _extract_jsonld_job_posting(soup)

    # 2. Extract page title and OpenGraph metadata
    meta_lines: List[str] = []
    if url:
        meta_lines.append(f"Source URL: {url}")

    page_title = soup.title.get_text(" ", strip=True) if soup.title else ""
    if page_title:
        meta_lines.append(f"Page Title: {page_title}")

    for prop, label in (
        ("og:site_name", "Site / Company"),
        ("og:title", "OG Title"),
        ("og:description", "Summary"),
    ):
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            content = str(tag["content"]).strip()
            if content and content != page_title:
                meta_lines.append(f"{label}: {content}")

    # Check anti-bot challenge when there is no JSON-LD job data
    if not jsonld_text:
        title_low = page_title.lower()
        if any(pat in lower_html for pat in ANTIBOT_PATTERNS) and (
            "just a moment" in title_low
            or "security check" in title_low
            or "attention required" in title_low
            or len(soup.get_text(strip=True)) < 500
        ):
            raise JobExtractionError(
                "Target job page is protected by an anti-bot / human-verification challenge. "
                "Please copy the job description text and pass it via `--job-file` or `--job-text`."
            )

    # 3. Extract main readable body Markdown
    for noisy in soup.find_all(["script", "style", "noscript", "svg", "iframe"]):
        noisy.decompose()

    main_node = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )
    body_md = md(str(main_node), heading_style="ATX", strip=["img"]).strip()
    body_md = re.sub(r"\n{3,}", "\n\n", body_md)

    sections: List[str] = []
    if meta_lines:
        sections.append("\n".join(meta_lines))
    if jsonld_text:
        sections.append("--- Structured JobPosting Metadata ---\n" + jsonld_text)
    if body_md and (not jsonld_text or len(body_md) > len(jsonld_text) * 0.5):
        sections.append("--- Page Content ---\n" + body_md)

    combined = "\n\n".join(sections).strip()

    # Ensure there is enough real job content (not an empty client-rendered SPA root `<div id="root"></div>`)
    meaningful_text = jsonld_text or body_md
    if len(re.sub(r"\s+", " ", meaningful_text).strip()) < 120:
        raise JobExtractionError(
            "Fetched page contains insufficient readable text (likely a client-rendered SPA or login-gated page). "
            "Pass the job description directly via `--job-file FILE.txt` or `--job-text \"...\"`."
        )

    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n...[truncated]"
    return combined


def fetch_job_description(
    job_url: str,
    *,
    allow_demo_fallback: bool = False,
    timeout: float = 20.0,
) -> str:
    """
    Fetch and extract clean job description text from `job_url`.
    Only returns synthetic demo text when `allow_demo_fallback=True` and URL is a placeholder.
    """
    if is_placeholder_url(job_url):
        if allow_demo_fallback:
            return f"Job Posting URL: {job_url}\n{DEMO_JOB_TEXT}"
        raise JobExtractionError(
            f"Invalid or placeholder job URL: '{job_url}'. "
            "Provide a real job posting URL with `--url`, pass `--job-file FILE.txt`, "
            "or add `--demo` to run with a synthetic sample job posting."
        )

    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers=DEFAULT_HTTP_HEADERS,
        ) as client:
            response = client.get(job_url)
    except httpx.HTTPError as exc:
        raise JobExtractionError(
            f"Network error while fetching '{job_url}': {exc}. "
            "Check the URL/connection or provide the job text offline with `--job-file`."
        ) from exc

    if response.status_code in (401, 403, 429):
        raise JobExtractionError(
            f"Job portal returned HTTP {response.status_code} for '{job_url}' (access restricted or rate-limited). "
            "Copy the job description into a text file and run with `--job-file FILE.txt`."
        )
    if response.status_code >= 400:
        raise JobExtractionError(
            f"Job portal returned HTTP {response.status_code} for '{job_url}'."
        )

    return extract_job_from_html(response.text, url=str(response.url))
