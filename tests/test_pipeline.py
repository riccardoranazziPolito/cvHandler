import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage

import agents
from latex_engine import (
    JAKES_RESUME_PREAMBLE,
    LatexCompilationError,
    compile_latex_to_pdf,
    prepare_latex_document,
    strip_markdown_fences,
    unescape_llm_latex,
)
from main import build_graph, parse_args
from scraper import (
    JobExtractionError,
    extract_contact_from_latex,
    extract_job_from_html,
    fetch_job_description,
    is_dummy_profile,
    resolve_candidate_personal_info,
)
from state import BrowserSubmissionOutput, CandidateContactInfo, JobAnalysisOutput

PROJECT_ROOT = Path(__file__).resolve().parent.parent
USER_CV_PATH = PROJECT_ROOT / "cv" / "cv.tex"


class TestLatexEngine(unittest.TestCase):
    def test_unescape_preserves_newcommand_and_linebreaks(self):
        escaped = (
            r"\\documentclass{article}\n"
            r"\\newcommand{\\myMacro}[1]{\\textbf{#1}}\n"
            r"\\noindent First line \\\\Next line\n"
            r"\\end{document}"
        )
        result = unescape_llm_latex(escaped)
        self.assertIn(r"\documentclass{article}", result)
        self.assertIn(r"\newcommand{\myMacro}[1]{\textbf{#1}}", result)
        self.assertIn(r"\noindent First line \\Next line", result)
        self.assertNotIn("\newc", result)

    def test_strip_markdown_fences_and_chatter(self):
        raw = (
            "Here is your tailored CV:\n"
            "```latex\n"
            "\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}\n"
            "```\n"
            "Good luck!"
        )
        cleaned = prepare_latex_document(strip_markdown_fences(raw))
        self.assertTrue(cleaned.startswith(r"\documentclass{article}"))
        self.assertTrue(cleaned.strip().endswith(r"\end{document}"))
        self.assertNotIn("Good luck", cleaned)

    def test_prepare_latex_prepends_jakes_preamble_when_body_only(self):
        body_only = "\\begin{document}\nHello Resume\n\\end{document}"
        full_doc = prepare_latex_document(body_only, ensure_preamble=True)
        self.assertIn(r"\documentclass[letterpaper,11pt]{article}", full_doc)
        self.assertIn(r"\ifPDFTeX", full_doc)
        self.assertIn("Hello Resume", full_doc)

    @unittest.skipUnless(
        shutil.which("xelatex") or Path("/Library/TeX/texbin/xelatex").exists(),
        "XeLaTeX not installed",
    )
    def test_jakes_resume_compiles_with_both_xelatex_and_pdflatex(self):
        doc = (
            JAKES_RESUME_PREAMBLE
            + "\n\\begin{document}\n"
            + "\\section{Experience}\n"
            + "\\resumeSubHeadingListStart\n"
            + "\\resumeSubheading{AI Engineer}{2026}{TechCorp}{Turin, IT}\n"
            + "\\resumeItemListStart\n"
            + "\\resumeItem{Built LangGraph pipelines improving throughput by 20\\%.}\n"
            + "\\resumeItemListEnd\n"
            + "\\resumeSubHeadingListEnd\n"
            + "\\end{document}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Compile via compile_latex_to_pdf (uses xelatex)
            pdf_out = compile_latex_to_pdf(doc, tmp_path / "jakes_xe.pdf")
            self.assertTrue(pdf_out.exists())
            self.assertGreater(pdf_out.stat().st_size, 1000)

            # 2. Also verify direct pdflatex compatibility
            pdflatex_bin = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
            if Path(pdflatex_bin).exists():
                tex_file = tmp_path / "jakes_pdf.tex"
                tex_file.write_text(doc, encoding="utf-8")
                res = subprocess.run(
                    [pdflatex_bin, "-interaction=nonstopmode", f"-output-directory={tmp_path}", str(tex_file)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, msg=res.stdout[-500:])
                self.assertTrue((tmp_path / "jakes_pdf.pdf").exists())

    @unittest.skipUnless(
        USER_CV_PATH.exists() and (shutil.which("xelatex") or Path("/Library/TeX/texbin/xelatex").exists()),
        "User CV or XeLaTeX not available",
    )
    def test_user_cv_tex_compiles_cleanly_without_clutter(self):
        cv_source = USER_CV_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            pdf_path = compile_latex_to_pdf(
                cv_source,
                out_dir / "cv_optimized.pdf",
                output_tex_path=out_dir / "cv_optimized.tex",
            )
            self.assertTrue(pdf_path.exists())
            # Ensure no .log / .aux / .out build artifacts leaked into out_dir
            files_in_out = {p.name for p in out_dir.iterdir()}
            self.assertEqual(files_in_out, {"cv_optimized.pdf", "cv_optimized.tex"})

    @unittest.skipUnless(
        shutil.which("xelatex") or Path("/Library/TeX/texbin/xelatex").exists(),
        "XeLaTeX not installed",
    )
    def test_failed_recompilation_does_not_mask_error_with_stale_pdf(self):
        valid_tex = "\\documentclass{article}\n\\begin{document}\nOriginal Valid CV\n\\end{document}\n"
        broken_tex = "\\documentclass{article}\n\\begin{document}\n\\totallyUndefinedMacroXYZ\n\\end{document}\n"

        with tempfile.TemporaryDirectory() as tmp:
            pdf_target = Path(tmp) / "cv_optimized.pdf"
            compile_latex_to_pdf(valid_tex, pdf_target)
            original_bytes = pdf_target.read_bytes()

            with self.assertRaises(LatexCompilationError):
                compile_latex_to_pdf(broken_tex, pdf_target)

            # Stale PDF must remain untouched and NOT falsely reported as freshly compiled
            self.assertEqual(pdf_target.read_bytes(), original_bytes)


class TestScraperAndIdentity(unittest.TestCase):
    def test_extract_contact_from_cv_tex(self):
        if not USER_CV_PATH.exists():
            self.skipTest("cv/cv.tex not present")
        latex = USER_CV_PATH.read_text(encoding="utf-8")
        info = extract_contact_from_latex(latex)
        self.assertEqual(info.get("first_name"), "Riccardo")
        self.assertEqual(info.get("last_name"), "Ranazzi")
        self.assertEqual(info.get("email"), "riccardo.ranazzi@studenti.polito.it")
        self.assertEqual(info.get("location"), "Turin, Italy")

    def test_resolve_candidate_personal_info_ignores_dummy_mario_rossi(self):
        dummy_profile = {
            "personal_info": {
                "first_name": "Mario",
                "last_name": "Rossi",
                "email": "mario.rossi@example.com",
                "phone": "+39 333 1234567",
            }
        }
        self.assertTrue(is_dummy_profile(dummy_profile))
        latex = (
            "\\begin{document}\n"
            "\\begin{center}\\textbf{\\huge Riccardo Ranazzi} \\\\ "
            "\\href{mailto:riccardo.ranazzi@studenti.polito.it}{riccardo.ranazzi@studenti.polito.it} $|$ Turin, Italy"
            "\\end{center}\n\\section*{Education}\n\\end{document}"
        )
        resolved = resolve_candidate_personal_info(dummy_profile, latex, None)
        self.assertEqual(resolved["first_name"], "Riccardo")
        self.assertEqual(resolved["last_name"], "Ranazzi")
        self.assertEqual(resolved["email"], "riccardo.ranazzi@studenti.polito.it")
        self.assertNotIn("phone", resolved)  # Dummy Mario Rossi phone must NOT leak!

    def test_extract_job_from_jsonld_and_html(self):
        sample_html = """
        <html>
          <head>
            <title>Machine Learning Engineer - Acme Robotics</title>
            <script type="application/ld+json">
            {
              "@context": "https://schema.org",
              "@type": "JobPosting",
              "title": "Machine Learning Engineer",
              "hiringOrganization": {"@type": "Organization", "name": "Acme Robotics"},
              "skills": ["Python", "PyTorch", "ROS2"],
              "description": "<p>Build perception and LLM planning models in Python and PyTorch for autonomous robots.</p>"
            }
            </script>
          </head>
          <body>
            <main><h1>Machine Learning Engineer</h1><p>Full job details inside main content area with sufficient text to pass validation checks easily.</p></main>
          </body>
        </html>
        """
        extracted = extract_job_from_html(sample_html, url="https://careers.acme.io/ml-eng")
        self.assertIn("Acme Robotics", extracted)
        self.assertIn("Machine Learning Engineer", extracted)
        self.assertIn("PyTorch", extracted)

    def test_antibot_and_authwall_raise_clear_error(self):
        turnstile_html = "<html><head><title>Just a moment...</title></head><body><div class='cf-turnstile'>Verify you are human</div></body></html>"
        with self.assertRaises(JobExtractionError):
            extract_job_from_html(turnstile_html)

        linkedin_wall = "<html><body>Redirecting to https://www.linkedin.com/authwall?trk=bf</body></html>"
        with self.assertRaises(JobExtractionError):
            extract_job_from_html(linkedin_wall)

    def test_placeholder_url_rejected_unless_demo(self):
        with self.assertRaises(JobExtractionError):
            fetch_job_description("https://example.com/jobs/123", allow_demo_fallback=False)
        demo_text = fetch_job_description("https://example.com/jobs/123", allow_demo_fallback=True)
        self.assertIn("DEMO MODE", demo_text)


class TestAgentsAndGraph(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._env_patch = patch.dict(os.environ, {"GEMINI_API_KEY": "test-valid-api-key-123"}, clear=False)
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()

    def test_cli_requires_job_source_and_supports_new_flags(self):
        with self.assertRaises(SystemExit):
            parse_args(["--cv", "cv/cv.tex"])
        args = parse_args(["--cv", "cv/cv.tex", "--demo", "--no-submit", "--yes"])
        self.assertTrue(args.demo)
        self.assertTrue(args.no_submit)
        self.assertTrue(args.yes)

    def test_job_analyzer_excludes_dummy_profile_in_cv_mode(self):
        captured_prompts = []

        def fake_invoke(messages, **kwargs):
            captured_prompts.append(messages[1].content)
            return JobAnalysisOutput(
                job_title="AI Engineer",
                company="RealCorp",
                required_hard_skills=["Python", "PyTorch"],
                required_soft_skills=["Teamwork"],
                match_points=["Strong PyTorch background"],
                skill_gaps=["Kubernetes"],
                extracted_candidate_info=CandidateContactInfo(
                    first_name="Riccardo",
                    last_name="Ranazzi",
                    email="riccardo.ranazzi@studenti.polito.it",
                ),
            )

        dummy_profile = {
            "personal_info": {"first_name": "Mario", "last_name": "Rossi", "email": "mario.rossi@example.com"},
            "skills": ["FakeMarioSkill"],
        }
        state = {
            "job_url": "https://jobs.realcorp.io/1",
            "job_text": "Hiring AI Engineer skilled in Python, PyTorch, and Kubernetes.",
            "user_profile": dummy_profile,
            "cv_latex_source": "\\begin{document}Riccardo Ranazzi riccardo.ranazzi@studenti.polito.it\\end{document}",
        }

        with patch.object(agents, "_invoke_with_fallbacks", side_effect=fake_invoke):
            out = agents.job_analyzer_node(state)

        self.assertEqual(len(captured_prompts), 1)
        self.assertNotIn("Mario", captured_prompts[0])
        self.assertNotIn("FakeMarioSkill", captured_prompts[0])
        self.assertEqual(out["candidate_personal_info"]["first_name"], "Riccardo")
        self.assertEqual(out["analysis_result"]["skill_gaps"], ["Kubernetes"])

    def test_model_fallback_switches_on_503_but_fails_fast_on_401(self):
        called_models = []

        def fake_make_llm(model, temperature=0):
            called_models.append(model)
            mock_llm = MagicMock()
            if model == "primary-busy":
                mock_llm.with_retry.return_value.invoke.side_effect = RuntimeError("503 UNAVAILABLE: Model overloaded")
            else:
                mock_llm.with_retry.return_value.invoke.return_value = "fallback-ok"
            return mock_llm

        with patch.dict(os.environ, {"GEMINI_FALLBACK_MODELS": "fallback-good"}, clear=False):
            with patch.object(agents, "_make_llm", side_effect=fake_make_llm):
                res = agents._invoke_with_fallbacks(
                    ["msg"],
                    builder=lambda llm: llm,
                    override_model="primary-busy",
                )
        self.assertEqual(res, "fallback-ok")
        self.assertEqual(called_models, ["primary-busy", "fallback-good"])

        # Verify 401 API_KEY_INVALID fails immediately without calling fallback
        called_models.clear()

        def fake_auth_fail(model, temperature=0):
            called_models.append(model)
            mock_llm = MagicMock()
            mock_llm.with_retry.return_value.invoke.side_effect = RuntimeError("401 API_KEY_INVALID")
            return mock_llm

        with patch.dict(os.environ, {"GEMINI_FALLBACK_MODELS": "fallback-good"}, clear=False):
            with patch.object(agents, "_make_llm", side_effect=fake_auth_fail):
                with self.assertRaises(RuntimeError):
                    agents._invoke_with_fallbacks(
                        ["msg"],
                        builder=lambda llm: llm,
                        override_model="primary-bad-key",
                    )
        self.assertEqual(called_models, ["primary-bad-key"])

    @unittest.skipUnless(
        shutil.which("xelatex") or Path("/Library/TeX/texbin/xelatex").exists(),
        "XeLaTeX not installed",
    )
    def test_cv_optimizer_self_heals_broken_latex(self):
        responses = [
            AIMessage(content="\\documentclass{article}\n\\begin{document}\n\\brokenMacroXYZ\n\\end{document}"),
            AIMessage(content="\\documentclass{article}\n\\begin{document}\nRepaired Valid Resume\n\\end{document}"),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            state = {
                "user_profile": {"skills": ["Python"]},
                "analysis_result": {"job_title": "AI Eng", "company": "Co", "match_points": []},
                "cv_latex_source": "\\documentclass{article}\n\\begin{document}\nBase\n\\end{document}",
                "output_dir": tmp,
            }
            with patch.object(agents, "_invoke_with_fallbacks", side_effect=responses) as mocked_llm:
                out = agents.cv_optimizer_node(state)

            self.assertEqual(mocked_llm.call_count, 2)
            self.assertTrue(Path(out["cv_pdf_path"]).exists())

    async def test_submitter_passes_available_file_paths_and_prevents_false_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_file = Path(tmp) / "cv_optimized.pdf"
            pdf_file.write_bytes(b"%PDF-1.4 dummy non-empty pdf bytes")

            # 1. Block dummy Mario Rossi submission when demo_mode=False
            blocked = await agents.submitter_node(
                {
                    "job_url": "https://jobs.realcorp.io/apply",
                    "cv_pdf_path": str(pdf_file),
                    "candidate_personal_info": {
                        "first_name": "Mario",
                        "last_name": "Rossi",
                        "email": "mario.rossi@example.com",
                    },
                    "demo_mode": False,
                }
            )
            self.assertTrue(blocked["submission_status"].startswith("REQUIRES_MANUAL_INTERVENTION"))

            # 2. Verify available_file_paths is passed AND empty/unsuccessful run is marked FAILED (not SUCCESS!)
            fake_history = MagicMock()
            fake_history.structured_output = None
            fake_history.final_result.return_value = None
            fake_history.is_done.return_value = False
            fake_history.is_successful.return_value = None
            fake_history.errors.return_value = ["Upload element not found"]

            captured_kwargs = {}

            def fake_agent_cls(**kwargs):
                captured_kwargs.update(kwargs)
                inst = MagicMock()
                inst.run = AsyncMock(return_value=fake_history)
                return inst

            with patch.object(
                agents, "_get_browser_use_classes", return_value=(fake_agent_cls, MagicMock())
            ):
                res = await agents.submitter_node(
                    {
                        "job_url": "https://jobs.realcorp.io/apply",
                        "cv_pdf_path": str(pdf_file),
                        "candidate_personal_info": {
                            "first_name": "Riccardo",
                            "last_name": "Ranazzi",
                            "email": "riccardo.ranazzi@studenti.polito.it",
                        },
                    }
                )

            self.assertEqual(captured_kwargs["available_file_paths"], [str(pdf_file.resolve())])
            self.assertIs(captured_kwargs["output_model_schema"], BrowserSubmissionOutput)
            self.assertTrue(res["submission_status"].startswith("FAILED:"))

    @unittest.skipUnless(
        shutil.which("xelatex") or Path("/Library/TeX/texbin/xelatex").exists(),
        "XeLaTeX not installed",
    )
    async def test_full_graph_end_to_end_no_submit_skips_submitter(self):
        fake_analysis = JobAnalysisOutput(
            job_title="ML Engineer",
            company="Polito AI Lab",
            required_hard_skills=["Python", "PyTorch"],
            required_soft_skills=["Research"],
            match_points=["M.Sc. AI & Data Analytics"],
            skill_gaps=[],
        )
        valid_generated_tex = (
            JAKES_RESUME_PREAMBLE
            + "\n\\begin{document}\n\\section{Summary}\nTailored Resume\n\\end{document}\n"
        )

        def fake_invoke(messages, **kwargs):
            sys_content = messages[0].content
            if "Job Analyzer Agent" in sys_content:
                return fake_analysis
            return AIMessage(content=valid_generated_tex)

        with tempfile.TemporaryDirectory() as tmp:
            app = build_graph()
            initial_state = {
                "job_url": "https://example.com/jobs/demo",
                "demo_mode": True,
                "user_profile": {"personal_info": {"first_name": "Riccardo", "email": "r@polito.it"}},
                "output_dir": tmp,
                "skip_submit": True,
                "non_interactive": True,
                "submission_status": "PENDING",
            }
            with patch.object(agents, "_invoke_with_fallbacks", side_effect=fake_invoke), patch.object(
                agents, "_get_browser_use_classes"
            ) as mock_browser_loader:
                final_state = await app.ainvoke(initial_state)

            mock_browser_loader.assert_not_called()
            self.assertTrue(final_state["submission_status"].startswith("SKIPPED"))
            self.assertTrue(Path(final_state["cv_pdf_path"]).exists())


if __name__ == "__main__":
    unittest.main()
