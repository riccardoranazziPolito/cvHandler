from typing import Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field


class CandidateContactInfo(BaseModel):
    """Structured candidate contact details extracted from the profile or LaTeX CV."""

    first_name: Optional[str] = Field(default=None, description="Candidate's first name")
    last_name: Optional[str] = Field(default=None, description="Candidate's last name")
    email: Optional[str] = Field(default=None, description="Candidate's email address")
    phone: Optional[str] = Field(default=None, description="Candidate's phone number")
    linkedin: Optional[str] = Field(default=None, description="LinkedIn profile URL")
    github: Optional[str] = Field(default=None, description="GitHub profile URL")
    location: Optional[str] = Field(default=None, description="City / Country location")


class JobAnalysisOutput(BaseModel):
    """
    Structured output produced by the Job Analyzer Agent.
    Maps target job requirements strictly against the candidate's verified background.
    """

    job_title: str = Field(..., description="Position sought")
    company: str = Field(..., description="Company name")
    required_hard_skills: List[str] = Field(
        default_factory=list,
        description="Essential technical skills, tools, frameworks, and languages required by the job",
    )
    required_soft_skills: List[str] = Field(
        default_factory=list,
        description="Interpersonal, leadership, or organizational soft skills mentioned in the posting",
    )
    match_points: List[str] = Field(
        default_factory=list,
        description=(
            "Concrete mappings between company requirements and REAL experiences/projects "
            "verified in the candidate's CV or profile, specifying what to emphasize."
        ),
    )
    skill_gaps: List[str] = Field(
        default_factory=list,
        description=(
            "Required job skills NOT present in the candidate's background. "
            "Must NOT be fabricated or added to the CV."
        ),
    )
    extracted_candidate_info: Optional[CandidateContactInfo] = Field(
        default=None,
        description="Candidate personal contact details extracted from the provided CV or profile",
    )


class BrowserSubmissionOutput(BaseModel):
    """Structured outcome returned by the browser-use Submitter Agent."""

    status: Literal["SUCCESS", "FAILED", "REQUIRES_MANUAL_INTERVENTION"] = Field(
        ...,
        description=(
            "SUCCESS only if the application form was actually submitted and confirmed; "
            "REQUIRES_MANUAL_INTERVENTION if blocked by CAPTCHA, 2FA, login wall, or complex verification; "
            "FAILED if navigation, upload, or submission failed."
        ),
    )
    message: str = Field(..., description="Detailed summary of actions performed or blocker encountered")
    blocker_type: Optional[str] = Field(
        default=None,
        description="Optional blocker category (e.g., CAPTCHA, 2FA, LOGIN_REQUIRED, UPLOAD_ERROR)",
    )


class SubmissionResult(BaseModel):
    """Canonical submission record stored in AgentState."""

    status: Literal[
        "SUCCESS",
        "FAILED",
        "REQUIRES_MANUAL_INTERVENTION",
        "CANCELLED_BY_USER",
        "SKIPPED",
    ]
    message: str
    timestamp: str
    blocker_type: Optional[str] = None


class AgentState(TypedDict, total=False):
    """
    Shared LangGraph state passed across nodes:
    analyzer -> optimizer -> human_review -> submitter.
    """

    job_url: str
    job_text: Optional[str]
    demo_mode: bool
    user_profile: Dict[str, Any]
    is_dummy_profile: bool
    cv_latex_source: Optional[str]
    analysis_result: Dict[str, Any]
    candidate_personal_info: Dict[str, Any]
    cv_pdf_path: str
    cv_tex_path: Optional[str]
    output_dir: Optional[str]
    skip_submit: bool
    non_interactive: bool
    model_name: Optional[str]
    submission_status: str
    submission_result: Optional[Dict[str, Any]]
