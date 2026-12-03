from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    text: str = Field(description="Short, faithful evidence from the resume")
    source: str = Field(description="Resume section or source reference")


class SkillEvidence(BaseModel):
    skill: str = Field(description="A skill explicitly present in the resume")
    evidence: list[EvidenceItem] = Field(default_factory=list)


class Experience(BaseModel):
    organization: str | None = None
    title: str | None = None
    period: str | None = None
    summary: str
    evidence: list[EvidenceItem] = Field(default_factory=list)


class Project(BaseModel):
    name: str | None = None
    summary: str
    skills: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    education: list[str] = Field(default_factory=list)
    work_experience: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    skill_evidence: list[SkillEvidence] = Field(default_factory=list)
    industries: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    other_facts: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)


class RoleSearchExpansion(BaseModel):
    primary_role: str = Field(description="The exact target role entered by the user")
    equivalent_titles: list[str] = Field(default_factory=list, description="Up to eight dynamic related job titles for broader search; may include adjacent AI-related roles when the target is in AI")
    search_keywords: list[str] = Field(default_factory=list, description="Role-related search terms grounded in the role and confirmed profile")


class SearchPlan(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=5)
    role_aliases: list[str] = Field(default_factory=list)
    skill_terms: list[str] = Field(default_factory=list)
    industry_terms: list[str] = Field(default_factory=list)
    rationale: str = ""
    retry_search: bool = True


class JobRequirements(BaseModel):
    company_name: str | None = Field(default=None, description="Company name only when explicitly stated in the provided job page text")
    company_evidence: str | None = Field(default=None, description="Exact quote from the provided job page text supporting company_name")
    responsibilities: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    education: str | None = None
    experience: str | None = None
    industry: str | None = None
    growth_direction: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)


class DimensionMatch(BaseModel):
    score: int = Field(ge=0, le=100)
    rationale: str
    resume_evidence: list[str] = Field(default_factory=list)
    job_requirements: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class JobMatch(BaseModel):
    capability: DimensionMatch
    responsibilities: DimensionMatch
    background: DimensionMatch
    growth_direction: DimensionMatch
    transferable_experience: DimensionMatch


class PendingJobAssessment(BaseModel):
    summary: str = Field(description="Qualitative profile-to-job fit summary based only on supplied evidence")
    resume_evidence: list[str] = Field(default_factory=list, description="Evidence explicitly present in the candidate profile")
    job_evidence: list[str] = Field(default_factory=list, description="Requirements explicitly stated in the job text")
    gaps: list[str] = Field(default_factory=list, description="Evidence-based capability gaps or items that need verification")


class ExtractedJobField(BaseModel):
    job_index: int = Field(description="Zero-based index of the job in the submitted batch")
    field: Literal["city", "salary", "work_type", "education", "experience"]
    value: str = Field(description="Value explicitly stated in the supplied job title or page text")
    evidence: str = Field(description="Verbatim quote from the supplied job title or page text that supports value")


class JobFieldExtractionBatch(BaseModel):
    facts: list[ExtractedJobField] = Field(default_factory=list)


class CareerPlan(BaseModel):
    directions: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    skills_to_build: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    basis: list[str] = Field(default_factory=list)
    disclaimer: str = "建议仅供参考，不构成录用或就业承诺。"


class JobRecord(TypedDict, total=False):
    title: str
    company: str
    city: str
    salary_text: str
    salary_min_monthly: float | None
    salary_max_monthly: float | None
    description: str
    work_type: str | None
    education_requirement: str
    experience_requirement: str
    field_evidence: dict[str, str]
    posted_at: str | None
    source_name: str
    source_url: str
    collected_at: str
    unknown_fields: list[str]
    missing_hard_conditions: list[str]
    excluded_reasons: list[str]
    requirements: dict
    match: dict
    pending_analysis: dict
    total_score: float | None
    incomplete: bool


class WorkflowState(TypedDict, total=False):
    # Input-only fields accepted by LangGraph Studio; build_profile clears resume_text after extraction.
    resume_text: str
    answers: dict
    profile: dict
    constraints: dict
    preferences: dict
    profile_confirmed: bool
    search_plan: dict
    role_search_plan: dict
    search_round: int
    raw_jobs: list[dict]
    jobs: list[dict]
    job_field_extraction_warnings: list[str]
    non_job_results: list[dict]
    passing_jobs: list[dict]
    pending_jobs: list[dict]
    incomplete_jobs: list[dict]
    user_confirmed_jobs: list[dict]
    excluded_jobs: list[dict]
    analyzed_jobs: list[dict]
    ranked_jobs: list[dict]
    stats: dict
    career_plan: dict
    career_plan_source: str
    career_plan_reference_jobs: list[dict]
    errors: list[str]
    stage: Literal["ready", "waiting_confirmation", "searching", "complete", "error"]
    model_config: NotRequired[dict]
    search_config: NotRequired[dict]
