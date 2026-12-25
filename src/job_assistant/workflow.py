from __future__ import annotations

import json
import re
import time
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .processing import aggregate_results, filter_hard_constraints, normalize_and_dedupe, rank_jobs, split_job_pages
from .schemas import CandidateProfile, CareerPlan, JobFieldExtractionBatch, JobMatch, JobRequirements, PendingJobAssessment, RoleSearchExpansion, SearchPlan, WorkflowState
from .services import ServiceError, extract_salary_text_from_description, fetch_job_detail, fetch_tavily_job_pages, log_call, parse_salary_monthly, safe_error_text, search_jobs as call_search_api


def _invoke_structured(model: Any, schema: type, system: str, user: str, node: str) -> Any:
    started = time.perf_counter()
    try:
        result = model.with_structured_output(schema).invoke([SystemMessage(content=system), HumanMessage(content=user)])
        log_call(node, getattr(model, "model_name", "configured model"), started)
        return result
    except Exception as exc:
        reason = safe_error_text(exc)
        log_call(node, getattr(model, "model_name", "configured model"), started, error=reason)
        raise ServiceError(f"{node} 调用或结构化输出校验失败：{reason}") from exc
#统一的大模型调用（调用ai，实际向大模型发送请求的核心代码，后续也会调用大模型，但都是在调用函数的时候会返回该部分执行上述调用大模型的指令）

def _clean_role_terms(values: Any, limit: int) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    cleaned = []
    seen = set()
    for value in values:
        term = str(value or "").strip()
        key = term.casefold()
        if term and key not in seen:
            seen.add(key)
            cleaned.append(term)
        if len(cleaned) >= limit:
            break
    return cleaned


def _compact_evidence(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold()


def _apply_verified_job_facts(job: dict, facts: list[dict]) -> dict:
    """Apply extracted fields only when their exact source quote is present."""
    updated = dict(job)
    source = "\n".join((str(updated.get("title") or ""), str(updated.get("description") or "")))
    source_compact = _compact_evidence(source)
    evidence_by_field = dict(updated.get("field_evidence") or {})
    unknown_fields = list(updated.get("unknown_fields") or [])
    target_fields = {
        "city": "city", "work_type": "work_type",
        "education": "education_requirement", "experience": "experience_requirement",
    }
    for fact in facts:
        field = str(fact.get("field") or "")
        value = str(fact.get("value") or "").strip()
        quote = str(fact.get("evidence") or "").strip()
        quote_compact = _compact_evidence(quote)
        value_compact = _compact_evidence(value)
        if not value or not quote or not quote_compact or quote_compact not in source_compact:
            continue

        if field == "salary":
            low, high = parse_salary_monthly(value)
            if low is None:
                quote_salary = extract_salary_text_from_description(quote) or quote
                quote_low, quote_high = parse_salary_monthly(quote_salary)
                if quote_low is None:
                    continue
                low, high = quote_low, quote_high
                value = quote_salary
            elif value_compact not in quote_compact:
                quote_salary = extract_salary_text_from_description(quote) or quote
                quote_low, quote_high = parse_salary_monthly(quote_salary)
                if quote_low != low or quote_high != high:
                    continue
            if updated.get("salary_min_monthly") is not None:
                continue
            updated["salary_text"] = value
            updated["salary_min_monthly"], updated["salary_max_monthly"] = low, high
            unknown_fields = [item for item in unknown_fields if item not in {"salary", "salary_text"}]
            evidence_by_field["salary"] = quote
            continue

        target = target_fields.get(field)
        if not target or value_compact not in quote_compact:
            continue
        current = updated.get(target)
        if str(current or "").strip() and str(current).strip().casefold() not in {"unknown", "未知", "不详"}:
            continue
        updated[target] = value
        evidence_by_field[field] = quote
        if field in {"city", "work_type"}:
            unknown_fields = [item for item in unknown_fields if item != field]

    updated["unknown_fields"] = unknown_fields
    updated["field_evidence"] = evidence_by_field
    return updated


def _job_identity(job: dict) -> str:
    source_url = str(job.get("source_url") or "").strip().rstrip("/").casefold()
    if source_url:
        return source_url
    return "|".join(re.sub(r"\s+", "", str(job.get(key) or "")).casefold()
                    for key in ("title", "company", "city"))


def confirm_uncertain_job_for_matching(model: Any, result: dict, target_job: dict) -> dict:
    """Promote one user-verified uncertain job into matching and career advice."""
    updated = deepcopy(result)
    pending = list(updated.get("pending_jobs", []))
    incomplete = list(updated.get("incomplete_jobs", []))
    job_identity = _job_identity(target_job)
    target = next((job for job in [*pending, *incomplete] if _job_identity(job) == job_identity), None)
    if target is None:
        raise ServiceError("这个待核实岗位已不在当前候选列表中，请刷新页面后重试。")
    if target.get("excluded_reasons"):
        raise ServiceError("岗位存在已确认不符合的硬性条件，不能通过用户核实操作加入匹配。")

    requirements = target.get("requirements") or {}
    if not requirements:
        requirements_result = _invoke_structured(model, JobRequirements,
            "只从岗位原文提取明确要求；未写明的内容保持未知，不得补造。",
            json.dumps({"title": target.get("title"), "description": str(target.get("description") or "")[:9000]}, ensure_ascii=False),
            "confirm_job_requirements")
        requirements = requirements_result.model_dump()

    match_result = _invoke_structured(model, JobMatch,
        "按能力、职责、背景、发展方向、可迁移经验五维对照画像与岗位。每维给0-100分、依据、简历证据、岗位要求和差距。"
        "没有证据则写信息不足，不评价性格或潜力，不计算加权总分。用户已人工核实该岗位满足自己的硬性条件；"
        "请仍按岗位实际职责和简历证据评估，不要把用户确认解释成高匹配。",
        json.dumps({
            "target_role": updated.get("constraints", {}).get("role", ""),
            "related_role_titles": updated.get("role_search_plan", {}).get("equivalent_titles", []),
            "job_title": target.get("title", ""),
            "profile": updated.get("profile", {}),
            "preferences": updated.get("preferences", {}),
            "requirements": requirements,
        }, ensure_ascii=False), "match_user_confirmed_job")

    confirmed = {
        **target,
        "requirements": requirements,
        "match": match_result.model_dump(),
        "user_confirmed": True,
        "user_confirmed_at": datetime.now(timezone.utc).isoformat(),
        "filter_status": "用户核实通过",
    }
    remaining_pending = [job for job in pending if _job_identity(job) != job_identity]
    remaining_incomplete = [job for job in incomplete if _job_identity(job) != job_identity]
    user_confirmed_jobs = [*updated.get("user_confirmed_jobs", []), confirmed]
    ranked = rank_jobs([*updated.get("ranked_jobs", []), confirmed])

    stats = aggregate_results(
        ranked, updated.get("passing_jobs", []), remaining_incomplete,
        pending=remaining_pending,
    )
    stats["searched_count"] = len(updated.get("jobs", []))
    stats["excluded_non_job_count"] = len(updated.get("non_job_results", []))
    stats["user_confirmed_count"] = len(user_confirmed_jobs)
    stats["verified_pass_count"] = stats["hard_filter_pass_count"] + stats["user_confirmed_count"]

    if remaining_pending and remaining_incomplete:
        uncertain = (
            [{**job, "filter_status": "待核实"} for job in remaining_pending[:3]]
            + [{**job, "filter_status": "信息不全"} for job in remaining_incomplete[:2]]
        )
    else:
        uncertain = (
            [{**job, "filter_status": "待核实"} for job in remaining_pending]
            + [{**job, "filter_status": "信息不全"} for job in remaining_incomplete]
        )[:5]
    matched_limit = 5 if uncertain else 10
    matched_evidence = [{
        **job,
        "filter_status": "用户核实通过" if job.get("user_confirmed") else "符合硬性条件",
    } for job in ranked[:matched_limit]]
    references = [*matched_evidence, *uncertain]
    categories = int(bool(matched_evidence)) + int(bool(remaining_pending)) + int(bool(remaining_incomplete))
    source = "mixed_jobs" if categories > 1 else ("matched_jobs" if matched_evidence else ("pending_jobs" if remaining_pending else ("incomplete_jobs" if remaining_incomplete else "none")))
    evidence = [{
        "title": job.get("title"), "company": job.get("company"),
        "city": job.get("city"), "salary_text": job.get("salary_text"),
        "source_name": job.get("source_name"), "source_url": job.get("source_url"),
        "requirements": job.get("requirements", {}),
        "match": job.get("match"), "pending_analysis": job.get("pending_analysis"),
        "filter_status": job.get("filter_status"),
        "unknown_fields": job.get("unknown_fields", []),
        "missing_hard_conditions": job.get("missing_hard_conditions", []),
    } for job in references]
    plan = _invoke_structured(model, CareerPlan,
        "根据用户简历和提供的真实岗位生成职业建议。明确区分系统硬筛通过、用户核实通过和仍待核实岗位。"
        "用户核实通过只代表用户确认其符合所选硬性条件，不代表岗位匹配度高；仍依据岗位要求、匹配分析和简历证据提出建议。"
        "说明优势、需要补强之处、可执行下一步和未知信息，不承诺录用或就业结果。",
        json.dumps({"profile": updated.get("profile", {}), "job_evidence": evidence}, ensure_ascii=False),
        "career_plan_after_user_confirmation")

    updated["pending_jobs"] = remaining_pending
    updated["incomplete_jobs"] = remaining_incomplete
    updated["user_confirmed_jobs"] = user_confirmed_jobs
    updated["ranked_jobs"] = ranked
    updated["stats"] = stats
    updated["career_plan"] = plan.model_dump()
    updated["career_plan_source"] = source
    updated["career_plan_reference_jobs"] = evidence
    updated["stage"] = "complete"
    return updated
#清洗职位名和关键词

def build_workflow(
    model: Any,
    search_config: dict[str, Any],
    *,
    resume_text: str = "",
    answers: dict | None = None,
    use_in_memory_checkpointer: bool = True,
    runtime_config_resolver: Callable[[str], dict[str, Any]] | None = None,
):
    def current_search_config() -> dict[str, Any]:
        return runtime_config_resolver("search") if runtime_config_resolver else search_config

    def build_profile(state: WorkflowState) -> dict:
        # Streamlit supplies these through the builder for its session; Studio supplies them
        # as graph input so its run inspector can show the node boundary.
        input_resume = str(state.get("resume_text") or resume_text or "")
        input_answers = state.get("answers", answers or {})
        profile = _invoke_structured(model, CandidateProfile,
            "你是简历信息提取助手。只提取输入中明确存在的信息，不要推断或补造。技能与经历尽量保留简历证据，缺失信息放入 unknowns。",
            json.dumps({"resume": input_resume, "answers": input_answers}, ensure_ascii=False), "build_profile")
        role = str(state.get("constraints", {}).get("role", "")).strip()
        role_context = {
            "target_role": role,
            "profile_skills": profile.skills,
            "experience_titles": [item.title for item in profile.work_experience if item.title],
            "industries": profile.industries,
            "preferences": state.get("preferences", {}),
        }
        role_search_plan = _invoke_structured(model, RoleSearchExpansion,
            "你需根据用户本次输入的意向岗位和画像动态生成 5 到 8 个相关职位名称，用于扩大真实岗位搜索。不得使用或假设存在预设职位对照表。若目标属于 AI 领域，允许纳入职位名称包含 AI、AIGC、人工智能，或职责明确涉及 AI 的相关职位；例如 AI 运营可扩展到 AI 产品运营、AI 应用运营、AIGC 运营、AI 内容运营等，也可包含有实际关联的相邻岗位。不要把这些名称说成完全等价职位，也不要改变职级。primary_role 保留用户原始输入，equivalent_titles 最多八个，search_keywords 最多八个。搜索扩展只扩大候选来源，后续模型需根据岗位职责和简历评估相关度，不得仅因名称不同而排除。",
            json.dumps(role_context, ensure_ascii=False), "build_profile")
        role_plan_data = role_search_plan.model_dump()
        role_plan_data["primary_role"] = role
        role_plan_data["equivalent_titles"] = _clean_role_terms(role_plan_data.get("equivalent_titles"), 8)
        role_plan_data["search_keywords"] = _clean_role_terms(role_plan_data.get("search_keywords"), 8)
        return {"profile": profile.model_dump(), "role_search_plan": role_plan_data,
                "resume_text": "", "stage": "waiting_confirmation"}
#把简历转换成人物画像（在110执行invoke调用ai模型，121再次执行调用ai）
    def confirm_profile(state: WorkflowState) -> dict:
        response = interrupt({"type": "profile_confirmation", "profile": state.get("profile", {}),
                              "constraints": state.get("constraints", {}), "preferences": state.get("preferences", {}),
                              "role_search_plan": state.get("role_search_plan", {})})
        constraints = response.get("constraints", state.get("constraints", {}))
        role_plan_data = dict(response.get("role_search_plan", state.get("role_search_plan", {})) or {})
        role_plan_data["primary_role"] = str(constraints.get("role", "")).strip()
        role_plan_data["equivalent_titles"] = _clean_role_terms(role_plan_data.get("equivalent_titles"), 8)
        role_plan_data["search_keywords"] = _clean_role_terms(role_plan_data.get("search_keywords"), 8)
        try:
            role_plan = RoleSearchExpansion.model_validate(role_plan_data)
        except Exception as exc:
            raise ServiceError(f"意向岗位名称建议格式无效：{exc}") from exc
        return {"profile": response.get("profile", state.get("profile", {})),
                "constraints": constraints,
                "preferences": response.get("preferences", state.get("preferences", {})),
                "role_search_plan": role_plan.model_dump(),
                "profile_confirmed": True, "stage": "searching"}
#暂停交给用户确认
    def job_search_agent(state: WorkflowState) -> dict:
        round_number = int(state.get("search_round", 0))
        summaries = [{"title": j.get("title"), "company": j.get("company"), "city": j.get("city"), "description_excerpt": str(j.get("description", ""))[:280]} for j in state.get("raw_jobs", [])[:35]]
        role_search_plan = state.get("role_search_plan", {})
        prompt = {"profile": state.get("profile", {}), "constraints": state.get("constraints", {}),
                  "preferences": state.get("preferences", {}), "confirmed_role_search_plan": role_search_plan,
                  "search_round": round_number, "previous_results": summaries}
        plan = _invoke_structured(model, SearchPlan,
            "你是岗位搜索规划代理。搜索目标是具体招聘职位页面，不是岗位职责介绍、求职文章或招聘聚合页。若 previous_results 主要是文章或聚合页，应调整关键词并重试。必须优先覆盖用户确认的原始岗位和相关职位名称；目标属于 AI 领域时，可搜索职位名称含 AI/AIGC/人工智能或职责涉及 AI 的相关岗位，不要只搜完全相同的职位名。每轮按 search_round 轮换尚未使用的职位名称，避免只反复搜前几个。搜索词可结合城市和用户偏好，但不要把搜索摘要当成真实岗位事实。不得编造岗位。首次搜索设 retry_search=true；若仍有已确认职位名称未覆盖，且搜索结果未达到候选上限或质量较差，应继续搜索，最多三轮。",
            json.dumps(prompt, ensure_ascii=False), "job_search_agent")
        result = plan.model_dump()
        confirmed_aliases = role_search_plan.get("equivalent_titles", [])
        result["role_aliases"] = list(dict.fromkeys(
            [str(term).strip() for term in [*confirmed_aliases, *result.get("role_aliases", [])] if str(term).strip()]
        ))[:12]
        role_terms = list(dict.fromkeys(
            [str(term).strip() for term in [state.get("constraints", {}).get("role", ""), *confirmed_aliases] if str(term).strip()]
        ))
        # Each search call supports at most five queries. Rotate four role terms
        # per round so up to the original title plus eight AI suggestions can be
        # searched across the existing three-round limit.
        role_batch = role_terms[round_number * 4:(round_number + 1) * 4]
        role_queries = list(role_batch)
        result["queries"] = list(dict.fromkeys([*role_queries, *result.get("queries", [])]))[:5]
        return {"search_plan": result}
#让模型决定搜什么（在157时执行调用ai模型）
    def search_jobs_tool(state: WorkflowState) -> dict:
        active_search_config = current_search_config()
        round_number = int(state.get("search_round", 0))
        round_limit = (12, 12, 11)[min(round_number, 2)] if str(active_search_config.get("type", "")).casefold() == "tavily" else 35
        result = call_search_api(state.get("search_plan", {}), {**active_search_config, "cities": state.get("constraints", {}).get("cities", []), "_retry_count": max(0, round_number)}, limit=round_limit)
        existing = state.get("raw_jobs", [])
        normalized = normalize_and_dedupe([*existing, *result])
        for job in normalized:
            if job.get("salary_min_monthly") is None:
                low, high = parse_salary_monthly(job.get("salary_text"))
                job["salary_min_monthly"], job["salary_max_monthly"] = low, high
        return {"raw_jobs": normalized, "search_round": int(state.get("search_round", 0)) + 1}

    def route_after_tool(state: WorkflowState) -> str:
        round_number = int(state.get("search_round", 0))
        return "job_search_agent" if round_number < 3 else "get_job_details"
#执行搜索请求
    def route_after_agent(state: WorkflowState) -> str:
        round_number = int(state.get("search_round", 0))
        if round_number == 0:
            return "search_jobs_tool"
        role_plan = state.get("role_search_plan", {})
        role_terms = list(dict.fromkeys([
            str(term).strip()
            for term in [state.get("constraints", {}).get("role", ""), *role_plan.get("equivalent_titles", [])]
            if str(term).strip()
        ]))
        unsearched_role_terms_remain = round_number * 4 < len(role_terms)
        if round_number < 3 and (unsearched_role_terms_remain or state.get("search_plan", {}).get("retry_search", False)):
            return "search_jobs_tool"
        return "get_job_details"
#搜索循环两个路由函数
    def get_job_details(state: WorkflowState) -> dict:
        # Prefer API-provided descriptions; optionally fetch missing details through a configured API template.
        active_search_config = current_search_config()
        jobs = normalize_and_dedupe(state.get("raw_jobs", []))
        jobs = fetch_tavily_job_pages(jobs, active_search_config)
        detailed_jobs = [fetch_job_detail(job, active_search_config) for job in jobs]
        for job in detailed_jobs:
            if job.get("salary_min_monthly") is None:
                salary_text = job.get("salary_text") or extract_salary_text_from_description(job.get("description"))
                low, high = parse_salary_monthly(salary_text)
                if low is not None:
                    job["salary_text"] = salary_text
                    job["salary_min_monthly"], job["salary_max_monthly"] = low, high
                    job["unknown_fields"] = [field for field in job.get("unknown_fields", []) if field not in {"salary", "salary_text"}]
        return {"jobs": detailed_jobs}
#补充网页内容和薪资
    def normalize_jobs(state: WorkflowState) -> dict:
        normalized = normalize_and_dedupe(state.get("jobs", []))
        job_pages, non_job_pages = split_job_pages(normalized)
        return {"jobs": job_pages, "non_job_results": non_job_pages}

    def extract_job_fields(state: WorkflowState) -> dict:
        jobs = [dict(job) for job in state.get("jobs", [])]
        constraints = state.get("constraints", {})
        targets = []
        for index, job in enumerate(jobs):
            missing = []
            if not str(job.get("city") or "").strip() or str(job.get("city")).strip().casefold() in {"unknown", "未知", "不详"}:
                missing.append("city")
            if job.get("salary_min_monthly") is None:
                missing.append("salary")
            if not str(job.get("work_type") or "").strip() or str(job.get("work_type")).strip().casefold() in {"unknown", "未知", "不详"}:
                missing.append("work_type")
            if constraints.get("education") and not job.get("education_requirement"):
                missing.append("education")
            if constraints.get("candidate_experience_years", constraints.get("minimum_experience_years")) is not None and not job.get("experience_requirement"):
                missing.append("experience")
            if missing:
                targets.append({
                    "job_index": index, "missing_fields": missing,
                    "title": job.get("title"),
                    "source_text": "\n".join((str(job.get("title") or ""), str(job.get("description") or "")[:4500])),
                })

        warnings = []
        for offset in range(0, len(targets), 4):
            batch = targets[offset:offset + 4]
            # Use batch-local indices in the model request, then map them back to
            # the original job list. This avoids ambiguity between a job's
            # global index and its position in the current batch.
            batch_to_job_index = {batch_index: item["job_index"] for batch_index, item in enumerate(batch)}
            batch_payload = [
                {**item, "job_index": batch_index}
                for batch_index, item in enumerate(batch)
            ]
            try:
                extraction = _invoke_structured(model, JobFieldExtractionBatch,
                    "从提供的具体招聘页面标题和正文中抽取明确字段。仅当原文直接写明时才返回，不得从搜索词、公司所在地或常识推断。"
                    "每项必须给出可在原文中逐字找到的 evidence；value 必须出现在该引用中。未写明的字段不要返回。"
                    "salary 返回原文薪资范围；city 返回工作地点；work_type 返回全职、兼职、实习等原文工作性质；"
                    "education 和 experience 只返回明确要求。job_index 必须照抄输入条目的零起始索引。文章、招聘资讯或搜索聚合页不作为岗位字段依据。",
                    json.dumps({"jobs": batch_payload}, ensure_ascii=False), "extract_job_fields")
            except ServiceError as exc:
                warnings.append(f"岗位字段提取失败（第 {offset // 4 + 1} 批）：{safe_error_text(exc)}")
                continue

            facts_by_job: dict[int, list[dict]] = {}
            for fact in extraction.facts:
                original_index = batch_to_job_index.get(fact.job_index)
                if original_index is not None:
                    facts_by_job.setdefault(original_index, []).append(fact.model_dump())
            for original_index, facts in facts_by_job.items():
                jobs[original_index] = _apply_verified_job_facts(jobs[original_index], facts)

        return {"jobs": jobs, "job_field_extraction_warnings": warnings}

    def filter_node(state: WorkflowState) -> dict:
        passing, pending, incomplete, excluded = filter_hard_constraints(state.get("jobs", []), state.get("constraints", {}), state.get("role_search_plan", {}).get("equivalent_titles", []), state.get("preferences", {}))
        return {"passing_jobs": passing, "pending_jobs": pending, "incomplete_jobs": incomplete, "excluded_jobs": excluded}

    def analyze_job_requirements(state: WorkflowState) -> dict:
        passing_output = []
        pending_output = []
        incomplete_output = []
        passing_jobs = state.get("passing_jobs", [])[:30]
        pending_jobs = state.get("pending_jobs", [])[:30]
        incomplete_jobs = state.get("incomplete_jobs", [])[:5]
        targets = ([(job, passing_output) for job in passing_jobs]
                   + [(job, pending_output) for job in pending_jobs]
                   + [(job, incomplete_output) for job in incomplete_jobs])
        def analyze_target(target: tuple[dict, list]) -> tuple[dict, list]:
            job, destination = target
            source_text = "\n".join((str(job.get("title") or ""), str(job.get("description") or "")[:9000]))
            requirements = _invoke_structured(model, JobRequirements,
                "你只从岗位描述中提取要求，未明确写出的内容填未知，不要猜测补全。如果页面明确标出招聘公司，返回 company_name 并提供 company_evidence 原文引用；如果只出现招聘平台名称、页面域名或不确定的线索，company_name 留空。不得使用外部知识推断公司。其他岗位要求也只从原文提取，未写明的填未知。",
                json.dumps({"title": job.get("title"), "description": job.get("description", "")[:9000]}, ensure_ascii=False), "analyze_job_requirements")
            enriched = {**job, "requirements": requirements.model_dump()}
            company = str(requirements.company_name or "").strip()
            evidence = str(requirements.company_evidence or "").strip()
            normalized_source = re.sub(r"\s+", "", source_text).casefold()
            normalized_evidence = re.sub(r"\s+", "", evidence).casefold()
            normalized_company = re.sub(r"\s+", "", company).casefold()
            if (not enriched.get("company") and company and evidence and normalized_company in normalized_evidence
                    and normalized_evidence in normalized_source):
                enriched["company"] = company
                enriched["unknown_fields"] = [field for field in enriched.get("unknown_fields", []) if field not in {"company", "公司"}]
            return enriched, destination
        with ThreadPoolExecutor(max_workers=4) as executor:
            for enriched, destination in executor.map(analyze_target, targets):
                destination.append(enriched)
        return {"analyzed_jobs": passing_output, "pending_jobs": pending_output, "incomplete_jobs": incomplete_output}

    def analyze_uncertain_jobs(state: WorkflowState) -> dict:
        """Analyze incomplete candidates too, so they remain useful downstream."""
        def assess(job: dict) -> dict:
            assessment = _invoke_structured(model, PendingJobAssessment,
                "根据用户简历证据和岗位原文，对硬性条件信息不完整的真实岗位做定性参考分析。"
                "不得把未知字段当成符合或不符合，不生成总分；列出简历证据、岗位证据和需要核实的差距。",
                json.dumps({
                    "profile": state.get("profile", {}),
                    "preferences": state.get("preferences", {}),
                    "title": job.get("title"),
                    "description": str(job.get("description") or "")[:9000],
                    "requirements": job.get("requirements", {}),
                    "missing_hard_conditions": job.get("missing_hard_conditions", []),
                }, ensure_ascii=False), "analyze_uncertain_jobs")
            return {**job, "pending_analysis": assessment.model_dump()}

        pending_output: list[dict] = []
        incomplete_output: list[dict] = []
        pending_jobs = state.get("pending_jobs", [])
        incomplete_jobs = state.get("incomplete_jobs", [])
        with ThreadPoolExecutor(max_workers=4) as executor:
            assessed = list(executor.map(assess, [*pending_jobs, *incomplete_jobs]))
        pending_output.extend(assessed[:len(pending_jobs)])
        incomplete_output.extend(assessed[len(pending_jobs):])
        return {"pending_jobs": pending_output, "incomplete_jobs": incomplete_output}

    def match_jobs(state: WorkflowState) -> dict:
        def match_one(job: dict) -> dict:
            result = _invoke_structured(model, JobMatch,
                "按能力、职责、背景、发展方向、可迁移经验五维对照画像与岗位。每维给0-100分、依据、简历证据、岗位要求和差距。没有证据则写信息不足，不评价性格或潜力。不要计算加权总分。"
                "用户允许搜索相关或相邻的 AI 岗位，因此不得仅因岗位名称与目标名称不同就判为不匹配；要结合岗位职责、AI 实际应用和用户简历评估相关度。"
                "职责关联较弱时，在职责、发展方向等维度给出较低分并说明原因，相关度较强的岗位按证据给分。",
                json.dumps({
                    "target_role": state.get("constraints", {}).get("role", ""),
                    "related_role_titles": state.get("role_search_plan", {}).get("equivalent_titles", []),
                    "job_title": job.get("title", ""),
                    "profile": state.get("profile", {}),
                    "preferences": state.get("preferences", {}),
                    "requirements": job.get("requirements", {}),
                }, ensure_ascii=False), "match_jobs")
            return {**job, "match": result.model_dump()}
        with ThreadPoolExecutor(max_workers=4) as executor:
            output = list(executor.map(match_one, state.get("analyzed_jobs", [])))
        return {"analyzed_jobs": output}
#模型评估职位匹配（invoke254、290、310、332）
    def rank_and_aggregate(state: WorkflowState) -> dict:
        ranked = rank_jobs(state.get("analyzed_jobs", []))
        stats = aggregate_results(ranked, state.get("passing_jobs", []), state.get("incomplete_jobs", []), pending=state.get("pending_jobs", []))
        stats["searched_count"] = len(state.get("jobs", []))
        stats["excluded_non_job_count"] = len(state.get("non_job_results", []))
        stats["user_confirmed_count"] = len(state.get("user_confirmed_jobs", []))
        stats["verified_pass_count"] = stats["hard_filter_pass_count"] + stats["user_confirmed_count"]
        return {"ranked_jobs": ranked, "stats": stats}
#排序、统计
    def career_plan(state: WorkflowState) -> dict:
        ranked_jobs = state.get("ranked_jobs", [])
        pending_jobs = state.get("pending_jobs", [])
        incomplete_jobs = state.get("incomplete_jobs", [])
        if pending_jobs and incomplete_jobs:
            uncertain_jobs = (
                [{**job, "filter_status": "待核实"} for job in pending_jobs[:3]]
                + [{**job, "filter_status": "信息不全"} for job in incomplete_jobs[:2]]
            )
        else:
            uncertain_jobs = (
                [{**job, "filter_status": "待核实"} for job in pending_jobs]
                + [{**job, "filter_status": "信息不全"} for job in incomplete_jobs]
            )[:5]
        matched_limit = 5 if uncertain_jobs else 10
        matched_evidence = [{
            **job,
            "filter_status": "用户核实通过" if job.get("user_confirmed") else "符合硬性条件",
        } for job in ranked_jobs[:matched_limit]]
        evidence_jobs = [*matched_evidence, *uncertain_jobs]

        categories = int(bool(matched_evidence)) + int(bool(pending_jobs)) + int(bool(incomplete_jobs))
        if not evidence_jobs:
            source = "none"
        elif categories > 1:
            source = "mixed_jobs"
        elif matched_evidence:
            source = "matched_jobs"
        elif pending_jobs:
            source = "pending_jobs"
        else:
            source = "incomplete_jobs"

        if not evidence_jobs:
            return {"career_plan": CareerPlan().model_dump(), "career_plan_source": source,
                    "career_plan_reference_jobs": [], "stage": "complete"}

        job_evidence = [{
            "title": job.get("title"), "company": job.get("company"),
            "city": job.get("city"), "salary_text": job.get("salary_text"),
            "source_name": job.get("source_name"), "source_url": job.get("source_url"),
            "requirements": job.get("requirements", {}),
            "match": job.get("match"),
            "pending_analysis": job.get("pending_analysis"),
            "filter_status": job.get("filter_status"),
            "unknown_fields": job.get("unknown_fields", []),
            "missing_hard_conditions": job.get("missing_hard_conditions", []),
        } for job in evidence_jobs]
        if source == "matched_jobs":
            system = "根据用户简历和系统硬筛通过或用户核实通过的真实岗位生成职业建议。区分通过来源；用户核实通过不代表匹配度高。说明优势、可执行建议及依据，不承诺录用或就业结果。"
        elif source == "mixed_jobs":
            system = (
                "根据简历和提供的真实岗位生成职业建议。job_evidence 的 filter_status 区分已符合岗位和信息待核实岗位。"
                "可以参考两类岗位，但必须说明哪些信息尚未确认；未知条件不能当成符合或不符合，不生成虚假的匹配结论。"
                "建议说明已有优势、需要补强的技能和可执行下一步，并引用依据，不承诺录用或就业结果。"
            )
        elif source == "pending_jobs":
            system = (
                "没有已确认通过硬筛的岗位。根据用户简历和最多5个只缺1项硬条件的真实岗位生成定性职业建议。"
                "只使用简历证据和岗位明确写出的要求；未知条件标为未知，不生成匹配分。"
            )
        else:
            system = (
                "没有已确认通过硬筛的岗位。根据用户简历和最多5个信息不全但较接近的真实岗位生成定性职业建议。"
                "只依据简历证据和岗位明确写出的要求；说明信息缺失和需要核实之处，不生成匹配分或就业承诺。"
            )
        plan = _invoke_structured(model, CareerPlan, system,
            json.dumps({"profile": state.get("profile", {}), "job_evidence": job_evidence}, ensure_ascii=False), "career_plan")
        return {"career_plan": plan.model_dump(), "career_plan_source": source,
                "career_plan_reference_jobs": job_evidence, "stage": "complete"}
#生成职业建议
    def route_after_requirements(state: WorkflowState) -> str:
        return "match_jobs" if state.get("passing_jobs") else "rank_and_aggregate"

    graph = StateGraph(WorkflowState)
    graph.add_node("build_profile", build_profile)
    graph.add_node("confirm_profile", confirm_profile)
    graph.add_node("job_search_agent", job_search_agent)
    graph.add_node("search_jobs_tool", search_jobs_tool)
    graph.add_node("get_job_details", get_job_details)
    graph.add_node("normalize_jobs", normalize_jobs)
    graph.add_node("extract_job_fields", extract_job_fields)
    graph.add_node("filter_hard_constraints", filter_node)
    graph.add_node("analyze_job_requirements", analyze_job_requirements)
    graph.add_node("analyze_uncertain_jobs", analyze_uncertain_jobs)
    graph.add_node("match_jobs", match_jobs)
    graph.add_node("rank_and_aggregate", rank_and_aggregate)
    graph.add_node("career_plan", career_plan)
    graph.add_edge(START, "build_profile")
    graph.add_edge("build_profile", "confirm_profile")
    graph.add_edge("confirm_profile", "job_search_agent")
    graph.add_conditional_edges("job_search_agent", route_after_agent, {"search_jobs_tool": "search_jobs_tool", "get_job_details": "get_job_details"})
    graph.add_conditional_edges("search_jobs_tool", route_after_tool, {"job_search_agent": "job_search_agent", "get_job_details": "get_job_details"})
    graph.add_edge("get_job_details", "normalize_jobs")
    graph.add_edge("normalize_jobs", "extract_job_fields")
    graph.add_edge("extract_job_fields", "filter_hard_constraints")
    graph.add_edge("filter_hard_constraints", "analyze_job_requirements")
    graph.add_edge("analyze_job_requirements", "analyze_uncertain_jobs")
    graph.add_conditional_edges("analyze_uncertain_jobs", route_after_requirements,
                                {"match_jobs": "match_jobs", "rank_and_aggregate": "rank_and_aggregate"})
    graph.add_edge("match_jobs", "rank_and_aggregate")
    graph.add_edge("rank_and_aggregate", "career_plan")
    graph.add_edge("career_plan", END)
    return graph.compile(checkpointer=InMemorySaver() if use_in_memory_checkpointer else None)
