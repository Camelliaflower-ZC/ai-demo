from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

WEIGHTS = {
    "capability": 0.30,
    "responsibilities": 0.25,
    "background": 0.15,
    "growth_direction": 0.20,
    "transferable_experience": 0.10,
}


def _norm(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold()


_LOCATION_LABEL_RE = re.compile(
    r"(?:工作地点|工作城市|办公地点|工作地址|招聘地点|工作区域|工作地)\s*[:：]?\s*([^\r\n。；;|]{1,100})",
    re.I,
)
_EXPERIENCE_RANGE_RE = re.compile(
    r"(\d+)\s*[-~至到]\s*(\d+)\s*年(?:及以上|以上|相关工作经验|工作经验|经验|工作年限)?",
    re.I,
)
_EXPERIENCE_SINGLE_RE = re.compile(
    r"(\d+)\s*年(?:及以上|以上|相关工作经验|工作经验|经验|工作年限)",
    re.I,
)
_EXPERIENCE_PREFIX_RE = re.compile(r"(?:至少|不低于|不少于)\s*(\d+)\s*年", re.I)
_EXPERIENCE_PREFERENCE_RE = re.compile(r"优先|加分|最好|preferred|bonus|plus", re.I)


def _city_key(value: Any) -> str:
    city = _norm(value).strip("，,、/|;；()（）")
    if city.endswith("市"):
        city = city[:-1]
    return city


def _city_contains(requested_city: str, location_text: str) -> bool:
    requested = _city_key(requested_city)
    location = _norm(location_text)
    return bool(requested and requested in location)


def _explicit_location(description: str) -> tuple[str, str] | None:
    match = _LOCATION_LABEL_RE.search(description or "")
    if not match:
        return None
    location = match.group(1).strip(" \t，,、/|;；:：")
    if not location:
        return None
    return location, match.group(0).strip()


def _required_minimum_experience_years(text: str) -> int | None:
    """Return the highest explicit mandatory minimum, ignoring preferred years."""
    clauses = re.split(r"[，,。；;\n]+", text or "")
    required: list[int] = []
    for clause in clauses:
        if _EXPERIENCE_PREFERENCE_RE.search(clause):
            continue
        ranges = list(_EXPERIENCE_RANGE_RE.finditer(clause))
        required.extend(int(match.group(1)) for match in ranges)
        covered = [(match.start(), match.end()) for match in ranges]
        prefixes = list(_EXPERIENCE_PREFIX_RE.finditer(clause))
        required.extend(int(match.group(1)) for match in prefixes)
        covered.extend((match.start(), match.end()) for match in prefixes)
        for match in _EXPERIENCE_SINGLE_RE.finditer(clause):
            if any(start <= match.start() < end for start, end in covered):
                continue
            required.append(int(match.group(1)))
    return max(required) if required else None


def _posted_timestamp(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return 0.0


def normalize_and_dedupe(jobs: list[dict]) -> list[dict]:
    deduped: dict[str, dict] = {}
    for original in jobs:
        job = dict(original)
        for key in ("title", "company", "city", "salary_text", "description", "source_name", "source_url"):
            job[key] = str(job.get(key) or "").strip()
        job["unknown_fields"] = list(job.get("unknown_fields") or [])
        url = _norm(job.get("source_url", "").rstrip("/"))
        fallback = "|".join(_norm(job.get(k)) for k in ("company", "title", "city"))
        key = url or fallback
        if not key.strip("|"):
            continue
        if key in deduped:
            existing = deduped[key]
            # Keep the record with the fullest available description and fields.
            if len(job.get("description", "")) > len(existing.get("description", "")):
                deduped[key] = {**existing, **{k: v for k, v in job.items() if v not in (None, "", [])}}
            continue
        deduped[key] = job
    return list(deduped.values())[:35]


_NON_JOB_TITLE_PATTERNS = (
    re.compile(r"有哪些机会|有什么机会|是什么|做什么(?:的)?|工作内容描述|岗位解读|招聘指南|求职攻略|行业前景|就业前景|岗位趋势分析|最新岗位|招聘网|招聘.{0,8}人才|人才网", re.I),
)


def split_job_pages(jobs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove clear career articles and recruitment landing pages from job candidates."""
    job_pages, non_job_pages = [], []
    for original in jobs:
        job = dict(original)
        title = str(job.get("title") or "").strip()
        if any(pattern.search(title) for pattern in _NON_JOB_TITLE_PATTERNS):
            job["non_job_reason"] = "标题显示为招聘资讯、岗位介绍或招聘聚合页，不是具体职位"
            non_job_pages.append(job)
        else:
            if job.get("source_name") in {"Tavily 网页搜索", "Firecrawl 网页搜索"} or job.get("web_search_result"):
                text = title + "\n" + str(job.get("description") or "")
                has_duties = bool(re.search(r"岗位职责|工作职责|职位描述|工作内容", text))
                has_requirements = bool(re.search(r"任职要求|岗位要求|职位要求|任职资格", text))
                if not (has_duties and has_requirements):
                    job["page_verification_needed"] = True
            job_pages.append(job)
    return job_pages, non_job_pages


def filter_hard_constraints(jobs: list[dict], constraints: dict, aliases: list[str] | None = None, preferences: dict | None = None) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    cities = [_norm(x) for x in constraints.get("cities", []) if x]
    minimum_salary = constraints.get("minimum_salary")
    work_type = _norm(constraints.get("work_type"))
    education = _norm(constraints.get("education"))
    years = constraints.get("candidate_experience_years", constraints.get("minimum_experience_years"))
    preferences = preferences or {}
    preference_terms = [str(term) for key in ("industries", "skills", "other") for term in (preferences.get(key, []) if isinstance(preferences.get(key, []), list) else [preferences.get(key)]) if term]
    passing, pending, incomplete, excluded = [], [], [], []
    for original in jobs:
        job = dict(original)
        title = _norm(job.get("title"))
        city_raw = str(job.get("city") or "").strip()
        unknown_values = {"unknown", "\u672a\u77e5", "\u4e0d\u8be6", "\u672a\u63d0\u4f9b"}
        city = "" if city_raw.casefold() in unknown_values else _norm(city_raw)
        location_evidence = dict(job.get("field_evidence") or {})
        explicit_location = _explicit_location(str(job.get("description") or ""))
        if explicit_location:
            location_value, location_quote = explicit_location
            # Prefer a labeled location in the job details. This recovers
            # multi-city postings when extraction returned only one city.
            if not city or (cities and not any(_city_contains(item, city) for item in cities)
                            and any(_city_contains(item, location_value) for item in cities)):
                city_raw = location_value
                city = _norm(city_raw)
                job["city"] = city_raw
            location_evidence.setdefault("city", location_quote)
            job["field_evidence"] = location_evidence
        reasons: list[str] = []
        field_labels = {"company": "公司", "city": "工作城市", "salary_text": "薪资", "description": "岗位描述", "work_type": "工作类型", "posted_at": "发布时间", "source_url": "原始岗位链接"}
        # Only selected conditions block a job when their value is missing.
        hard_condition_fields: set[str] = set()
        if cities:
            hard_condition_fields.add("city")
        if work_type:
            hard_condition_fields.add("work_type")
        unknown: list[str] = [
            field_labels[field]
            for field in job.get("unknown_fields", [])
            if field in field_labels and field in hard_condition_fields
        ]
        if job.get("page_verification_needed"):
            unknown.append("是否为具体招聘岗位")
        display_unknowns = [field_labels.get(field, field) for field in job.get("unknown_fields", [])]
        if explicit_location:
            job["unknown_fields"] = [
                field for field in job.get("unknown_fields", [])
                if str(field).casefold() not in {"city", "location", "work_location", "工作地点", "工作城市", "地点"}
            ]
            display_unknowns = [field_labels.get(field, field) for field in job.get("unknown_fields", [])]
            unknown = [value for value in unknown if value != field_labels["city"]]

        salary_low = job.get("salary_min_monthly")
        salary_high = job.get("salary_max_monthly")
        if salary_low is None:
            display_unknowns.append("薪资")
            if minimum_salary is not None:
                unknown.append("薪资")
        elif minimum_salary is not None:
            salary_low = float(salary_low)
            salary_high = float(salary_high) if salary_high is not None else salary_low
            if salary_high < float(minimum_salary):
                reasons.append("薪资范围上限低于最低可接受月薪")
            elif salary_low < float(minimum_salary):
                job["salary_fit_status"] = "overlap"
            else:
                job["salary_fit_status"] = "meets"

        # Role relevance is deliberately soft: related titles (especially
        # adjacent AI roles) remain candidates and are evaluated by AI matching.
        city_evidence_text = " ".join((city_raw, str(location_evidence.get("city") or "")))
        city_matches = any(_city_contains(requested_city, city_evidence_text) for requested_city in cities)
        if cities and not city_matches and not city:
            unknown.append("工作城市")
        elif cities and not city_matches:
            reasons.append("工作城市不符合条件")
        if work_type:
            actual_type_raw = str(job.get("work_type") or "").strip()
            actual_type = "" if actual_type_raw.casefold() in unknown_values else _norm(actual_type_raw)
            if not actual_type:
                unknown.append("工作类型")
            elif work_type not in actual_type and actual_type not in work_type:
                reasons.append("工作类型不符合条件")
        description = str(job.get("description", ""))
        education_text = " ".join((description, str(job.get("education_requirement") or "")))
        experience_text = " ".join((description, str(job.get("experience_requirement") or "")))
        if education:
            education_rank = {"高中": 0, "中专": 1, "大专": 2, "本科": 3, "硕士": 4, "博士": 5}
            normalized_description = _norm(education_text)
            if "学历不限" in normalized_description or "不限学历" in normalized_description:
                pass
            else:
                found_level = None
                for label, rank in (("博士", 5), ("硕士", 4), ("研究生", 4), ("本科", 3), ("大专", 2), ("专科", 2), ("中专", 1), ("高中", 0)):
                    position = normalized_description.find(label)
                    if position >= 0:
                        context = normalized_description[max(0, position - 6):position + len(label) + 6]
                        if "优先" in context or "加分" in context:
                            continue
                        found_level = rank
                        break
                if found_level is None:
                    unknown.append("学历要求")
                elif found_level > education_rank.get(education, 99):
                    reasons.append("岗位学历要求高于已填写学历")
        if years is not None:
            mandatory = _required_minimum_experience_years(experience_text)
            # Missing or preferred experience requirements do not block a job.
            if mandatory is not None and mandatory > float(years):
                reasons.append("岗位明确要求的最低工作年限超过你的经验")
        job["excluded_reasons"] = reasons
        job["unknown_fields"] = sorted(set(display_unknowns + unknown))
        job["incomplete"] = bool(unknown)
        job["missing_hard_conditions"] = sorted(set(unknown))
        haystack = _norm(" ".join(str(job.get(k) or "") for k in ("title", "company", "description", "city")))
        fit = sum(1 for term in preference_terms if _norm(term) in haystack)
        job["_known_condition_fit"] = fit
        if reasons:
            excluded.append(job)
            continue
        missing_hard_conditions = job["missing_hard_conditions"]
        if len(missing_hard_conditions) == 1:
            pending.append(job)
        elif missing_hard_conditions:
            incomplete.append(job)
        else:
            passing.append(job)
    pending.sort(key=lambda j: (-j.get("_known_condition_fit", 0), -_posted_timestamp(j.get("posted_at"))))
    incomplete.sort(key=lambda j: (-j.get("_known_condition_fit", 0), len(j.get("missing_hard_conditions", [])), -_posted_timestamp(j.get("posted_at"))))
    for job in [*pending, *incomplete]:
        job.pop("_known_condition_fit", None)
    for job in excluded:
        job.pop("_known_condition_fit", None)
    passing.sort(key=lambda j: _posted_timestamp(j.get("posted_at")), reverse=True)
    return passing[:30], pending[:30], incomplete[:5], excluded


def aggregate_results(jobs: list[dict], passing: list[dict], incomplete: list[dict], threshold: float = 60, high_threshold: float = 80, pending: list[dict] | None = None) -> dict:
    scores = [float(job["total_score"]) for job in jobs if job.get("total_score") is not None]
    ranges = {"0–39": 0, "40–59": 0, "60–79": 0, "80–100": 0}
    for score in scores:
        if score < 40:
            ranges["0–39"] += 1
        elif score < 60:
            ranges["40–59"] += 1
        elif score < 80:
            ranges["60–79"] += 1
        else:
            ranges["80–100"] += 1
    salary_values = [float(j["salary_min_monthly"]) for j in jobs if j.get("salary_min_monthly") is not None]
    return {
        "searched_count": 0,  # Set to the actual normalized search count by the graph.
        "hard_filter_pass_count": len(passing),
        "matched_count": len(scores),
        "high_match_count": sum(s >= high_threshold for s in scores),
        "threshold_count": sum(s >= threshold for s in scores),
        "match_distribution": ranges,
        "salary_known_count": len(salary_values),
        "salary_unknown_count": sum(j.get("salary_min_monthly") is None for j in [*jobs, *(pending or []), *incomplete]),
        "salary_min_monthly_avg": round(sum(salary_values) / len(salary_values), 2) if salary_values else None,
        "incomplete_count": len(incomplete),
        "pending_count": len(pending or []),
        "uncertain_count": len(incomplete) + len(pending or []),
        "city_distribution": _count_field(jobs, "city"),
        "work_type_distribution": _count_field(jobs, "work_type"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _count_field(jobs: list[dict], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for job in jobs:
        label = str(job.get(field) or "未知")
        counts[label] = counts.get(label, 0) + 1
    return counts


def calculate_total_score(match: dict, weights: dict[str, float] | None = None) -> float:
    weights = weights or WEIGHTS
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("匹配权重之和必须大于 0")
    value = sum(float(match[key]["score"]) * weight for key, weight in weights.items()) / total_weight
    return round(value, 1)


def rank_jobs(jobs: list[dict], weights: dict[str, float] | None = None) -> list[dict]:
    ranked = []
    for original in jobs:
        job = dict(original)
        job["total_score"] = calculate_total_score(job["match"], weights)
        ranked.append(job)
    return sorted(ranked, key=lambda j: (j["total_score"], _posted_timestamp(j.get("posted_at"))), reverse=True)
