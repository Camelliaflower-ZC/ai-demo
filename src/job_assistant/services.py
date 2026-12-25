from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .schemas import CandidateProfile

logger = logging.getLogger("job_assistant")
CALL_EVENTS: list[dict[str, Any]] = []
#导入变量

class ServiceError(RuntimeError):
    pass


def safe_error_text(error: Exception, limit: int = 600) -> str:
    """Keep useful provider diagnostics while redacting common bearer/API key shapes."""
    message = str(error)
    message = re.sub(r"(?i)(bearer\s+)[^\s,\"'}]+", r"\1[REDACTED]", message)
    message = re.sub(r"\b(?:sk|fc)-[A-Za-z0-9_-]{10,}\b", "[REDACTED_KEY]", message)
    return message[:limit] or type(error).__name__


def build_chat_model(config: dict[str, str]) -> BaseChatModel:
    provider = config.get("provider", "").strip()
    model = config.get("model", "").strip()
    api_key = config.get("api_key", "").strip()
    base_url = config.get("base_url", "").strip()
    missing = [name for name, value in (("模型供应商", provider), ("模型名称", model), ("模型 API Key", api_key)) if not value]
    if missing:
        raise ServiceError("请先填写：" + "、".join(missing))
    protocol = config.get("protocol", "自动识别").strip().casefold()
    use_responses_api = protocol == "responses api" or (
        protocol == "自动识别" and ("codex-lb" in provider.casefold() or "/backend-api/codex" in base_url.casefold())
    )
    # ChatOpenAI supports OpenAI-compatible endpoints; provider/base URL stay user-configurable.
    return ChatOpenAI(
        model=model,
        api_key=SecretStr(api_key),
        base_url=base_url or None,
        temperature=0,
        max_retries=0,
        timeout=60,
        use_responses_api=use_responses_api,
    )
#错误处理与模型客户端

def load_resume_documents(file_name: str, data: bytes) -> list[Document]:
    suffix = Path(file_name).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise ServiceError("简历仅支持 PDF 或 DOCX 文件。")
    import tempfile
    from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(data)
        temp_path = Path(temp_file.name)
    try:
        loader = PyPDFLoader(str(temp_path)) if suffix == ".pdf" else Docx2txtLoader(str(temp_path))
        return loader.load()
    finally:
        temp_path.unlink(missing_ok=True)


def extract_resume_text(file_name: str, data: bytes) -> str:
    docs = load_resume_documents(file_name, data)
    text = "\n\n".join(doc.page_content.strip() for doc in docs if doc.page_content.strip())
    if not text:
        raise ServiceError("未能从简历中提取文字，请上传可复制文字的 PDF 或 DOCX。")
    return text
#读取简历

def log_call(node: str, model: str, started: float, *, retry_count: int = 0, error: str | None = None) -> None:
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    # Never log prompt, resume text, request headers, or credentials.
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "node": node, "model": model or "未配置", "elapsed_ms": elapsed_ms, "retry_count": retry_count, "failed": bool(error)}
    if error:
        payload["error"] = error[:300]
    CALL_EVENTS.append(payload)
    logger.info(json.dumps(payload, ensure_ascii=False))


def call_events_since(index: int = 0) -> tuple[int, list[dict[str, Any]]]:
    safe_index = max(0, min(index, len(CALL_EVENTS)))
    return len(CALL_EVENTS), [dict(item) for item in CALL_EVENTS[safe_index:]]
#调用日志记录

def _dig(value: Any, path: str) -> Any:
    if not path:
        return value
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit():
            value = value[int(part)] if int(part) < len(value) else None
        else:
            return None
    return value


def _firecrawl_rows(data: Any) -> list[dict]:
    """Accept Firecrawl v2's grouped results and compatible list-shaped responses."""
    payload = data.get("data", data) if isinstance(data, dict) else data
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        rows = payload.get("web") or payload.get("results") or payload.get("jobs") or []
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    return []
#通用 JSON 结构读取与 Firecrawl 结果整理

def _search_firecrawl(plan: dict, config: dict[str, Any], limit: int) -> list[dict]:
    api_key = config.get("api_key", "").strip()
    if not api_key:
        raise ServiceError("请先在 API 设置中填写 Firecrawl API Key。")
    url = config.get("api_url", "https://api.firecrawl.dev/v2/search").strip()
    queries = [str(query).strip() for query in plan.get("queries", []) if str(query).strip()][:5]
    if not queries:
        raise ServiceError("AI 搜索代理没有生成有效的岗位搜索关键词。")
    cities = [str(city).strip() for city in config.get("cities", []) if str(city).strip()]
    started = time.perf_counter()
    output: list[dict] = []
    seen_urls: set[str] = set()
    try:
        for query in queries:
            city_hint = " ".join(cities[:3])
            search_query = f"{query} 招聘 岗位 {city_hint}".strip()
            response = requests.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "application/json"},
                json={"query": search_query, "limit": min(20, max(5, limit)), "lang": "zh", "country": "cn",
                      "sources": ["web"], "scrapeOptions": {"formats": ["markdown"]}},
                timeout=45,
            )
            response.raise_for_status()
            data = response.json()
            rows = _firecrawl_rows(data)
            if not rows and isinstance(data, dict) and data.get("success") is False:
                raise ServiceError("Firecrawl 搜索失败，请检查账户状态、API Key 和请求额度。")
            for row in rows:
                title = row.get("title")
                source_url = row.get("url")
                if not title or not source_url or source_url in seen_urls:
                    continue
                seen_urls.add(source_url)
                description = row.get("markdown") or row.get("description") or row.get("content") or ""
                output.append({
                    "title": str(title).strip(), "company": None, "city": None,
                    "salary_text": None, "salary_min_monthly": None, "salary_max_monthly": None,
                    "description": str(description), "work_type": None, "posted_at": None,
                    "source_name": config.get("source_name") or "Firecrawl 网页搜索",
                    "source_url": str(source_url), "external_id": None,
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                    "unknown_fields": ["company", "city", "salary_text", "work_type", "posted_at"] + (["description"] if not description else []),
                    "excluded_reasons": [], "incomplete": False,
                })
                if len(output) >= limit:
                    break
            if len(output) >= limit:
                break
        log_call("search_jobs_tool", "Firecrawl Search API", started, retry_count=int(config.get("_retry_count", 0)))
        return output[:limit]
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        reason = f"HTTP {response.status_code} {response.reason or ''}".strip() if response is not None else type(exc).__name__
        log_call("search_jobs_tool", "Firecrawl Search API", started, retry_count=int(config.get("_retry_count", 0)), error=reason)
        raise ServiceError(f"Firecrawl 搜索请求失败：{reason}。请检查 API Key、账户额度和搜索服务状态。") from exc
    except ValueError as exc:
        log_call("search_jobs_tool", "Firecrawl Search API", started, retry_count=int(config.get("_retry_count", 0)), error="invalid_json")
        raise ServiceError("Firecrawl 返回内容不是有效 JSON。") from exc
    except ServiceError as exc:
        log_call("search_jobs_tool", "Firecrawl Search API", started, retry_count=int(config.get("_retry_count", 0)), error=str(exc))
        raise
#调用firecrawl的搜索接口

def _search_tavily(plan: dict, config: dict[str, Any], limit: int) -> list[dict]:
    api_key = config.get("api_key", "").strip()
    if not api_key:
        raise ServiceError("请先在 API 设置中填写 Tavily API Key。")
    url = config.get("api_url", "https://api.tavily.com/search").strip()
    queries = [str(query).strip() for query in plan.get("queries", []) if str(query).strip()][:5]
    if not queries:
        raise ServiceError("AI 搜索代理没有生成有效的岗位搜索关键词。")
    cities = [str(city).strip() for city in config.get("cities", []) if str(city).strip()]
    started = time.perf_counter()
    output: list[dict] = []
    seen_urls: set[str] = set()
    try:
        for query_index, query in enumerate(queries):
            city = cities[query_index % len(cities)] if cities else ""
            search_query = f"{city} {query} 招聘 职位".strip()
            query_limit = limit // len(queries) + (1 if query_index < limit % len(queries) else 0)
            if not query_limit:
                break
            response = requests.post(
                url,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                json={
                    "api_key": api_key,
                    "query": search_query,
                    "topic": "general",
                    "search_depth": "basic",
                    "max_results": min(20, max(5, query_limit)),
                    "include_answer": False,
                    "include_raw_content": True,
                },
                timeout=45,
            )
            response.raise_for_status()
            data = response.json()
            rows = data.get("results", []) if isinstance(data, dict) else []
            if not isinstance(rows, list):
                raise ServiceError("Tavily 响应中没有可识别的 results 列表。")
            added_for_query = 0
            for row in rows:
                if not isinstance(row, dict):
                    continue
                title, source_url = row.get("title"), row.get("url")
                if not title or not source_url or source_url in seen_urls:
                    continue
                seen_urls.add(source_url)
                content = row.get("raw_content") or row.get("content") or ""
                output.append({
                    "title": str(title).strip(), "company": None, "city": None,
                    "salary_text": None, "salary_min_monthly": None, "salary_max_monthly": None,
                    "description": str(content), "work_type": None,
                    "posted_at": row.get("published_date"),
                    "source_name": config.get("source_name") or "Tavily 网页搜索",
                    "web_search_result": True,
                    "source_url": str(source_url), "external_id": None,
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                    "unknown_fields": ["company", "city", "salary_text", "work_type"] + (["description"] if not content else []) + (["posted_at"] if not row.get("published_date") else []),
                    "excluded_reasons": [], "incomplete": False,
                })
                added_for_query += 1
                if len(output) >= limit or added_for_query >= query_limit:
                    break
            if len(output) >= limit:
                break
        log_call("search_jobs_tool", "Tavily Search API", started, retry_count=int(config.get("_retry_count", 0)))
        return output[:limit]
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        reason = f"HTTP {response.status_code} {response.reason or ''}".strip() if response is not None else type(exc).__name__
        if response is not None:
            try:
                error_data = response.json()
                detail = (error_data.get("detail") or error_data.get("message") or error_data.get("error")) if isinstance(error_data, dict) else error_data
                if detail:
                    detail_text = json.dumps(detail, ensure_ascii=False) if isinstance(detail, (dict, list)) else str(detail)
                    detail_text = detail_text.replace(api_key, "[REDACTED]")[:400]
                    reason = f"{reason}: {detail_text}"
            except ValueError:
                pass
        log_call("search_jobs_tool", "Tavily Search API", started, retry_count=int(config.get("_retry_count", 0)), error=reason)
        raise ServiceError(f"Tavily 搜索请求失败：{reason}。请检查 API Key、账户额度和服务状态。") from exc
    except ValueError as exc:
        log_call("search_jobs_tool", "Tavily Search API", started, retry_count=int(config.get("_retry_count", 0)), error="invalid_json")
        raise ServiceError("Tavily 返回内容不是有效 JSON。") from exc
    except ServiceError as exc:
        log_call("search_jobs_tool", "Tavily Search API", started, retry_count=int(config.get("_retry_count", 0)), error=str(exc))
        raise
#调用tavily的搜索接口

def search_jobs(plan: dict, config: dict[str, Any], *, limit: int = 35) -> list[dict]:
    """Call the selected real search provider and normalize its returned job candidates."""
    if str(config.get("type", "")).strip().casefold() == "firecrawl":
        return _search_firecrawl(plan, config, limit)
    if str(config.get("type", "")).strip().casefold() == "tavily":
        return _search_tavily(plan, config, limit)
    url = config.get("api_url", "").strip()
    if not url:
        raise ServiceError("请先填写岗位搜索 API URL。")
    method = config.get("method", "POST").upper()
    headers = {"Accept": "application/json"}
    api_key = config.get("api_key", "").strip()
    if api_key:
        header_name = config.get("auth_header", "Authorization") or "Authorization"
        prefix = config.get("auth_prefix", "Bearer")
        headers[header_name] = f"{prefix} {api_key}".strip()
    body = {
        "queries": plan.get("queries", []),
        "keywords": plan.get("queries", []),
        "cities": config.get("cities", []),
        "limit": limit,
    }
    started = time.perf_counter()
    try:
        response = requests.request(method, url, headers=headers, json=body if method != "GET" else None,
                                    params=body if method == "GET" else None, timeout=30)
        response.raise_for_status()
        data = response.json()
        rows = _dig(data, config.get("results_path", "jobs"))
        if not isinstance(rows, list):
            raise ServiceError("搜索 API 响应中未找到岗位列表；请检查结果路径配置或提供 API 文档。")
        output = []
        mapping = config.get("field_mapping", {})
        for row in rows[:limit]:
            if not isinstance(row, dict):
                continue
            def field(name: str, default: Any = None) -> Any:
                return _dig(row, mapping.get(name, name)) if mapping.get(name, name) else default
            job = {
                "title": field("title"), "company": field("company"), "city": field("city"),
                "salary_text": field("salary"), "salary_min_monthly": None, "salary_max_monthly": None,
                "description": field("description", "") or "", "work_type": field("work_type"),
                "posted_at": field("posted_at"), "source_name": config.get("source_name") or "用户配置的岗位 API",
                "source_url": field("url"), "external_id": field("id"), "collected_at": datetime.now(timezone.utc).isoformat(),
                "unknown_fields": [], "excluded_reasons": [], "incomplete": False,
            }
            job["unknown_fields"] = [key for key in ("title", "company", "city", "salary_text", "description", "work_type", "posted_at", "source_url") if not job.get(key)]
            if job["title"]:
                output.append(job)
        log_call("search_jobs_tool", config.get("source_name", "用户岗位 API"), started, retry_count=int(config.get("_retry_count", 0)))
        return output
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        if response is not None:
            reason = f"HTTP {response.status_code} {response.reason or ''}".strip()
        else:
            reason = type(exc).__name__
        log_call("search_jobs_tool", config.get("source_name", "用户岗位 API"), started, retry_count=int(config.get("_retry_count", 0)), error=reason)
        raise ServiceError(f"岗位搜索服务请求失败：{reason}。请检查搜索接口 URL、认证方式、请求参数和服务状态。") from exc
    except ServiceError as exc:
        log_call("search_jobs_tool", config.get("source_name", "用户岗位 API"), started, retry_count=int(config.get("_retry_count", 0)), error=str(exc))
        raise
    except ValueError as exc:
        log_call("search_jobs_tool", config.get("source_name", "用户岗位 API"), started, retry_count=int(config.get("_retry_count", 0)), error="invalid_json")
        raise ServiceError("岗位搜索服务返回的内容不是有效 JSON。") from exc
#统一职位搜索入口



def extract_salary_text_from_description(description: str | None) -> str | None:
    """Find an explicit salary phrase in page text; never infer an amount."""
    if not description:
        return None
    salary_range = re.compile(
        r"(?<![\d.])\d+(?:\.\d+)?\s*(?:k|千|万|元)?\s*[-~至到]\s*"
        r"\d+(?:\.\d+)?\s*(?:k|千|万|元)(?:\s*(?:/|每)?(?:月|年|月薪|年薪))?",
        re.I,
    )
    single_k = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s*(?:k|千)(?:元)?(?:\s*(?:/月|每月|月薪))?", re.I)
    labels = re.compile(r"薪资|薪酬|月薪|年薪|工资|待遇|报酬")
    for line in description.splitlines():
        for label in labels.finditer(line):
            window = line[label.start():label.start() + 120]
            if re.search(r"面议|可议|可谈", window[:50]):
                return "面议"
            match = salary_range.search(window) or single_k.search(window)
            if match:
                phrase = match.group(0).strip(" ：:，,。；;\t")
                if "年薪" in line or "年包" in line:
                    phrase += "/年"
                elif "月薪" in line and not re.search(r"/月|每月", phrase):
                    phrase += "/月"
                return phrase
    match = salary_range.search(description)
    if match:
        return match.group(0).strip(" ：:，,。；;\t")
    return None
#薪资文本提取和换算

def fetch_tavily_job_pages(jobs: list[dict], config: dict[str, Any]) -> list[dict]:
    """Best-effort extract original pages for jobs whose company is missing."""
    if str(config.get("type", "")).strip().casefold() != "tavily":
        return jobs
    api_key = str(config.get("api_key", "")).strip()
    if not api_key:
        return jobs

    targets: dict[str, list[dict]] = {}
    for job in jobs:
        url = str(job.get("source_url") or "").strip()
        if (not job.get("company") or job.get("salary_min_monthly") is None) and url.startswith(("https://", "http://")):
            targets.setdefault(url, []).append(job)
    if not targets:
        return jobs

    pages: dict[str, str] = {}
    urls = list(targets)
    for offset in range(0, len(urls), 20):
        batch = urls[offset:offset + 20]
        started = time.perf_counter()
        try:
            response = requests.post(
                "https://api.tavily.com/extract",
                json={"api_key": api_key, "urls": batch, "extract_depth": "basic", "include_images": False},
                timeout=45,
            )
            response.raise_for_status()
            data = response.json()
            results = data.get("results", []) if isinstance(data, dict) else []
            if not isinstance(results, list):
                raise ServiceError("Tavily Extract API response has no results list")
            for item in results:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                content = str(item.get("raw_content") or item.get("content") or "").strip()
                if url in targets and content:
                    pages[url] = content
            log_call("get_job_details", "Tavily Extract API", started)
        except requests.RequestException as exc:
            response = getattr(exc, "response", None)
            reason = f"HTTP {response.status_code}" if response is not None else type(exc).__name__
            log_call("get_job_details", "Tavily Extract API", started, error=reason)
        except (ValueError, ServiceError) as exc:
            log_call("get_job_details", "Tavily Extract API", started, error="invalid_response" if isinstance(exc, ValueError) else str(exc))

    for url, content in pages.items():
        for job in targets[url]:
            existing = str(job.get("description") or "").strip()
            job["description"] = "\n\n".join(part for part in (content, existing) if part)[:20000]
            job["unknown_fields"] = [field for field in job.get("unknown_fields", []) if field != "description"]
            if not job.get("salary_text"):
                salary_text = extract_salary_text_from_description(job["description"])
                if salary_text:
                    job["salary_text"] = salary_text
                    low, high = parse_salary_monthly(salary_text)
                    job["salary_min_monthly"], job["salary_max_monthly"] = low, high
                    if low is not None:
                        job["unknown_fields"] = [field for field in job.get("unknown_fields", []) if field not in {"salary", "salary_text"}]
    return jobs
#tavily网页补充

def fetch_job_detail(job: dict, config: dict[str, Any]) -> dict:
    """Optionally fetch detail through the API's documented detail endpoint template."""
    if str(config.get("type", "")).strip().casefold() == "firecrawl":
        if job.get("description") and len(job["description"]) >= 1200:
            return job
        api_key = config.get("api_key", "").strip()
        if not api_key or not job.get("source_url"):
            return job
        started = time.perf_counter()
        try:
            response = requests.post(
                "https://api.firecrawl.dev/v2/scrape",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "application/json"},
                json={"url": job["source_url"], "formats": ["markdown"]}, timeout=45,
            )
            response.raise_for_status()
            payload = response.json()
            detail = payload.get("data", {}) if isinstance(payload, dict) else {}
            markdown = detail.get("markdown", "") if isinstance(detail, dict) else ""
            if markdown:
                job = {**job, "description": str(markdown), "unknown_fields": [x for x in job.get("unknown_fields", []) if x != "description"]}
            log_call("get_job_details", "Firecrawl Scrape API", started)
        except requests.RequestException as exc:
            response = getattr(exc, "response", None)
            reason = f"HTTP {response.status_code}" if response is not None else type(exc).__name__
            log_call("get_job_details", "Firecrawl Scrape API", started, error=reason)
        except ValueError:
            log_call("get_job_details", "Firecrawl Scrape API", started, error="invalid_json")
        return job
    if job.get("description") or not config.get("details_url_template") or not job.get("external_id"):
        return job
    template = str(config["details_url_template"]).strip()
    url = template.replace("{id}", quote(str(job["external_id"]), safe=""))
    headers = {"Accept": "application/json"}
    api_key = config.get("api_key", "").strip()
    if api_key:
        headers[config.get("auth_header", "Authorization") or "Authorization"] = f"{config.get('auth_prefix', 'Bearer')} {api_key}".strip()
    started = time.perf_counter()
    try:
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
        data = response.json()
        detail = _dig(data, config.get("details_path", ""))
        mapping = config.get("field_mapping", {})
        description = _dig(detail, mapping.get("description", "description")) if isinstance(detail, dict) else None
        if description:
            job = {**job, "description": str(description), "unknown_fields": [x for x in job.get("unknown_fields", []) if x != "description"]}
        log_call("get_job_details", config.get("source_name", "用户岗位 API"), started, retry_count=0)
    except (requests.RequestException, ValueError):
        log_call("get_job_details", config.get("source_name", "用户岗位 API"), started, error="detail_unavailable")
    return job
#获取单个职位详情

def test_search_connection(config: dict[str, Any]) -> tuple[bool, str]:
    try:
        results = search_jobs({"queries": ["连接测试"]}, config, limit=1)
        return True, f"连接成功，接口返回 {len(results)} 条真实网页搜索结果。"
    except ServiceError as exc:
        return False, str(exc)
#测试连接 

def parse_salary_monthly(salary: str | None) -> tuple[float | None, float | None]:
    """Parse explicit salary into monthly RMB; unknown and negotiable amounts remain unknown."""
    if not salary:
        return None, None
    text = salary.replace(",", "").replace(" ", "").casefold()
    if any(token in text for token in ("面议", "可议", "可谈")):
        return None, None
    number = r"(\d+(?:\.\d+)?)"
    pattern = re.compile(
        number + r"(k|千|万|元)?[-~至到]" + number + r"(k|千|万|元)(?:(/|每)?(月|年)|月薪|年薪)?",
        re.I,
    )
    match = pattern.search(text)
    if match:
        low, high = float(match.group(1)), float(match.group(3))
        low_unit = (match.group(2) or match.group(4)).casefold()
        high_unit = match.group(4).casefold()
        period = (match.group(6) or ("年" if "年薪" in match.group(0) else "月" if "月薪" in match.group(0) else "")).casefold()
        factors = {"k": 1000.0, "千": 1000.0, "万": 10000.0, "元": 1.0}
        annual = bool(re.search(r"/年|每年|年薪|年包", text))
        monthly = bool(re.search(r"/月|每月|月薪", text))
        if high_unit == "万" and not annual and not monthly:
            return None, None
        divisor = 12.0 if annual else 1.0
        return low * factors[low_unit] / divisor, high * factors[high_unit] / divisor

    single_k = re.fullmatch(number + r"(k|千)(?:元)?(?:/月|每月|月薪)?", text, re.I)
    if single_k:
        value = float(single_k.group(1)) * 1000
        return value, value
    single_yuan = re.fullmatch(number + r"元(?:/月|每月|月薪)", text)
    if single_yuan:
        value = float(single_yuan.group(1))
        return value, value
    return None, None
#换算薪资
