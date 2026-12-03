"""LangGraph Studio entrypoint. Credentials are read from the ignored local .env file."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from job_assistant.services import ServiceError, build_chat_model
from job_assistant.workflow import build_workflow


def _json_object(name: str, default: str = "{}") -> dict[str, Any]:
    raw = os.getenv(name, default).strip() or default
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ServiceError(f"{name} 必须是有效 JSON：{exc.msg}") from exc
    if not isinstance(value, dict):
        raise ServiceError(f"{name} 必须是 JSON 对象。")
    return value


def _model_config() -> dict[str, str]:
    return {
        "provider": os.getenv("MODEL_PROVIDER", "").strip(),
        "model": os.getenv("MODEL_NAME", "").strip(),
        "base_url": os.getenv("MODEL_BASE_URL", "").strip(),
        "api_key": os.getenv("MODEL_API_KEY", "").strip(),
        "protocol": os.getenv("MODEL_API_PROTOCOL", "自动识别").strip() or "自动识别",
    }


def _search_config() -> dict[str, Any]:
    service_type = os.getenv("JOB_SEARCH_TYPE", "firecrawl").strip().casefold() or "firecrawl"
    default_urls = {
        "firecrawl": "https://api.firecrawl.dev/v2/search",
        "tavily": "https://api.tavily.com/search",
    }
    api_url = os.getenv("JOB_SEARCH_API_URL", "").strip() or default_urls.get(service_type, "")
    field_mapping = _json_object("JOB_SEARCH_FIELD_MAPPING_JSON", "{}")
    return {
        "type": service_type,
        "api_url": api_url,
        "api_key": os.getenv("JOB_SEARCH_API_KEY", "").strip(),
        "method": os.getenv("JOB_SEARCH_METHOD", "POST").strip().upper() or "POST",
        "auth_header": os.getenv("JOB_SEARCH_AUTH_HEADER", "Authorization").strip() or "Authorization",
        "auth_prefix": os.getenv("JOB_SEARCH_AUTH_PREFIX", "Bearer").strip(),
        "results_path": os.getenv("JOB_SEARCH_RESULTS_PATH", "jobs").strip() or "jobs",
        "details_url_template": os.getenv("JOB_SEARCH_DETAILS_URL_TEMPLATE", "").strip(),
        "details_path": os.getenv("JOB_SEARCH_DETAILS_PATH", "").strip(),
        "field_mapping": field_mapping,
        "source_name": os.getenv("JOB_SEARCH_SOURCE_NAME", "").strip() or service_type,
    }


# Studio requires a stable graph object. Per-run resume, answers, constraints and preferences
# arrive through WorkflowState; model and search credentials stay outside that state.
graph = build_workflow(
    build_chat_model(_model_config()),
    _search_config(),
    use_in_memory_checkpointer=False,
)
