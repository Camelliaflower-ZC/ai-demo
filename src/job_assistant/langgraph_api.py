"""Client helpers for routing Streamlit runs through the local LangGraph API."""
from __future__ import annotations

from typing import Any

from langgraph_sdk import get_sync_client


DEFAULT_API_URL = "http://127.0.0.1:2024"
GRAPH_ID = "job_assistant"


class LangGraphAPIError(RuntimeError):
    """Raised when the local LangGraph API cannot serve the configured graph."""


def create_langgraph_client(api_url: str = DEFAULT_API_URL, *, timeout: float | None = None):
    url = str(api_url or DEFAULT_API_URL).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise LangGraphAPIError("LangGraph API 地址必须以 http:// 或 https:// 开头。")
    # This local API should not inherit a model/search/LangSmith key from the shell.
    # Let the SDK's longer streaming timeout accommodate model calls within a node.
    return get_sync_client(url=url, api_key=None, timeout=timeout)


def inspect_graph(client: Any, graph_id: str = GRAPH_ID) -> dict[str, Any]:
    try:
        return client.assistants.get_graph(graph_id)
    except Exception as exc:
        raise LangGraphAPIError(
            f"无法从 LangGraph API 读取图 `{graph_id}`。请确认服务正在运行，且它已加载 langgraph.json 中的图配置。详情：{exc}"
        ) from exc


def create_thread(client: Any, thread_id: str, graph_id: str = GRAPH_ID) -> dict[str, Any]:
    try:
        return client.threads.create(
            thread_id=thread_id,
            graph_id=graph_id,
            metadata={"source": "streamlit-demo"},
        )
    except Exception as exc:
        raise LangGraphAPIError(f"创建 LangGraph API 运行线程失败：{exc}") from exc
