"""Live, session-only visualization of real LangGraph execution events."""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime
from typing import Any, Callable

import streamlit as st

from .langgraph_api import LangGraphAPIError, create_thread, inspect_graph


NODE_LABELS = {
    "__start__": "开始",
    "build_profile": "AI 用户画像",
    "confirm_profile": "用户确认画像",
    "job_search_agent": "AI 搜索规划",
    "search_jobs_tool": "岗位搜索工具",
    "get_job_details": "读取岗位详情",
    "normalize_jobs": "标准化与去重",
    "extract_job_fields": "提取岗位字段",
    "filter_hard_constraints": "硬性条件筛选",
    "analyze_job_requirements": "分析岗位要求",
    "analyze_uncertain_jobs": "分析待核实岗位",
    "match_jobs": "AI 人岗匹配",
    "rank_and_aggregate": "排序与统计",
    "career_plan": "AI 职业建议",
    "__end__": "结束",
}


def _json_safe(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _redact(value: Any, secrets: list[str]) -> Any:
    """Mask credentials before anything is kept in Streamlit session state."""
    value = _json_safe(value)
    if isinstance(value, dict):
        return {key: _redact(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", value)
        value = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", value)
    return value


def _trace_value(value: Any, *, depth: int = 0) -> Any:
    """Keep the live UI payload small and avoid sending full personal/job text repeatedly."""
    value = _json_safe(value)
    if isinstance(value, str):
        if len(value) > 1200:
            return value[:1200] + f"… [已截短，原文 {len(value)} 字符]"
        return value
    if depth >= 5:
        return "[内容层级较深，已省略]"
    if isinstance(value, dict):
        result = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 40:
                result["_more_fields"] = f"另有 {len(value) - 40} 个字段已省略"
                break
            if key in {"resume_text", "full_resume_text"}:
                text = str(item or "")
                result[key] = f"[简历原文已隐藏，共 {len(text)} 字符]"
            else:
                result[key] = _trace_value(item, depth=depth + 1)
        return result
    if isinstance(value, list):
        preview = [_trace_value(item, depth=depth + 1) for item in value[:8]]
        if len(value) > 8:
            preview.append(f"… 另有 {len(value) - 8} 项已省略")
        return preview
    return value


def new_workflow_trace(graph: Any) -> dict[str, Any]:
    """Capture topology from the compiled graph; no edges are manually invented."""
    topology = graph.get_graph()
    return {
        "nodes": [str(node_id) for node_id in topology.nodes],
        "edges": [
            {
                "source": str(edge.source),
                "target": str(edge.target),
                "conditional": bool(edge.conditional),
                "label": str(edge.data) if edge.data is not None else "",
            }
            for edge in topology.edges
        ],
        "events": [],
        "node_status": {},
        "active_node": None,
        "status": "running",
        "run_id": uuid.uuid4().hex,
        "started_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "error": None,
    }


def new_api_workflow_trace(client: Any, graph_id: str) -> dict[str, Any]:
    """Build the display topology from the graph served by the LangGraph API."""
    topology = inspect_graph(client, graph_id)
    raw_nodes = topology.get("nodes", [])
    raw_edges = topology.get("edges", [])
    nodes = [
        str(node.get("id") or node.get("name") or node.get("data", {}).get("name") or "")
        if isinstance(node, dict) else str(node)
        for node in raw_nodes
    ]
    edges = []
    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        edge_data = edge.get("data")
        edges.append({
            "source": str(edge.get("source", "")),
            "target": str(edge.get("target", "")),
            "conditional": bool(edge.get("conditional") or edge.get("is_conditional")),
            "label": str(edge_data) if isinstance(edge_data, str) else "",
        })
    return {
        "nodes": [node for node in nodes if node],
        "edges": edges,
        "events": [],
        "node_status": {},
        "active_node": None,
        "status": "running",
        "run_id": uuid.uuid4().hex,
        "started_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "error": None,
        "api_run_id": None,
    }


def _debug_event_data(data: Any) -> dict[str, Any]:
    """Normalize v1/v2 LangGraph API debug event payload shapes."""
    if not isinstance(data, dict):
        return {}
    current = data
    if current.get("type") == "debug" and isinstance(current.get("data"), dict):
        current = current["data"]
    if current.get("type") in {"task", "task_result", "checkpoint"}:
        return current
    nested = current.get("payload")
    if isinstance(nested, dict) and current.get("type") in {"task", "task_result"}:
        return current
    nested_data = current.get("data")
    if isinstance(nested_data, dict):
        if nested_data.get("type") in {"task", "task_result", "checkpoint"}:
            return nested_data
    return current


def run_api_graph_with_trace(
    client: Any,
    graph_id: str,
    thread_id: str,
    graph_input: Any = None,
    *,
    command: dict[str, Any] | None = None,
    trace: dict[str, Any] | None = None,
    reset: bool = False,
    secrets: list[str] | None = None,
    on_update: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create/continue an API-backed thread and record its real debug events."""
    if reset or trace is None:
        trace = new_api_workflow_trace(client, graph_id)
    else:
        trace["status"] = "running"
        trace["error"] = None
    trace["thread_id"] = thread_id
    secret_values = [secret for secret in (secrets or []) if secret]
    active_events: dict[str, dict[str, Any]] = {}
    starts: dict[str, float] = {}

    def update_ui() -> None:
        if on_update:
            on_update(trace)

    update_ui()
    try:
        if reset:
            create_thread(client, thread_id, graph_id)
        stream = client.runs.stream(
            thread_id=thread_id,
            assistant_id=graph_id,
            input=graph_input,
            command=command,
            stream_mode=["debug"],
            on_disconnect="continue",
            version="v1",
        )
        for part in stream:
            event_name = getattr(part, "event", None)
            data = getattr(part, "data", {})
            if event_name == "metadata" and isinstance(data, dict):
                trace["api_run_id"] = data.get("run_id")
                update_ui()
                continue
            if event_name == "error":
                detail = (data.get("message") or data.get("detail") or data.get("error") or data) if isinstance(data, dict) else data
                trace["error"] = _redact(str(detail), secret_values)
                trace["status"] = "error"
                update_ui()
                continue
            if event_name != "debug":
                if event_name == "end" and isinstance(data, dict) and data.get("status") not in {None, "success"}:
                    detail = data.get("message") or data.get("detail") or data.get("error")
                    if detail and str(detail).lower() != "error":
                        trace["error"] = _redact(str(detail), secret_values)
                    elif not trace.get("error"):
                        trace["error"] = "LangGraph 运行失败，请查看失败节点的错误信息。"
                    trace["status"] = "error"
                    update_ui()
                continue

            debug = _debug_event_data(data)
            event_type = debug.get("type")
            payload = debug.get("payload") or {}
            if event_type not in {"task", "task_result"}:
                continue
            node = str(payload.get("name") or "")
            task_id = str(payload.get("id") or f"{node}-{len(trace['events'])}")
            if event_type == "task":
                attempt = 1 + sum(event.get("node") == node for event in trace["events"])
                record = {
                    "task_id": task_id,
                    "node": node,
                    "attempt": attempt,
                    "status": "running",
                    "input": _trace_value(_redact(payload.get("input", {}), secret_values)),
                    "output": None,
                    "error": None,
                    "elapsed_ms": None,
                }
                trace["events"].append(record)
                active_events[task_id] = record
                starts[task_id] = time.perf_counter()
                trace["active_node"] = node
                trace["node_status"][node] = "running"
                update_ui()
            else:
                record = active_events.get(task_id)
                if record is None:
                    record = {
                        "task_id": task_id,
                        "node": node,
                        "attempt": 1 + sum(event.get("node") == node for event in trace["events"]),
                        "input": {},
                        "output": None,
                    }
                    trace["events"].append(record)
                error = payload.get("error")
                record["output"] = _trace_value(_redact(payload.get("result", {}), secret_values))
                record["error"] = _redact(str(error), secret_values) if error else None
                record["elapsed_ms"] = round((time.perf_counter() - starts.get(task_id, time.perf_counter())) * 1000)
                interrupted = bool(payload.get("interrupts"))
                record["status"] = "failed" if error else ("等待确认" if interrupted else "完成")
                trace["active_node"] = None
                trace["node_status"][node] = "failed" if error else ("waiting" if interrupted else "completed")
                if interrupted:
                    trace["status"] = "waiting_confirmation"
                update_ui()

        snapshot = client.threads.get_state(thread_id)
        values = snapshot.get("values", {}) if isinstance(snapshot, dict) else {}
        if isinstance(values, list):
            values = values[-1] if values else {}
        if not isinstance(values, dict):
            values = {}
        next_nodes = snapshot.get("next", []) if isinstance(snapshot, dict) else []
        interrupts = snapshot.get("interrupts", []) if isinstance(snapshot, dict) else []
        if trace.get("status") == "error":
            for task in snapshot.get("tasks", []) if isinstance(snapshot, dict) else []:
                if isinstance(task, dict) and task.get("error"):
                    trace["error"] = _redact(str(task["error"]), secret_values)
                    break
        elif interrupts or "confirm_profile" in next_nodes:
            trace["status"] = "waiting_confirmation"
        elif next_nodes:
            trace["status"] = "running"
        else:
            trace["status"] = "complete"
        trace["active_node"] = None
        update_ui()
        if trace.get("status") == "error":
            raise LangGraphAPIError(trace.get("error") or "LangGraph API 运行失败。")
        return dict(values), trace
    except Exception as exc:
        trace["status"] = "error"
        trace["active_node"] = None
        trace["error"] = _redact(str(exc), secret_values)
        if trace.get("events"):
            last_event = trace["events"][-1]
            if last_event.get("status") == "running":
                last_event["status"] = "failed"
                last_event["error"] = trace["error"]
                trace["node_status"][last_event["node"]] = "failed"
        update_ui()
        raise


def _dot_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _graphviz_dot(trace: dict[str, Any], selected_node: str | None = None) -> str:
    palette = {
        "completed": ("#e6f5ee", "#25845b", "#1e513b"),
        "running": ("#eef0ff", "#5369e8", "#26377b"),
        "waiting": ("#fff7e8", "#d89c22", "#7c5a14"),
        "failed": ("#fff0ef", "#c74b43", "#7c2520"),
        "idle": ("#ffffff", "#cbd2df", "#687387"),
    }
    dot = [
        "digraph LangGraph {",
        'graph [rankdir=TB, bgcolor="transparent", pad="0.25", nodesep="0.28", ranksep="0.42", splines=ortho];',
        'node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11, margin="0.18,0.12", penwidth=1.3];',
        'edge [color="#aab3c2", arrowsize=0.7, penwidth=1.2, fontname="Arial", fontsize=9, fontcolor="#687387"];',
    ]
    for node_id in trace.get("nodes", []):
        status = trace.get("node_status", {}).get(node_id, "idle")
        if node_id == trace.get("active_node"):
            status = "running"
        if status == "idle" and node_id == "confirm_profile" and trace.get("status") == "waiting_confirmation":
            status = "waiting"
        fill, stroke, font = palette.get(status, palette["idle"])
        if node_id == selected_node:
            stroke = "#5369e8"
        attempts = sum(event.get("node") == node_id for event in trace.get("events", []))
        label = NODE_LABELS.get(node_id, node_id)
        if attempts > 1:
            label += f"  ×{attempts}"
        dot.append(
            f"{_dot_quote(node_id)} [label={_dot_quote(label)}, fillcolor={_dot_quote(fill)}, "
            f"color={_dot_quote(stroke)}, fontcolor={_dot_quote(font)}];"
        )
    for edge in trace.get("edges", []):
        attrs = []
        if edge.get("conditional"):
            attrs.append('style="dashed"')
        if edge.get("label"):
            attrs.append(f"label={_dot_quote(edge['label'])}")
        suffix = f" [{', '.join(attrs)}]" if attrs else ""
        dot.append(f"{_dot_quote(edge['source'])} -> {_dot_quote(edge['target'])}{suffix};")
    dot.append("}")
    return "\n".join(dot)


def render_workflow_log(trace: dict[str, Any] | None) -> None:
    if not trace:
        st.info("\u8fd8\u6ca1\u6709\u53ef\u67e5\u770b\u7684 LangGraph \u8fd0\u884c\u8bb0\u5f55\u3002\u8bf7\u5148\u5728\u6c42\u804c\u753b\u50cf\u9875\u751f\u6210\u5e76\u786e\u8ba4\u753b\u50cf\u3002")
        return
    st.subheader("LangGraph \u672c\u6b21\u8fd0\u884c\u6d41\u7a0b")
    status_text = {
        "running": "\u672c\u6b21\u6267\u884c\u4ecd\u5728\u8fd0\u884c\uff0c\u8282\u70b9\u72b6\u6001\u6765\u81ea\u771f\u5b9e LangGraph \u6267\u884c\u4e8b\u4ef6\u3002",
        "waiting_confirmation": "\u6d41\u7a0b\u5df2\u6682\u505c\uff0c\u7b49\u5f85\u4f60\u786e\u8ba4\u753b\u50cf\u3002",
        "complete": "\u672c\u6b21 LangGraph \u6d41\u7a0b\u5df2\u5b8c\u6210\u3002",
        "error": "\u672c\u6b21\u6d41\u7a0b\u53d1\u751f\u9519\u8bef\uff1b\u9519\u8bef\u4fe1\u606f\u5df2\u8131\u654f\u3002",
    }.get(trace.get("status"), "\u6d41\u7a0b\u72b6\u6001\u672a\u77e5\u3002")
    st.caption(status_text)
    st.caption("\u84dd\u7d2b\u8272\uff1a\u6267\u884c\u4e2d \u00b7 \u7eff\u8272\uff1a\u5df2\u5b8c\u6210 \u00b7 \u9ec4\u8272\uff1a\u7b49\u5f85\u786e\u8ba4 \u00b7 \u7ea2\u8272\uff1a\u5931\u8d25 \u00b7 \u7070\u8272\uff1a\u672a\u8fd0\u884c \u00b7 \u865a\u7ebf\uff1a\u6761\u4ef6\u5206\u652f")
    if trace.get("error"):
        st.error(trace["error"])

    events = trace.get("events", [])
    graph_column, detail_column = st.columns([1.25, 1], gap="large")
    selected_event = None
    selected_index = None
    if events:
        event_labels = [
            f"{index + 1}. {NODE_LABELS.get(event.get('node', ''), event.get('node', 'Unknown node'))} · {event.get('status', 'running')}"
            for index, event in enumerate(events)
        ]
        selection_key = f"workflow_log_selected_event_{trace.get('run_id', 'current')}"
        selectbox_args = {}
        if selection_key in st.session_state:
            previous = st.session_state[selection_key]
            if not isinstance(previous, int) or isinstance(previous, bool) or previous < 0 or previous >= len(events):
                del st.session_state[selection_key]
                selectbox_args["index"] = len(events) - 1
        else:
            selectbox_args["index"] = len(events) - 1
        with detail_column:
            selected_index = st.selectbox(
                "\u9009\u62e9\u8282\u70b9\u6267\u884c\u8bb0\u5f55",
                options=list(range(len(events))),
                format_func=lambda index: event_labels[index],
                key=selection_key,
                help="\u9009\u4e2d\u540e\uff0c\u4e0b\u65b9\u4f1a\u9501\u5b9a\u5c55\u793a\u8fd9\u4e00\u6b21\u6267\u884c\u7684\u8282\u70b9\u8f93\u5165\u3001\u8f93\u51fa\u548c\u8017\u65f6\u3002\u91cd\u590d\u8c03\u7528\u7684\u8282\u70b9\u4f1a\u5206\u522b\u5217\u51fa\u3002",
                **selectbox_args,
            )
        selected_event = events[selected_index]

    with graph_column:
        st.markdown("**\u771f\u5b9e LangGraph \u8282\u70b9\u56fe**")
        st.caption("\u8282\u70b9\u548c\u8fde\u7ebf\u76f4\u63a5\u53d6\u81ea\u672c\u6b21\u8fd0\u884c\u7684\u7f16\u8bd1\u56fe\uff0c\u5305\u542b demo \u91cc\u58f0\u660e\u7684\u6761\u4ef6\u5206\u652f\u3002")
        st.graphviz_chart(
            _graphviz_dot(trace),
            width="stretch",
            height=760,
            alt="\u57fa\u4e8e\u5b9e\u9645\u7f16\u8bd1\u540e LangGraph \u8282\u70b9\u548c\u6761\u4ef6\u5206\u652f\u7684\u6d41\u7a0b\u56fe",
        )

    with detail_column:
        st.markdown("**\u5bf9\u5e94\u6267\u884c\u8bb0\u5f55**")
        if selected_event is None:
            st.info("\u8fd8\u6ca1\u6709\u8282\u70b9\u6267\u884c\u8bb0\u5f55\u3002")
        else:
            node_id = selected_event.get("node", "")
            node_title = NODE_LABELS.get(node_id, node_id or "Unknown node")
            st.markdown(f"### {node_title}")
            duration = selected_event.get("elapsed_ms")
            st.caption(
                f"\u8bb0\u5f55 {selected_index + 1} \u00b7 \u4efb\u52a1 ID: `{selected_event.get('task_id', 'n/a')}` \u00b7 "
                f"\u8282\u70b9 ID: `{node_id}` \u00b7 \u7b2c {selected_event.get('attempt', 1)} \u6b21 \u00b7 "
                f"{selected_event.get('status', 'running')}" + (f" \u00b7 {duration} ms" if duration is not None else "")
            )
            st.markdown("**\u8282\u70b9\u5b9e\u9645\u8f93\u5165**")
            st.json(selected_event.get("input", {}))
            if selected_index > 0:
                previous_input = events[selected_index - 1].get("input", {})
                selected_input = selected_event.get("input", {})
                changed_keys = {
                    key: selected_input.get(key)
                    for key in set(previous_input) | set(selected_input)
                    if previous_input.get(key) != selected_input.get(key)
                }
                with st.expander("\u672c\u6b21\u8f93\u5165\u4e0e\u4e0a\u4e00\u4e2a\u8282\u70b9\u8f93\u5165\u7684\u53d8\u5316", expanded=True):
                    if changed_keys:
                        st.json(changed_keys)
                    else:
                        st.caption("\u8fd9\u6b21\u8c03\u7528\u7684\u72b6\u6001\u8f93\u5165\u4e0e\u4e0a\u4e00\u4e2a\u8282\u70b9\u76f8\u540c\uff1b\u4e0a\u65b9\u663e\u793a\u7684\u4ecd\u662f\u5f53\u524d\u6240\u9009\u8282\u70b9\u7684\u539f\u59cb\u8f93\u5165\u3002")
            if selected_event.get("output") is not None:
                st.markdown("**\u8282\u70b9\u5b9e\u9645\u8f93\u51fa**")
                st.json(selected_event["output"])
            if selected_event.get("error"):
                st.error(selected_event["error"])
    started_at = trace.get("started_at") or "\u672a\u77e5"
    st.caption(f"\u672c\u6b21\u8bb0\u5f55 {len(events)} \u6b21\u8282\u70b9\u6267\u884c \u00b7 \u5f00\u59cb\u65f6\u95f4\uff1a{started_at}")


    if trace.get("thread_id"):
        st.caption(f"Studio Thread ID: `{trace['thread_id']}`")
    if trace.get("api_run_id"):
        st.caption(f"LangGraph Run ID: `{trace['api_run_id']}`")


def run_graph_with_trace(
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    *,
    trace: dict[str, Any] | None = None,
    reset: bool = False,
    secrets: list[str] | None = None,
    on_update: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the original graph unchanged while observing LangGraph debug events."""
    if reset or trace is None:
        trace = new_workflow_trace(graph)
    else:
        trace["status"] = "running"
        trace["error"] = None
    secret_values = [secret for secret in (secrets or []) if secret]
    active_events: dict[str, dict[str, Any]] = {}
    starts: dict[str, float] = {}

    def update_ui() -> None:
        if on_update:
            on_update(trace)

    update_ui()
    try:
        for item in graph.stream(graph_input, config=config, stream_mode="debug"):
            event_type = item.get("type")
            payload = item.get("payload") or {}
            node = str(payload.get("name") or "")
            task_id = str(payload.get("id") or f"{node}-{len(trace['events'])}")
            if event_type == "task":
                attempt = 1 + sum(event.get("node") == node for event in trace["events"])
                record = {
                    "task_id": task_id,
                    "node": node,
                    "attempt": attempt,
                    "status": "running",
                    "input": _trace_value(_redact(payload.get("input", {}), secret_values)),
                    "output": None,
                    "error": None,
                    "elapsed_ms": None,
                }
                trace["events"].append(record)
                active_events[task_id] = record
                starts[task_id] = time.perf_counter()
                trace["active_node"] = node
                trace["node_status"][node] = "running"
                update_ui()
            elif event_type == "task_result":
                record = active_events.get(task_id)
                if record is None:
                    record = {
                        "node": node, "attempt": 1 + sum(event.get("node") == node for event in trace["events"]),
                        "input": {}, "output": None,
                    }
                    trace["events"].append(record)
                error = payload.get("error")
                record["output"] = _trace_value(_redact(payload.get("result", {}), secret_values))
                record["error"] = _redact(str(error), secret_values) if error else None
                record["elapsed_ms"] = round((time.perf_counter() - starts.get(task_id, time.perf_counter())) * 1000)
                interrupted = bool(payload.get("interrupts"))
                record["status"] = "failed" if error else ("等待确认" if interrupted else "完成")
                trace["active_node"] = None
                trace["node_status"][node] = "failed" if error else ("waiting" if interrupted else "completed")
                if interrupted:
                    trace["status"] = "waiting_confirmation"
                update_ui()
    except Exception as exc:
        trace["status"] = "error"
        trace["active_node"] = None
        trace["error"] = _redact(str(exc), secret_values)
        if trace.get("events"):
            last_event = trace["events"][-1]
            if last_event.get("status") == "running":
                last_event["status"] = "failed"
                last_event["error"] = trace["error"]
                trace["node_status"][last_event["node"]] = "failed"
        update_ui()
        raise

    snapshot = graph.get_state(config)
    if snapshot.next:
        if "confirm_profile" in snapshot.next:
            trace["status"] = "waiting_confirmation"
        else:
            trace["status"] = "running"
    else:
        trace["status"] = "complete"
    trace["active_node"] = None
    update_ui()
    return dict(snapshot.values), trace
