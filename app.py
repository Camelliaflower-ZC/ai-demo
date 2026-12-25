from __future__ import annotations

import json
import logging
import sys
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from job_assistant.services import ServiceError, build_chat_model, call_events_since, extract_resume_text, log_call, test_search_connection
from job_assistant.runtime_credentials import RuntimeSettingsError, load_runtime_settings, save_runtime_settings
from job_assistant.langgraph_api import DEFAULT_API_URL, GRAPH_ID, create_langgraph_client, inspect_graph
from job_assistant.workflow import confirm_uncertain_job_for_matching
from job_assistant.workflow_trace import NODE_LABELS, render_workflow_log, run_api_graph_with_trace

st.set_page_config(page_title="求职助手", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

logging.basicConfig(level=logging.INFO, format="%(message)s")

st.markdown("""
<style>
:root { --app-ink:#202738; --app-muted:#687387; --app-border:#e6eaf1; --app-bg:#f5f7fb; --app-paper:#fff; --app-accent:#5369e8; --app-soft:#eef0ff; }
html, body, [class*="css"] { font-family:'DM Sans','Noto Sans SC',sans-serif; color:var(--app-ink); }
.stApp { background:var(--app-bg); }
[data-testid="stSidebar"] { background:var(--app-paper); border-right:1px solid var(--app-border); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.1rem; }
.brand { display:flex; align-items:center; gap:10px; padding:8px 8px 24px; font-size:16px; font-weight:600; }
.brand-mark { width:31px; height:31px; display:grid; place-items:center; color:#fff; border-radius:10px; background:var(--app-accent); }
.nav-caption { color:var(--app-muted); font-size:11px; letter-spacing:.08em; padding:0 9px 8px; }
.page-head { margin:0 0 24px; }
.page-head h1 { font-size:27px; line-height:1.3; font-weight:600; margin:0 0 5px; letter-spacing:-.02em; color:var(--app-ink); }
.page-head p { margin:0; color:var(--app-muted); font-size:14px; }
.surface { background:var(--app-paper); border:1px solid var(--app-border); border-radius:12px; padding:20px; }
.soft-surface { background:#f8f9fc; border:1px solid var(--app-border); border-radius:10px; padding:16px; }
.eyebrow { color:var(--app-muted); font-size:11px; letter-spacing:.07em; text-transform:uppercase; }
.notice { background:var(--app-soft); color:#343f95; border-radius:9px; padding:12px 14px; font-size:13px; }
.muted { color:var(--app-muted); font-size:12px; }
.stButton > button[kind="primary"] { background:var(--app-accent); border:0; border-radius:8px; min-height:41px; font-weight:500; }
.stButton > button { border-radius:8px; }
[data-testid="stMetric"] { background:var(--app-paper); border:1px solid var(--app-border); border-radius:10px; padding:14px 16px; }
[data-testid="stExpander"] { background:var(--app-paper); border:1px solid var(--app-border); border-radius:10px; }
hr { border-color:var(--app-border); }
@media (max-width: 760px) { .page-head h1 { font-size:23px; } }
</style>
""", unsafe_allow_html=True)


def init_state():
    defaults = {
        "page": "求职画像", "model_test": None, "search_test": None, "pending_profile": None,
        "workflow": None, "thread_id": str(uuid.uuid4()), "result": None, "call_log": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    # Keep configuration outside widget-owned keys. Streamlit removes widget
    # state when its page is not rendered, but these session keys survive navigation.
    setting_defaults = {
        "cfg_provider": "", "cfg_model": "", "cfg_base_url": "", "cfg_model_key": "", "cfg_model_protocol": "自动识别",
        "cfg_search_type": "Firecrawl", "cfg_search_url": "", "cfg_search_key": "",
        "cfg_firecrawl_key": st.session_state.get("saved_cfg_search_key", st.session_state.get("cfg_search_key", "")),
        "cfg_tavily_key": "", "cfg_custom_search_key": "",
        "cfg_search_method": "POST", "cfg_auth_header": "Authorization", "cfg_auth_prefix": "Bearer",
        "cfg_langgraph_api_url": DEFAULT_API_URL,
        "cfg_results_path": "jobs", "cfg_details_url": "", "cfg_details_path": "",
        "cfg_source_name": "",
        "cfg_field_mapping": '{"id":"id","title":"title","company":"company","city":"city","salary":"salary","description":"description","work_type":"work_type","posted_at":"posted_at","url":"url"}',
    }
    for key, value in setting_defaults.items():
        saved_key = f"saved_{key}"
        if saved_key not in st.session_state:
            st.session_state[saved_key] = st.session_state.get(key, value)


MODEL_SETTING_KEYS = (
    "cfg_provider", "cfg_model", "cfg_base_url", "cfg_model_protocol", "cfg_model_key",
)
SEARCH_SETTING_KEYS = (
    "cfg_search_type", "cfg_search_url", "cfg_firecrawl_key", "cfg_tavily_key",
    "cfg_custom_search_key", "cfg_search_method", "cfg_auth_header", "cfg_auth_prefix",
    "cfg_results_path", "cfg_details_url", "cfg_details_path", "cfg_source_name", "cfg_field_mapping",
)
LANGGRAPH_SETTING_KEYS = ("cfg_langgraph_api_url",)


def save_api_settings(group: str):
    keys = MODEL_SETTING_KEYS if group == "model" else (LANGGRAPH_SETTING_KEYS if group == "langgraph" else SEARCH_SETTING_KEYS)
    for key in keys:
        if key in st.session_state:
            st.session_state[f"saved_{key}"] = st.session_state[key]
    if group in {"model", "search"}:
        settings = load_runtime_settings(required=False)
        settings["model"] = get_model_config()
        settings["search"] = get_search_config()
        save_runtime_settings(settings)


def api_setting(key: str, default: str = "") -> str:
    return str(st.session_state.get(f"saved_{key}", st.session_state.get(key, default)))


def get_model_config() -> dict[str, str]:
    return {"provider": api_setting("cfg_provider").strip(),
            "model": api_setting("cfg_model").strip(),
            "base_url": api_setting("cfg_base_url").strip(),
            "protocol": api_setting("cfg_model_protocol", "自动识别").strip(),
            "api_key": api_setting("cfg_model_key").strip()}


def get_search_config() -> dict:
    service_type = api_setting("cfg_search_type", "Firecrawl").strip()
    is_firecrawl = service_type.casefold() == "firecrawl"
    is_tavily = service_type.casefold() == "tavily"
    raw_mapping = api_setting("cfg_field_mapping")
    try:
        mapping = json.loads(raw_mapping) if raw_mapping.strip() else {}
        if not isinstance(mapping, dict):
            mapping = {}
    except json.JSONDecodeError:
        mapping = {}
    default_source = "Firecrawl 网页搜索" if is_firecrawl else ("Tavily 网页搜索" if is_tavily else "用户配置的岗位 API")
    configured_source = api_setting("cfg_source_name").strip()
    if configured_source in {"Firecrawl 网页搜索", "Firecrawl Web Search", "Tavily 网页搜索"}:
        configured_source = ""
    return {"type": "firecrawl" if is_firecrawl else ("tavily" if is_tavily else "custom"),
            "api_url": "https://api.firecrawl.dev/v2/search" if is_firecrawl else ("https://api.tavily.com/search" if is_tavily else api_setting("cfg_search_url").strip()),
            "api_key": api_setting("cfg_firecrawl_key" if is_firecrawl else ("cfg_tavily_key" if is_tavily else "cfg_custom_search_key")).strip(),
            "method": api_setting("cfg_search_method", "POST"),
            "auth_header": api_setting("cfg_auth_header", "Authorization"),
            "auth_prefix": api_setting("cfg_auth_prefix", "Bearer"),
            "results_path": api_setting("cfg_results_path", "jobs").strip() or "jobs",
            "details_url_template": api_setting("cfg_details_url").strip(),
            "details_path": api_setting("cfg_details_path").strip(),
            "field_mapping": mapping,
            "source_name": configured_source or default_source}
#（86-130）保存api与读取

def missing_setup() -> list[str]:
    missing = []
    model = get_model_config()
    search = get_search_config()
    if not api_setting("cfg_langgraph_api_url", DEFAULT_API_URL).strip():
        missing.append("LangGraph API 地址")
    if not model["provider"]:
        missing.append("模型供应商")
    if not model["model"]:
        missing.append("模型名称")
    if not model["api_key"]:
        missing.append("模型 API Key")
    if not search["api_url"]:
        missing.append("岗位搜索 API URL")
    if search["type"] in {"firecrawl", "tavily"} and not search["api_key"]:
        missing.append(f"{search['type'].capitalize()} API Key")
    try:
        load_runtime_settings()
    except RuntimeSettingsError:
        missing.append("保存模型与岗位搜索设置")
    return missing


def page_heading(title: str, subtitle: str):
    st.markdown(f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card_section(title: str, step: str | None = None):
    st.markdown(f"**{title}**" + (f"　<span class='muted'>{step}</span>" if step else ""), unsafe_allow_html=True)


def show_workflow_trace(trace):
    st.session_state.workflow_trace = trace


def open_workflow_log(from_page: str):
    st.session_state.workflow_log_return_page = from_page
    st.session_state["_next_page"] = "LangGraph \u65e5\u5fd7"
    st.rerun()


PROFILE_DEFAULTS = {
    "role": "", "cities": "", "min_salary": 0.0, "work_type": "不限",
    "education": "不限", "experience": 0, "industries": "", "skills": "", "extras": "",
}


def save_profile_field(field: str):
    st.session_state[f"saved_profile_{field}"] = st.session_state[f"profile_{field}"]


def save_profile_upload():
    upload = st.session_state.get(f"profile_upload_{st.session_state.get('profile_upload_generation', 0)}")
    st.session_state["saved_profile_upload"] = (
        {"name": upload.name, "data": upload.getvalue()} if upload else None
    )


def clear_profile_upload():
    st.session_state["saved_profile_upload"] = None
    st.session_state["profile_upload_generation"] = st.session_state.get("profile_upload_generation", 0) + 1


def profile_page():
    page_heading("创建你的求职画像", "上传简历并设置目标，AI 会基于真实岗位信息为你分析匹配度。")
    if st.session_state.get("workflow_trace") and st.button("查看本次运行日志", icon=":material/account_tree:", key="open_log_from_profile"):
        open_workflow_log("求职画像")
    left, right = st.columns([1.65, .85], gap="medium")
    with left:
        with st.container(border=True):
            card_section("简历", "第 1 步，共 2 步")
            upload_key = f"profile_upload_{st.session_state.get('profile_upload_generation', 0)}"
            upload = st.file_uploader("上传你的简历", type=["pdf", "docx"], key=upload_key,
                                      on_change=save_profile_upload,
                                      help="支持 PDF、DOCX。画像生成后，你可以检查和修改提取内容。")
            saved_upload = st.session_state.get("saved_profile_upload")
            if saved_upload and not upload:
                st.caption(f"当前会话已保存简历：{saved_upload['name']}")
                st.button("移除已保存的简历", on_click=clear_profile_upload, key="clear_profile_upload")
            st.divider()
            card_section("求职条件", "第 2 步，共 2 步")
            for field, default in PROFILE_DEFAULTS.items():
                key = f"profile_{field}"
                if key not in st.session_state:
                    st.session_state[key] = st.session_state.get(f"saved_profile_{field}", default)

            role = st.text_input("意向岗位", placeholder="例如：Python 后端工程师", key="profile_role", on_change=save_profile_field, args=("role",))
            city_text = st.text_input("工作城市（可多选，用逗号分隔）", placeholder="例如：杭州、上海", key="profile_cities", on_change=save_profile_field, args=("cities",))
            c1, c2 = st.columns(2)
            with c1:
                min_salary_k = st.number_input("最低可接受月薪（k；10 表示 1 万元，可选）", min_value=0.0, step=1.0, format="%g", key="profile_min_salary", on_change=save_profile_field, args=("min_salary",))
                work_type = st.selectbox("工作类型", ["不限", "全职", "兼职", "实习", "远程"], key="profile_work_type", on_change=save_profile_field, args=("work_type",))
                education = st.selectbox("我的最高学历（可选）", ["不限", "高中", "中专", "大专", "本科", "硕士", "博士"], key="profile_education", on_change=save_profile_field, args=("education",))
            with c2:
                exp_years = st.number_input(
                    "我的工作经验年数（可选）", min_value=0, max_value=50, step=1,
                    key="profile_experience", on_change=save_profile_field, args=("experience",),
                    help="只有岗位明确要求的最低年限高于你的经验时才排除。岗位要求2–5年时按最低年限2年判断；优先或加分要求不排除。",
                )
                industries = st.text_input("偏好行业（逗号分隔）", placeholder="例如：人工智能、金融科技", key="profile_industries", on_change=save_profile_field, args=("industries",))
                skills = st.text_input("偏好技能（逗号分隔）", placeholder="例如：Python、LangGraph", key="profile_skills", on_change=save_profile_field, args=("skills",))
            extras = st.text_area("其他偏好", placeholder="公司规模、发展空间等", height=72, key="profile_extras", on_change=save_profile_field, args=("extras",))
            submitted = st.button("生成画像并确认条件", type="primary", disabled=not saved_upload or bool(missing_setup()), width="stretch")
            st.caption("求职条件和简历会在当前会话中自动保存，切换页面后可继续填写。")
            st.caption("偏好用于匹配分析；明确设置的条件用于硬性筛选。简历内容不会写入调用日志。")
            if missing_setup():
                st.info("开始前请先配置：" + "、".join(missing_setup()) + "。前往「API 设置」填写 LangGraph API 地址。")
            if submitted and saved_upload:
                call_start, _ = call_events_since()
                try:
                    resume_text = extract_resume_text(saved_upload["name"], saved_upload["data"])
                    constraints = {"role": role.strip(), "cities": [x.strip() for x in city_text.replace("，", ",").split(",") if x.strip()],
                                   "minimum_salary": (min_salary_k * 1000 if min_salary_k else None), "work_type": "" if work_type == "不限" else work_type,
                                   "education": "" if education == "不限" else education,
                                   "candidate_experience_years": exp_years or None}
                    preferences = {"industries": [x.strip() for x in industries.replace("，", ",").split(",") if x.strip()],
                                   "skills": [x.strip() for x in skills.replace("，", ",").split(",") if x.strip()], "other": extras.strip()}
                    if not constraints["role"]:
                        st.error("请填写意向岗位。")
                    else:
                        st.session_state.result = None
                        st.session_state.pop("flow_error", None)
                        st.session_state.thread_id = str(uuid.uuid4())
                        api_url = api_setting("cfg_langgraph_api_url", DEFAULT_API_URL).strip()
                        client = create_langgraph_client(api_url)
                        with st.spinner("正在提取简历画像…"):
                            state, trace = run_api_graph_with_trace(
                                client,
                                GRAPH_ID,
                                st.session_state.thread_id,
                                {"resume_text": resume_text, "answers": {"additional_context": extras.strip()},
                                 "constraints": constraints, "preferences": preferences,
                                 "search_round": 0, "raw_jobs": [], "stage": "ready"},
                                reset=True,
                                on_update=show_workflow_trace,
                            )
                        st.session_state.workflow_trace = trace
                        call_end, calls = call_events_since(call_start)
                        st.session_state.call_log = calls
                        st.session_state.pending_profile = {"profile": state.get("profile", {}), "constraints": constraints,
                                                           "preferences": preferences, "role_search_plan": state.get("role_search_plan", {}),
                                                           "thread_id": st.session_state.thread_id, "api_url": api_url}
                        st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with right:
        with st.container(border=True):
            st.markdown("**服务状态**")
            if missing_setup():
                st.write("⚪ 尚未完成 API 设置")
                st.caption("模型服务：" + ("已填写" if get_model_config()["api_key"] else "尚未配置"))
                st.caption("岗位搜索服务：" + ("已填写" if get_search_config()["api_url"] else "尚未配置"))
            else:
                st.write("🟢 API 设置已保存，可以开始")
            st.caption("主流程会使用 API 设置页已保存的模型和岗位搜索配置。")
        with st.container(border=True):
            st.markdown("**接下来会发生什么**")
            st.markdown("1. AI 提取简历信息，等待你确认画像\n\n2. 搜索真实岗位，必要时最多重试 2 次\n\n3. 筛选岗位、分析匹配度并生成建议")
            st.info("最多展示 30 个硬筛通过岗位和 30 个仅缺 1 项硬条件的待核实岗位；另列最多 5 个缺失 2 项以上条件的较近岗位。")

    pending = st.session_state.get("pending_profile")
    if pending:
        st.divider()
        st.subheader("请确认 AI 提取的求职画像")
        st.caption("请检查内容是否准确，可直接编辑 JSON。确认后流程会继续搜索真实岗位。")
        role_search_plan = pending.get("role_search_plan", {})
        with st.form("confirm_profile"):
            profile_json = st.text_area("申请人画像 JSON", value=json.dumps(pending["profile"], ensure_ascii=False, indent=2), height=300)
            constraints_json = st.text_area("硬性条件 JSON", value=json.dumps(pending["constraints"], ensure_ascii=False, indent=2), height=160)
            st.caption("模型会提供更多相关职位名称以扩大搜索，AI 领域可包含其他 AI 相关岗位。名称只用于搜索扩展；岗位方向由后续 AI 根据实际职责评估，不会因名称不同直接硬筛掉。")
            equivalent_titles_text = st.text_area("AI 建议的相关职位名称（最多 8 个，每行一个，可编辑）", value="\n".join(role_search_plan.get("equivalent_titles", [])), height=150)
            role_keywords_text = st.text_area("AI 建议的搜索关键词（每行一个，可编辑）", value="\n".join(role_search_plan.get("search_keywords", [])), height=90)
            preferences_json = st.text_area("偏好条件 JSON", value=json.dumps(pending["preferences"], ensure_ascii=False, indent=2), height=130)
            confirm = st.form_submit_button("确认画像并开始搜索", type="primary")
        if confirm:
            call_start, _ = call_events_since()
            try:
                profile = json.loads(profile_json)
                constraints = json.loads(constraints_json)
                preferences = json.loads(preferences_json)
                def clean_lines(value: str) -> list[str]:
                    return list(dict.fromkeys(line.strip() for line in value.splitlines() if line.strip()))
                role_search_plan = {
                    "primary_role": str(constraints.get("role", "")).strip(),
                    "equivalent_titles": clean_lines(equivalent_titles_text),
                    "search_keywords": clean_lines(role_keywords_text),
                }
                client = create_langgraph_client(pending.get("api_url", DEFAULT_API_URL))
                progress = st.empty()
                def update_search_progress(trace):
                    show_workflow_trace(trace)
                    node = trace.get("active_node")
                    if node:
                        progress.info(f"当前进度：{NODE_LABELS.get(node, node)}。岗位较多时，分析和匹配需要一些时间。")
                with st.spinner("正在搜索、分析并匹配岗位，请勿重复提交"):
                    result, trace = run_api_graph_with_trace(
                        client,
                        GRAPH_ID,
                        pending["thread_id"],
                        command={"resume": {"profile": profile, "constraints": constraints, "preferences": preferences,
                                            "role_search_plan": role_search_plan}},
                        trace=st.session_state.get("workflow_trace"),
                        on_update=update_search_progress,
                    )
                progress.empty()
                st.session_state.workflow_trace = trace
                _, calls = call_events_since(call_start)
                st.session_state.call_log = [*st.session_state.get("call_log", []), *calls]
                st.session_state.result = result
                st.session_state.pop("flow_error", None)
                st.session_state.pending_profile = None
                st.session_state["_next_page"] = "岗位匹配"
                st.rerun()
            except json.JSONDecodeError:
                st.error("画像或求职条件 JSON 格式不正确，请检查后再试。")
            except Exception as exc:
                _, calls = call_events_since(call_start)
                st.session_state.call_log = [*st.session_state.get("call_log", []), *calls]
                st.session_state.flow_error = str(exc)
                st.error(f"流程执行失败：{exc}")
#求职助手页面与工作流启动（启动或恢复工作流的时候它们不是直接调用模型，但工作流运行时会执行workflow.py里的大模型调用。）

def api_settings_page():
    widget_defaults = {
        "cfg_provider": "", "cfg_model": "", "cfg_base_url": "", "cfg_model_key": "", "cfg_model_protocol": "自动识别",
        "cfg_search_type": "Firecrawl", "cfg_search_url": "", "cfg_search_key": "",
        "cfg_firecrawl_key": api_setting("cfg_firecrawl_key", api_setting("cfg_search_key")),
        "cfg_tavily_key": "", "cfg_custom_search_key": "",
        "cfg_search_method": "POST", "cfg_auth_header": "Authorization", "cfg_auth_prefix": "Bearer",
        "cfg_langgraph_api_url": DEFAULT_API_URL,
        "cfg_results_path": "jobs", "cfg_details_url": "", "cfg_details_path": "",
        "cfg_source_name": "",
        "cfg_field_mapping": '{"id":"id","title":"title","company":"company","city":"city","salary":"salary","description":"description","work_type":"work_type","posted_at":"posted_at","url":"url"}',
    }
    for key, default in widget_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = api_setting(key, default)
    page_heading("API 设置", "填写并保存模型服务与岗位搜索 API；密钥会由当前 Windows 账户加密保存。")
    with st.container(border=True):
        st.subheader("LangGraph API / Studio")
        st.caption("求职流程将通过这里的本机 API 运行；Studio 打开同一个 API 部署后，可以查看 demo 创建的真实运行线程。")
        st.text_input("LangGraph API 地址", key="cfg_langgraph_api_url", placeholder=DEFAULT_API_URL)
        api_col, test_col = st.columns([1, 1], vertical_alignment="center")
        with api_col:
            if st.button("保存 LangGraph API 地址", key="save_langgraph_api", type="primary"):
                save_api_settings("langgraph")
                st.success("LangGraph API 地址已保存到本次运行会话。")
        with test_col:
            if st.button("测试 LangGraph API", key="test_langgraph_api", disabled=not api_setting("cfg_langgraph_api_url", DEFAULT_API_URL).strip()):
                try:
                    with st.spinner("正在检查 LangGraph 服务连接…"):
                        client = create_langgraph_client(st.session_state.get("cfg_langgraph_api_url", DEFAULT_API_URL), timeout=5)
                        topology = inspect_graph(client, GRAPH_ID)
                    nodes = topology.get("nodes", [])
                    edges = topology.get("edges", [])
                    st.session_state.langgraph_api_test = {"ok": True, "nodes": len(nodes), "edges": len(edges)}
                    st.success(f"连接成功，已读取 `{GRAPH_ID}` 图：{len(nodes)} 个节点、{len(edges)} 条边。")
                except Exception as exc:
                    st.session_state.langgraph_api_test = {"ok": False, "error": str(exc)}
                    st.error(f"LangGraph API 连接失败，请确认服务已启动且地址正确。详情：{exc}")
        st.info("模型和搜索 Key 只需在本页填写并点击各自的保存按钮。保存后会由当前 Windows 账户加密，LangGraph API 在节点执行时读取；密钥不会进入 LangGraph State、运行输入或日志，也不需要填写 `.env` 或重启服务。")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("模型服务")
            st.text_input("模型供应商", key="cfg_provider", persist_state="session", placeholder="例如：OpenAI-compatible")
            st.text_input("模型名称", key="cfg_model", persist_state="session", placeholder="填写供应商提供的模型名称")
            st.text_input("模型 API Base URL（可选）", key="cfg_base_url", persist_state="session", placeholder="按服务商文档填写")
            st.selectbox("模型 API 协议", ["自动识别", "Chat Completions", "Responses API"], key="cfg_model_protocol", persist_state="session", help="Codex-LB 配置中的 wire_api = responses 对应 Responses API。")
            st.text_input("模型 API Key", key="cfg_model_key", persist_state="session", type="password", placeholder="留空表示尚未配置")
            if st.button("保存模型服务设置", key="save_model_settings", type="primary"):
                try:
                    save_api_settings("model")
                    st.success("模型服务已保存，并已安全提供给 LangGraph 主流程。")
                    st.caption("密钥使用当前 Windows 账户加密保存；无需填写 .env 或重启 LangGraph API。")
                except RuntimeSettingsError as exc:
                    st.error(str(exc))
            model_config = get_model_config()
            if st.button("测试模型连接", key="test_model", disabled=not all((model_config["provider"], model_config["model"], model_config["api_key"]))):
                import time
                started = time.perf_counter()
                try:
                    model = build_chat_model(get_model_config())
                    model.invoke("只回复 OK")
                    log_call("model_connection_test", get_model_config().get("model", ""), started)
                    st.success("模型连接成功。")
                except Exception as exc:
                    log_call("model_connection_test", get_model_config().get("model", ""), started, error=type(exc).__name__)
                    st.error(f"模型连接失败：{exc}")
    with right:
        with st.container(border=True):
            st.subheader("岗位搜索 API")
            st.selectbox("服务类型或名称", ["Firecrawl", "Tavily", "自定义 JSON 搜索 API"], key="cfg_search_type", persist_state="session")
            if st.session_state.get("cfg_search_type", "Firecrawl") == "Firecrawl":
                st.text_input("Firecrawl Search API URL", value="https://api.firecrawl.dev/v2/search", disabled=True)
                st.text_input("Firecrawl API Key", key="cfg_firecrawl_key", persist_state="session", type="password", placeholder="粘贴你在 Firecrawl 创建的 API Key")
                st.text_input("来源名称", key="cfg_source_name", persist_state="session", help="显示在岗位卡片的来源字段")
                st.caption("搜索真实网页，并尝试抓取岗位详情。职位、公司、薪资等仅展示 API 或原始页面实际提供的信息。")
            elif st.session_state.get("cfg_search_type") == "Tavily":
                st.text_input("Tavily Search API URL", value="https://api.tavily.com/search", disabled=True)
                st.text_input("Tavily API Key", key="cfg_tavily_key", persist_state="session", type="password", placeholder="粘贴你在 Tavily 创建的 API Key")
                st.text_input("来源名称", key="cfg_source_name", persist_state="session", placeholder="默认显示 Tavily 网页搜索", help="显示在岗位卡片的来源字段")
                st.caption("搜索中文网页并读取 Tavily 返回的网页内容；未返回的公司、城市或薪资会标记为未知。")
            else:
                st.text_input("API URL", key="cfg_search_url", persist_state="session", placeholder="填写 API 文档中的搜索接口")
                st.text_input("API Key / Token", key="cfg_custom_search_key", persist_state="session", type="password", placeholder="留空表示尚未配置")
                st.text_input("来源名称", key="cfg_source_name", persist_state="session", placeholder="用于岗位来源展示")
                st.selectbox("请求方法", ["POST", "GET"], key="cfg_search_method", persist_state="session")
                st.text_input("认证请求头名称", key="cfg_auth_header", persist_state="session")
                st.text_input("认证前缀", key="cfg_auth_prefix", persist_state="session")
                st.text_input("响应中岗位列表路径", key="cfg_results_path", persist_state="session", help="例如：data.jobs")
                st.text_input("详情 API URL 模板（可选）", key="cfg_details_url", persist_state="session", placeholder="例如：https://api.example/jobs/{id}")
                st.text_input("详情响应路径（可选）", key="cfg_details_path", persist_state="session", placeholder="例如：data")
                with st.expander("岗位字段映射（JSON）"):
                    st.caption("按你的搜索 API 文档设置返回字段映射。API 密钥不会写入此处。")
                    st.text_area("字段映射", key="cfg_field_mapping", persist_state="session", height=130, label_visibility="collapsed")
            if st.button("保存岗位搜索设置", key="save_search_settings", type="primary"):
                try:
                    save_api_settings("search")
                    st.success("岗位搜索服务已保存，并已安全提供给 LangGraph 主流程。")
                    st.caption("密钥使用当前 Windows 账户加密保存；无需填写 .env 或重启 LangGraph API。")
                except RuntimeSettingsError as exc:
                    st.error(str(exc))
            search_config = get_search_config()
            search_test_disabled = not search_config["api_url"] or (search_config["type"] in {"firecrawl", "tavily"} and not search_config["api_key"])
            if st.button("测试岗位搜索连接", key="test_search", disabled=search_test_disabled):
                ok, message = test_search_connection(get_search_config())
                (st.success if ok else st.error)(message)
    st.info("模型服务与岗位搜索是独立 API，分别填写和保存对应配置。连接测试用于检查服务；保存的配置也会供 LangGraph 主流程使用。")
#api设置页

def confirm_job_for_matching(result: dict, job: dict):
    call_start, _ = call_events_since()
    try:
        model = build_chat_model(get_model_config())
        with st.spinner("正在为已核实岗位计算匹配度并更新职业建议"):
            updated = confirm_uncertain_job_for_matching(model, result, job)
        _, calls = call_events_since(call_start)
        st.session_state.call_log = [*st.session_state.get("call_log", []), *calls]
        st.session_state.result = updated
        st.session_state["_job_confirmed_message"] = "岗位已按“用户核实通过”加入匹配排序，职业建议也已更新。"
        st.rerun()
    except Exception as exc:
        _, calls = call_events_since(call_start)
        st.session_state.call_log = [*st.session_state.get("call_log", []), *calls]
        st.error(f"确认岗位后更新匹配失败：{exc}")


def matches_page():
    if st.session_state.get("workflow_trace") and st.button("查看本次运行日志", icon=":material/account_tree:", key="open_log_from_matches"):
        open_workflow_log("岗位匹配")
    page_heading("岗位匹配", "真实岗位按综合匹配度排序；匹配度仅供辅助比较，不代表录用概率。")
    result = st.session_state.get("result")
    if not result:
        if st.session_state.get("flow_error"):
            st.error("上次执行失败：" + st.session_state.flow_error)
        st.info("尚未完成搜索。请先在「求职画像」上传简历、确认画像并配置模型与岗位搜索 API。")
        return
    stats = result.get("stats", {})
    confirmation_message = st.session_state.pop("_job_confirmed_message", None)
    if confirmation_message:
        st.success(confirmation_message)
    a, b, c, d, e, f = st.columns(6)
    a.metric("搜索岗位数", stats.get("searched_count", 0))
    b.metric("系统硬筛通过", stats.get("hard_filter_pass_count", 0))
    c.metric("你核实通过", stats.get("user_confirmed_count", 0))
    d.metric("待核实/信息不全", stats.get("uncertain_count", stats.get("pending_count", 0)))
    e.metric("完成匹配数", stats.get("matched_count", 0))
    f.metric("高匹配岗位数", stats.get("high_match_count", 0))
    extraction_warnings = result.get("job_field_extraction_warnings", [])
    if extraction_warnings:
        st.warning("部分岗位字段未能完成原文提取，相关硬条件仍按未知处理。" + "；".join(extraction_warnings))
    flow_a, arrow_a, flow_b, arrow_b, flow_c = st.columns([1, .2, 1, .2, 1])
    with flow_a: st.markdown(f"<div class='soft-surface'><span class='eyebrow'>搜索岗位</span><h3>{stats.get('searched_count', 0)}</h3></div>", unsafe_allow_html=True)
    with arrow_a: st.markdown("<div style='padding-top:25px;text-align:center;color:#687387'>→</div>", unsafe_allow_html=True)
    with flow_b: st.markdown(f"<div class='soft-surface'><span class='eyebrow'>可用于匹配（含你核实）</span><h3>{stats.get('verified_pass_count', stats.get('hard_filter_pass_count', 0))}</h3></div>", unsafe_allow_html=True)
    with arrow_b: st.markdown("<div style='padding-top:25px;text-align:center;color:#687387'>→</div>", unsafe_allow_html=True)
    with flow_c: st.markdown(f"<div class='soft-surface'><span class='eyebrow'>完成匹配</span><h3>{stats.get('matched_count', 0)}</h3></div>", unsafe_allow_html=True)
    ranked = result.get("ranked_jobs", [])
    if ranked:
        st.subheader("匹配度分布")
        st.bar_chart(stats.get("match_distribution", {}), horizontal=True)
        st.subheader("岗位列表")
        for index, job in enumerate(ranked, 1):
            score = job.get("total_score")
            salary_note = "　·　薪资范围部分覆盖最低可接受月薪" if job.get("salary_fit_status") == "overlap" else ""
            review_badge = " · 你已核实" if job.get("user_confirmed") else ""
            with st.expander(f"{index}. {job.get('title') or '职位未知'}　·　{job.get('company') or '公司未知'}　·　{score if score is not None else '—'} 分{review_badge}{salary_note}"):
                st.write(f"地点：{job.get('city') or '未知'}　|　薪资：{job.get('salary_text') or '薪资未知'}　|　页面发布时间：{job.get('posted_at') or '未知'}")
                if job.get("user_confirmed"):
                    st.caption("你已核实该岗位符合所选硬性条件并加入匹配；系统保留原缺失字段，不会伪装为自动提取。")
                    if job.get("missing_hard_conditions"):
                        st.caption("仍未提取的字段：" + "、".join(job["missing_hard_conditions"]))
                if job.get("salary_fit_status") == "overlap":
                    st.caption("薪资区间包含你的最低可接受月薪，但职位给出的薪资下限低于该金额；具体薪资需向招聘方确认。")
                if job.get("source_url"):
                    st.markdown(f"来源：[{job.get('source_name')}]({job['source_url']})")
                field_evidence = job.get("field_evidence", {})
                if field_evidence:
                    st.caption("字段原文依据：" + "；".join(f"{name}：{quote}" for name, quote in field_evidence.items()))
                for key, label in (("capability", "能力"), ("responsibilities", "职责"), ("background", "背景"), ("growth_direction", "发展方向"), ("transferable_experience", "可迁移经验")):
                    item = job.get("match", {}).get(key, {})
                    st.markdown(f"**{label}（{item.get('score', '—')}）**：{item.get('rationale', '信息不足')}")
                    if item.get("resume_evidence"): st.caption("简历证据：" + "；".join(item["resume_evidence"]))
                    if item.get("gaps"): st.caption("能力差距：" + "；".join(item["gaps"]))
    else:
        st.info("本次没有已确认通过硬筛的岗位，因此没有正式匹配分；信息不全候选仍会列在下方，并作为职业建议参考。")
    if stats.get("salary_known_count") or stats.get("salary_unknown_count"):
        salary_avg = stats.get("salary_min_monthly_avg")
        known_avg = f"{salary_avg / 1000:g}k/月" if salary_avg is not None else "暂无可计算数据"
        overlap_count = sum(1 for job in ranked if job.get("salary_fit_status") == "overlap")
        st.caption(f"薪资统计：有明确薪资的匹配岗位 {stats.get('salary_known_count', 0)} 个；其中薪资范围部分覆盖最低可接受月薪 {overlap_count} 个；薪资未知 {stats.get('salary_unknown_count', 0)} 个；已知最低月薪均值 {known_avg}。")
    feature_cols = st.columns(2)
    with feature_cols[0]:
        st.caption("城市分布（匹配岗位）")
        st.write("、".join(f"{name} {count}" for name, count in stats.get("city_distribution", {}).items()) or "暂无")
    with feature_cols[1]:
        st.caption("工作类型分布（匹配岗位）")
        st.write("、".join(f"{name} {count}" for name, count in stats.get("work_type_distribution", {}).items()) or "暂无")
    pending = result.get("pending_jobs", [])
    if pending:
        st.subheader("待核实岗位（缺 1 项信息）")
        st.caption("打开来源核对后，若确认符合你的条件，点击“我已核实符合，加入匹配”。岗位会重新计算匹配度并更新职业建议；未知字段仍保留标记。")
        for pending_index, job in enumerate(pending):
            missing = job.get("missing_hard_conditions", [])
            assessment = job.get("pending_analysis") or {}
            with st.expander(f"{job.get('title') or '职位未知'}　·　{job.get('company') or '公司未知'}　·　待核实：{'、'.join(missing) or '条件未知'}"):
                st.write(f"地点：{job.get('city') or '未知'}　|　薪资：{job.get('salary_text') or '薪资未知'}　|　工作类型：{job.get('work_type') or '未知'}")
                st.caption(f"页面发布时间：{job.get('posted_at') or '未知'}")
                if assessment.get("summary"):
                    st.markdown("**AI 定性分析：**" + assessment["summary"])
                if assessment.get("resume_evidence"):
                    st.caption("简历依据：" + "；".join(assessment["resume_evidence"]))
                if assessment.get("job_evidence"):
                    st.caption("岗位要求：" + "；".join(assessment["job_evidence"]))
                if assessment.get("gaps"):
                    st.caption("待补强或核实：" + "；".join(assessment["gaps"]))
                field_evidence = job.get("field_evidence", {})
                if field_evidence:
                    st.caption("已提取字段依据：" + "；".join(f"{name}：{quote}" for name, quote in field_evidence.items()))
                if job.get("source_url"):
                    st.markdown(f"来源：[{job.get('source_name')}]({job['source_url']})")
                if st.button("我已核实符合，加入匹配", key=f"confirm_pending_{pending_index}", type="primary"):
                    confirm_job_for_matching(result, job)
    incomplete = result.get("incomplete_jobs", [])
    if incomplete:
        st.subheader("信息不全但较接近的岗位")
        st.caption("以下结果仍需核实。确认是具体岗位且符合条件后，可以加入匹配排序。")
        for incomplete_index, job in enumerate(incomplete[:5]):
            assessment = job.get("pending_analysis") or {}
            with st.expander(f"{job.get('title') or '职位未知'}　·　待核实：{'、'.join(job.get('missing_hard_conditions', []))}"):
                st.write(f"地点：{job.get('city') or '未知'}　|　薪资：{job.get('salary_text') or '薪资未知'}　|　页面发布时间：{job.get('posted_at') or '未知'}")
                if assessment.get("summary"):
                    st.markdown("**AI 定性分析：**" + assessment["summary"])
                if job.get("source_url"):
                    st.markdown(f"来源：[{job.get('source_name') or '原始页面'}]({job['source_url']})")
                if st.button("我已核实符合，加入匹配", key=f"confirm_incomplete_{incomplete_index}"):
                    confirm_job_for_matching(result, job)
    with st.expander("\u672c\u6b21\u8c03\u7528\u8bb0\u5f55"):
        calls = st.session_state.get("call_log", [])
        api_trace = st.session_state.get("workflow_trace") or {}
        if api_trace.get("thread_id"):
            st.caption(f"LangGraph \u8282\u70b9\u6267\u884c {len(api_trace.get('events', []))} \u6b21\uff1b\u641c\u7d22\u8f6e\u6b21 {result.get('search_round', 0)}\u3002")
            st.caption("\u5b8c\u6574\u8282\u70b9\u8f93\u5165\u8f93\u51fa\u89c1 LangGraph \u65e5\u5fd7\u9875\u6216 Studio\uff1b\u6a21\u578b\u548c\u641c\u7d22\u8c03\u7528\u660e\u7ec6\u5728\u8fd0\u884c langgraph dev \u7684\u7ec8\u7aef\u65e5\u5fd7\u4e2d\u67e5\u770b\u3002")
        else:
            st.caption(f"\u6a21\u578b/\u5de5\u5177\u8c03\u7528\u5171 {len(calls)} \u6b21\uff1b\u641c\u7d22\u8f6e\u6b21 {result.get('search_round', 0)}\u3002\u8bb0\u5f55\u4e0d\u542b\u5bc6\u94a5\u548c\u7b80\u5386\u6b63\u6587\u3002")
            if calls:
                st.dataframe(calls, use_container_width=True, hide_index=True)
            else:
                st.caption("\u672c\u6b21\u6ca1\u6709\u53ef\u663e\u793a\u7684\u8c03\u7528\u8bb0\u5f55\u3002")
#匹配结果匹配页

def career_page():
    page_heading("职业规划", "建议基于已确认的求职画像、岗位要求和匹配差距生成。")
    result = st.session_state.get("result")
    if not result or not result.get("career_plan"):
        st.info("完成一次岗位搜索和匹配后，可在这里查看职业规划建议。")
        return

    source = result.get("career_plan_source")
    if not source:
        source = "matched_jobs" if result.get("ranked_jobs") else "none"
    if source == "none":
        st.info("本次没有可用于职业建议的岗位信息。")
        return

    reference_jobs = result.get("career_plan_reference_jobs", [])
    hard_pass_count = sum(1 for job in reference_jobs if job.get("filter_status") == "符合硬性条件")
    user_confirmed_count = sum(1 for job in reference_jobs if job.get("filter_status") == "用户核实通过")
    uncertain_jobs = [job for job in reference_jobs if job.get("filter_status") in {"待核实", "信息不全"}]
    st.info(
        f"职业建议参考 {hard_pass_count} 个系统硬筛通过岗位、{user_confirmed_count} 个你核实通过的岗位，"
        f"以及 {len(uncertain_jobs)} 个仍待核实的岗位。用户核实不会改写系统筛选结论；岗位未知字段仍会标明。"
    )

    if reference_jobs:
        with st.expander("查看职业建议参考的岗位和核实状态", expanded=bool(uncertain_jobs)):
            for job in reference_jobs:
                status = job.get("filter_status", "状态未知")
                score = job.get("total_score")
                score_label = f" · 匹配分 {score}" if score is not None else ""
                st.markdown(f"**{job.get('title') or '职位未知'}** · {job.get('company') or '公司未知'} · {status}{score_label}")
                missing = job.get("missing_hard_conditions") or job.get("unknown_fields", [])
                if missing:
                    st.caption("仍缺少或未提取的信息：" + "、".join(missing))
                if job.get("user_confirmed"):
                    st.caption("你已核实该岗位符合所选硬性条件；系统保留原来的未知字段记录。")
                assessment = job.get("pending_analysis") or {}
                if assessment.get("summary"):
                    st.caption("AI 参考分析：" + assessment["summary"])
                if job.get("source_url"):
                    st.markdown(f"[查看岗位来源]({job['source_url']})")

    plan = result["career_plan"]
    for key, title in (("directions", "职业方向"), ("strengths", "已有优势"), ("skills_to_build", "建议补强"), ("next_steps", "下一步行动"), ("basis", "建议依据")):
        st.subheader(title)
        for value in plan.get(key, []):
            st.markdown(f"- {value}")
    st.caption(plan.get("disclaimer", "以上建议仅供参考，不承诺录用或就业结果。"))

#职业规划页
def main():
    init_state()
    if "_next_page" in st.session_state:
        st.session_state["page"] = st.session_state.pop("_next_page")
    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-mark">✦</span>求职助手</div>', unsafe_allow_html=True)
        st.markdown('<div class="nav-caption">工作空间</div>', unsafe_allow_html=True)
        if st.session_state.get("page") == "LangGraph \u65e5\u5fd7":
            page = "LangGraph \u65e5\u5fd7"
            if st.button("\u8fd4\u56de\u4e0a\u4e00\u4e2a\u9875\u9762", icon=":material/arrow_back:", width="stretch"):
                st.session_state["_next_page"] = st.session_state.get("workflow_log_return_page", "\u5c97\u4f4d\u5339\u914d")
                st.rerun()
        else:
            page = st.radio("主导航", ["求职画像", "岗位匹配", "职业规划", "API 设置"], key="page", label_visibility="collapsed")
        st.divider()
        st.caption("简历保留在当前会话；API 密钥以 Windows 账户加密保存。")
    if page == "求职画像": profile_page()
    elif page == "岗位匹配": matches_page()
    elif page == "职业规划": career_page()
    elif page == "LangGraph \u65e5\u5fd7":
        page_heading("\u672c\u6b21\u8fd0\u884c\u65e5\u5fd7", "\u67e5\u770b\u771f\u5b9e LangGraph \u8282\u70b9\u6267\u884c\u8def\u5f84\u3001\u6761\u4ef6\u5206\u652f\u548c\u6bcf\u6b21\u8282\u70b9\u8c03\u7528\u7684\u8f93\u5165\u8f93\u51fa\u3002")
        render_workflow_log(st.session_state.get("workflow_trace"))
    else: api_settings_page()


if __name__ == "__main__":
    main()
