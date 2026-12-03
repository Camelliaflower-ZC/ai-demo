# AI 求职助手

基于 Streamlit、LangGraph 和 LangChain 的本地求职助手原型。模型和岗位搜索 API 的配置默认留空；未配置时不展示演示岗位、虚构分数或模拟统计。

## 运行

需要 Python 3.11 或更高版本。

```powershell
cd "C:\Users\zhuocanli\Desktop\求职助手demo"
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

首次运行打开「API 设置」，分别填写模型服务和岗位搜索服务配置并独立测试。模型 API 与岗位搜索 API 是两种服务；模型 Key 不可替代岗位搜索凭证。模型配置使用 LangChain `ChatOpenAI`，支持 OpenAI 及兼容 OpenAI Chat Completions 的供应商；若你的供应商使用其他协议，可在提供接口资料后补对应 LangChain 客户端。

## 配置

`.env.example` 仅保留说明，模型和搜索服务密钥都在应用「API 设置」页填写：

- 模型供应商、模型名称、可选 Base URL、模型 API Key。
- 岗位搜索 API 类型、URL、Key、请求方法、认证头、响应岗位列表路径和字段映射。

密钥会以 Windows DPAPI 加密存储在本机用户配置目录，不写入代码、LangGraph State 或调用日志。当前搜索适配器按通用 JSON API 格式发送 `queries`、`keywords`、`cities`、`limit` 字段，并读取用户设置的响应 JSON 路径。

### Firecrawl 网页搜索

岗位搜索服务可在设置页选择 `Firecrawl`，填写 Firecrawl API Key 后使用 Firecrawl Search API 搜索中文网页，并通过 Firecrawl Scrape API 抓取搜索结果详情。Firecrawl 搜索源不保证返回结构化招聘字段；只有原始结果实际包含的职位标题、页面内容和链接会被采用，公司、城市、薪资、工作类型和发布时间缺失时标为未知。连接测试会发起一次真实搜索请求，可能消耗账户额度。

## 目录

```text
app.py                          Streamlit 页面、配置表单和交互
src/job_assistant/schemas.py    Pydantic 画像、搜索计划、岗位分析和匹配结构
src/job_assistant/services.py   LangChain 模型、简历解析、搜索 API 适配和调用日志
src/job_assistant/processing.py Python 岗位去重、硬筛、权重计算、排序和统计
src/job_assistant/workflow.py   LangGraph 节点、人工确认中断和搜索重试
requirements.txt                Python 依赖
.env.example                    说明模型/搜索 Key 在页面设置填写
```

## LangGraph 节点

| 节点 | 输入 | 输出 |
| --- | --- | --- |
| `build_profile` | 简历文字、问答、意向岗位 | Pydantic 校验的用户画像、证据、相近岗位名称和搜索关键词 |
| `confirm_profile` | 画像、条件、偏好 | 用户确认或编辑后的画像与条件；通过 interrupt 暂停和恢复 |
| `job_search_agent` | 已确认画像、条件、历史搜索摘要 | 搜索关键词、别名、技能词、行业词和重试判断 |
| `search_jobs_tool` | 搜索计划、API 配置 | 真实岗位 API 返回并去重的岗位；最多三轮搜索 |
| `get_job_details` | 搜索岗位 | 获取原始岗位详情并解析薪资 |
| `normalize_jobs` | 原始岗位 | 标准字段、去重岗位，并过滤明显的招聘文章或聚合页 |
| `extract_job_fields` | 岗位标题、详情原文 | 由模型抽取地点、薪资、工作类型、学历和经验要求，并校验证据 |
| `filter_hard_constraints` | 标准岗位、用户条件 | 分为已确认通过、信息待核实、信息不全和明确排除，并记录原因 |
| `analyze_job_requirements` | 已通过、待核实及信息不全岗位描述 | 结构化岗位要求 |
| `analyze_uncertain_jobs` | 待核实及信息不全岗位、用户画像 | 有证据的定性参考，不把未知信息当成匹配结论 |
| `match_jobs` | 已确认通过岗位、用户画像、岗位要求 | 五个维度的依据、证据、分数和差距 |
| `rank_and_aggregate` | 已通过岗位的分维度匹配结果 | Python 加权总分、排序和统计 |
| `career_plan` | 已通过岗位及最多 5 个待核实/信息不全候选 | 有依据的方向、技能补强和行动计划；标明候选岗位未知项 |

模型调用采用 LangChain `with_structured_output`；简历 PDF/DOCX 文字解析使用 LangChain `Document` 对象。LangGraph API 节点每次调用都从 DPAPI 安全存储中读取模型设置，搜索 API 凭证只在 `search_jobs_tool` 节点调用适配器时使用；都不进入图状态。

## 筛选、排序和统计规则

- 只把能确认的条件冲突作为排除理由；信息缺失的岗位保留为候选，并单独标注未知字段。
- 意向岗位通过 AI 扩展相近职位名称；多个所选城市按“命中任意一个即符合”判断。岗位详情中明确写出的多个地点会逐一匹配，例如“成都、广州”可命中“广州”。
- 已知薪资低于用户设置的最低月薪时排除；薪资未知不视为符合，但保留为待核实候选。薪资范围与最低月薪有交集时保留并标注。
- 用户填写了工作类型或学历时，明确冲突才排除，字段未知则保留待核实。偏好行业、偏好技能只参与匹配参考，不作为硬性淘汰条件。
- 工作年限按用户填写的本人工作年限比较。岗位未写年限、写的是“优先/加分”，或最低要求不高于用户经验时都不会因年限被排除；范围要求按下限比较（例如“2–5年”按 2 年）。只有明确必需的最低年限高于用户经验时才排除。
- 通过岗位最多展示 30 个；缺 1 项已选硬条件的待核实岗位最多展示 30 个；缺 2 项及以上条件的信息不全岗位最多展示 5 个较接近候选。候选卡片提供“我已核实符合，加入匹配”操作；确认后会重新做人岗匹配并更新职业建议。此类岗位单独记为“用户核实通过”，不计入系统硬筛通过数；已知不符合硬条件的岗位不能通过此操作加入。
- 偏好词用于排序参考；匹配总分按能力 30%、职责 25%、背景 15%、发展方向 20%、可迁移经验 10% 加权，由 Python 计算。
- “系统硬筛通过”“用户核实通过”“信息待核实”“信息不全”“明确排除”分别展示；用户确认不会改写系统提取的未知字段，也不会把人工确认伪装成系统硬筛结果。
## 调用记录与错误

岗位匹配页面的「本次调用记录」展示节点/工具调用名称、模型或来源、耗时、重试次数和失败原因。运行终端也会输出结构化日志。日志不含 API Key、简历正文或完整请求。

模型连接失败、搜索服务错误、无硬筛通过岗位和无匹配结果均显示真实错误或空状态，不会生成虚构岗位或分数。


### Tavily Search API

In API Settings, choose `Tavily` and paste your Tavily API key. The app calls `https://api.tavily.com/search`, sends the key only in the HTTPS request body, requests raw page content, and uses Tavily result URLs and published dates when provided. Company, city, salary, work type, and other missing fields remain unknown. Tavily credentials are separate from model and Firecrawl credentials.


### Saving API settings

表单中的配置在点击「保存模型服务设置」或「保存岗位搜索设置」后生效。模型和搜索凭证会用 Windows DPAPI 加密保存，页面对应的 LangGraph 节点调用会实时读取；无需填 `.env` 或重启应用。

### 意向岗位与同类职位名称

提交意向岗位后，`build_profile` 节点会使用已配置的模型 API 额外调用大模型，动态生成最多 8 个相关职位名称和搜索词，不使用预设职位对照表。目标属于 AI 领域时，可纳入职位名称含 AI/AIGC/人工智能或职责涉及 AI 的相邻岗位。用户可在画像确认页编辑建议；确认后，最多三轮搜索会轮换使用原始职位和这些相关职位名称。岗位方向不再作为硬筛条件；AI 会结合职位职责和简历评估匹配程度，职位名称不同本身不会导致岗位被排除。这个额外模型调用使用模型 API；真实岗位仍由独立配置的 Firecrawl、Tavily 或自定义搜索 API 获取。

### 公司名称提取

对于 Tavily 搜索结果中公司名缺失的岗位，程序会用同一 Tavily 凭证批量调用 Extract API 尝试读取原始岗位页面；随后岗位分析模型从页面内容中提取公司名并核对原文引用。只有引用确实出现在页面内容中时才更新公司字段；页面无法读取或找不到依据就显示“公司未知”。公司名缺失只作为展示信息，不会单独导致硬筛失败；薪资、城市等硬性条件缺失仍按原逻辑标注并处理。Tavily Extract 读取网页可能消耗服务额度，调用次数及失败状态会记录在节点调用日志中。

最低月薪在页面以 k 为单位填写（例如 10 表示 10,000 元/月）；程序内部换算为元后执行硬性筛选。Tavily 岗位原文中明确写出的 `10k-20k`、`10k-20k/月` 等范围会提取并换算；“面议”显示为“面议”，但仍按薪资金额未知处理，不视作满足最低月薪。


## 在 LangGraph Studio 中调试

此 Streamlit demo 也会调用本机 LangGraph API，与 Studio 连接同一个部署。
先启动 `langgraph dev`，再在 demo 的「API 设置」中确认地址为 `http://127.0.0.1:2024`。
上传简历并确认画像后，demo 会在同一个 API Thread 中恢复流程；打开 Studio 的同一部署，按「LangGraph 日志」页显示的 Thread ID 查找这次运行。
模型和岗位搜索 Key 在 demo 「API 设置」页填写并保存，会用 Windows DPAPI 加密保存到本机用户配置目录；LangGraph 节点在执行时读取，无需填 `.env` 或重启服务。

Studio 是独立的开发调试页面，不是 Streamlit demo 的一个页面。仓库提供 `langgraph.json` 和 `studio_graph.py` 作为 Studio 图入口；实际运行时，Studio 可以展示节点顺序、节点输入/输出、条件分支、搜索重试和 `confirm_profile` 中断。

首次使用时，在 PowerShell 项目目录执行：

```powershell
uv venv --python 3.12 .venv-studio
uv pip install --python .\.venv-studio\Scripts\python.exe "langgraph>=0.2,<2.0" "langchain>=0.3,<2.0" "langchain-community>=0.3,<2.0" "langchain-openai>=0.2,<2.0" "pydantic>=2.7,<3.0" "pypdf>=5.0" "docx2txt>=0.8" "requests>=2.32" "langgraph-cli[inmem]>=0.2,<1.0"
```

也可以双击 `start_langgraph_studio.cmd`；首次运行如果打开 `.env` 记事本，关闭即可；API Key 不在这里填，只在 demo 的「API 设置」页保存。

运行 demo，在「API 设置」中填写并分别保存模型与搜索服务。Studio 使用的是同一份加密配置；不要在 Studio 输入 JSON、日志或代码中放 API Key。

启动并打开 Studio：

```powershell
New-Item -ItemType Directory -Force "$env:LOCALAPPDATA\Temp" | Out-Null
$env:TEMP = "$env:LOCALAPPDATA\Temp"
$env:TMP = $env:TEMP
$env:PYTHONUTF8 = "1"
.\.venv-studio\Scripts\langgraph.exe dev
```

Studio 使用独立的 `.venv-studio`，不会更新或影响 demo 原有的 `.venv`。启动脚本会在需要时创建并使用 Windows 用户本地临时目录，并启用 UTF-8 控制台输出。若该命令找不到，可激活 `.venv-studio` 后运行 `langgraph dev`。终端会显示 Studio 链接。进入 Studio 后选择 `job_assistant` 图，在输入框提供 `resume_text`、`constraints`、`preferences` 和可选的 `answers`，点击运行；流程会在 `confirm_profile` 暂停，检查画像后通过 Studio 的中断恢复功能继续。

调试示例（请替换成测试简历内容）：

```json
{
  "resume_text": "这里放经过脱敏的测试简历文本",
  "answers": {"additional_context": "偏好的行业"},
  "constraints": {
    "role": "AI运营",
    "cities": ["广州"],
    "minimum_salary": 10000,
    "work_type": "",
    "education": "",
    "candidate_experience_years": null
  },
  "preferences": {"industries": [], "skills": [], "other": ""},
  "search_round": 0,
  "raw_jobs": [],
  "stage": "ready"
}
```

Studio 会显示本地 API Thread 的流程状态与输入输出；简历和画像可能出现在图运行记录中，请使用本机并仅使用你能安全访问的简历。API Key 会用 Windows DPAPI 加密，不进入输入 JSON 或日志。
