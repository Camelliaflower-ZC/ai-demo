```mermaid
graph TD
    START([开始]) --> build_profile[提取简历画像与岗位别名]
    build_profile --> confirm_profile[用户确认画像和条件]
    confirm_profile --> job_search_agent[AI 搜索规划]
    job_search_agent -->|搜索或重试| search_jobs_tool[真实岗位搜索 API]
    search_jobs_tool -->|继续搜索| job_search_agent
    search_jobs_tool -->|结束搜索| get_job_details[读取岗位详情]
    job_search_agent -->|结束搜索| get_job_details
    get_job_details --> normalize_jobs[标准化去重、过滤文章]
    normalize_jobs --> extract_job_fields[AI 提取字段并校验证据]
    extract_job_fields --> filter_hard_constraints[硬条件筛选和候选分类]
    filter_hard_constraints --> analyze_job_requirements[分析岗位要求]
    analyze_job_requirements --> analyze_uncertain_jobs[分析待核实及信息不全岗位]
    analyze_uncertain_jobs -->|存在已确认通过岗位| match_jobs[人岗匹配]
    analyze_uncertain_jobs -->|无已确认通过岗位| rank_and_aggregate[统计已确认岗位及候选]
    match_jobs --> rank_and_aggregate
    rank_and_aggregate --> career_plan[综合已通过岗位和信息不全候选生成建议]
    career_plan --> END([结束])
```


用户对待核实或信息不全岗位完成来源核对后，可点击“我已核实符合，加入匹配”。该操作仅重新分析该岗位、更新排序统计和职业建议；岗位仍标记为“用户核实通过”，不会更改系统硬筛统计或补写未知字段。已知与硬条件冲突的岗位不允许这样加入。
