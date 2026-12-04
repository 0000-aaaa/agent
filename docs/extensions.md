# 扩展位置与接入方式

## 添加本地工具

在 `tools/chat.py` 或 `tools/preview.py` 中注册。`ToolRegistry.register` 将名称、描述、Pydantic 参数模型、处理函数及 `read` / `write` 类型绑定为一条记录，`ToolRuntime` 从注册表获取工具声明并按名称执行。处理函数返回 `ToolResult`，其中 `data` 回传模型，`summary` 用于轨迹，`changed` 表示实际状态变更。重复名称会报错。

对话注册表按轮创建，模型根据本轮查到的任务选择 ID，写入仍经过额度、记录版本检查和回执。预览注册表只读，拒绝注册声明为 `write` 的工具。读写类型是注册方声明的约定，不是对 Python 处理函数的沙箱。

## 课程通知 MCP

`extensions/mcp/server.py` 是独立的 `stdio` MCP 服务，用固定 ID 的虚构通知演示改期、普通通知和新作业。演示日期相对当前北京时间生成，服务没有教务账号、远程网络连接或 SQLite 写权限。

- `client.py` 为两个已知的只读 MCP 工具注册带命名空间的适配器，校验参数和结构化结果。每次调用启动短生命周期的本地进程，失败或超时返回工具错误。
- `importer.py` 注册本地 `import_course_notice`。只有识别到明确导入请求时才提供；该工具要求本轮先读取同一通知的详情，并且通知标记为明确、仍未截止的新作业。
- 落库时用来源和通知 ID 去重，将作业、来源、回执作为同一个 SQLite 事务提交。已经导入的通知即使对应作业在回收区，也不会重建一条。改期通知只展示建议，不直接更新。

这套适配当前仅接项目自带的 `stdio` 服务；不自动发现任意 MCP 服务器，也不支持 HTTP 配置。接新服务时可参考 CLI 项目的发现机制，分别审核工具是否适合对话或只读预览。

## 复习资料搜索 MCP

- `web_server.py` 是本地 `stdio` MCP 进程，调用 [DeepSeek Search API](https://api-docs.deepseek.com/guides/search/)，最多返回五条实际结果，不抓取正文。
- `web_search.py` 使用模型从本轮查询结果选中的作业。先由本地工具按实际 ID 读取已保存内容，模型再提炼关键词，通过 MCP 搜索；本轮只允许一次外部检索。URL 由程序从结构化结果展示，模型用序号引用。
- 聊天入口识别到显式检索请求，且模型加载该技能后，才会注册工具；没有读到非空内容时不会调用外部搜索。目标不明确先追问。新增、编辑、排程、预览和风险检查都不触发该搜索。
- 使用当前官方 DeepSeek Key 或单独配置 `WEB_SEARCH_API_KEY`；不会把第三方模型 Key 转发给官方搜索。外部调用只包含关键词，不发送完整作业库或对话。

## 领域 Skill

`extensions/skills/library/` 包含「课程通知导入」「本周交付风险检查」和「联网复习资料检索」的 `SKILL.md`，`loader.py` 定义每项的名称和一句话简介。不加载第三方文件，不执行 Skill 文档。

默认由模型按需加载（`router.py`）。系统提示词只列技能目录；模型调用 `load_skill` 后才读到完整说明，通知 MCP 或联网检索工具也在这时注册，页面显示本轮实际加载的 Skill。运行时每轮重新读取工具清单，所以中途注册的工具下一轮就能用。

- 是否允许导入通知、是否允许联网，仍由程序根据用户原话判断（`permits_notice_import`、`requests_study_search`）。没有明确联网请求时，`load_skill("study-search")` 直接被拒绝。
- 加载通知或联网技能后，外部内容会进入对话，本轮只允许该技能许可的写入；用户要求的其他修改需在加载前完成。两个都加载时取交集，后加载的技能不能重新放开写入。风险检查只读本地数据，不收紧写入。
- `ChatAgent(skill_routing="regex")` 保留旧的关键词路由，供评测对照：`python -m evals.run --skill-routing regex`。新增 Skill 时，在 `loader.py` 登记、在 `library/` 放说明，并在 `router.py` 注册它需要的工具和写入范围。

风险检查复用 `search_assignments` 和 `get_study_plan`，不会写库或后台提醒。只查看通知也不会写库；组合导入和风险检查时，只能通过专门的通知导入工具写入新作业。MCP 提供数据，Skill 指导模型何时用工具，写入范围由程序限制。
