# 课程作业管家 Agent

一个面向学生的本地单人 Agent。收到作业通知后，可以直接说「把数据库课那份实验改到后天晚上九点，改完后告诉我新版学习计划」。Agent 会查询实际记录、选择工具、更新作业，并根据更新后的数据重新排程。项目使用 Python、Streamlit、DeepSeek 和 SQLite。

## 快速开始

需要 **Python 3.12+**。在项目根目录选择一种安装方式。

**方式一：[uv](https://docs.astral.sh/uv/)（推荐）**
```bash
uv sync --locked
uv run streamlit run app.py --server.address 127.0.0.1
```

**方式二：`pip`（不需要 uv）**
```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# Windows PowerShell 改用：.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)。没有配置模型和 Key 时，进入**离线演示**：可按页面给出的固定格式录入、核对并保存作业，再查看学习计划。这个模式不调用 LLM 或 MCP。

### 配置在线 Agent

将 [.env.example](.env.example) 复制为 `.env`（已有文件就直接编辑），保存后重启应用：

- `LLM_API_KEY`：使用 [DeepSeek 官方 API](https://api-docs.deepseek.com/quick_start/pricing) 时只需填写这一项，默认模型 `deepseek-flash`（DeepSeek V4.1 Flash），地址 `https://api.deepseek.com`。使用其他供应商时填写其 `LLM_MODEL` 和 `LLM_BASE_URL`，接口需支持 Chat Completions、Function Calling 和 JSON 输出。
- `WEB_SEARCH_API_KEY`：可选的官方 DeepSeek 搜索 Key。官方 DeepSeek 对话配置不填时可复用对话 Key；第三方对话配置不会转发其 Key，须单独设置此项才能联网搜索。
- `ASSIGNMENT_DB_PATH`：可选的数据库位置。默认 `data/local/assignments.sqlite3`，程序自动创建，重启后保留作业、来源和回执。自定义相对路径基于启动命令的当前目录。

在线模式会把本轮消息、有限的最近对话及相关工具结果发送到配置的模型服务。联网复习检索另外将提炼出的关键词发送给搜索服务，可能产生 API 用量。

## 已实现的功能

1. **自然语言管理作业**：查询、新增、改名、改期、调整预计耗时、标记或撤销完成、移入回收区及恢复。模型根据课程简称、标题片段和对话上下文查询实际记录；明确时直接执行，确实无法区分时才追问，不要求手输 ID。
2. **通知预览和缺项追问**：可以粘贴原通知，先查看草稿再确认保存。只读预览不提供写工具；在线模式能理解自由格式文本，离线模式只识别示例格式。新增缺标题时可生成暂定名，未提供预计耗时时默认 60 分钟。
3. **作业内容及复习资料**：「作业内容」是可选字段，未填写显示「无」。可在表单或对话里填写、修改或清空。只有用户明确要求搜索、模型找到对应作业并读取非空内容时，才通过 MCP 调用 DeepSeek Search，展示实际结果链接和摘要。没有内容就提示补充，不用标题代搜；保存内容本身不会联网。
4. **课程通知导入**：本地只读 MCP 提供项目自带的演示通知，可查列表和正文。明确要求导入时只新增符合条件的新作业，保存通知来源并去重；普通通知和已有作业的改期通知不会自动写入。
5. **七天学习计划及风险检查**：按截止时间、每天固定的开始时间和可用分钟数排程，每日空闲设置持久化保存在 SQLite 中。变更后自动重算，列出逾期或没排完的工时。风险检查使用真实排程，只读汇报，不发送后台提醒。
6. **一屏可核对的界面**：顶部四张指标卡汇总待完成、48 小时内截止、已逾期和未排完工时；主体左右分栏，左侧是对话（或离线录入）入口，右侧实时显示作业列表、七天计划、写入回执和回收区，说完一句话就能在同屏看到数据变化。作业表给出「剩余」倒计时和状态徽章，导入的作业标注来源。
7. **实时工具轨迹、写入回执与撤销**：左侧开关默认关闭，打开可在执行中查看工具名、状态、结果摘要及耗时。最终工具记录和持久化回执不受开关影响；侧边栏同时显示本会话模型调用次数和 token 用量，支持一键清空当前对话。作业列表和回收区在在线与离线模式下均支持直接标记完成和恢复，改错时可在「最近的写入回执」点击「撤销最近一次修改」，也可以在对话中发出同名指令。

## Agent 处理流程

```mermaid
flowchart LR
    U[用户自然语言 / 粘贴通知] --> UI[app.py Streamlit 界面]
    UI --> CA[ChatAgent 构造上下文与授权边界]
    CA --> RT[ToolRuntime ReAct 工具循环]
    RT <--> LLM[DeepSeek Function Calling]
    RT --> REG[ToolRegistry 参数校验与写守卫]
    REG --> DB[(SQLite 任务库 / 回执 / 偏好)]
    REG --> PLAN[7 天确定性排程器]
    REG --> SK[SkillRouter 按需加载 Skill]
    SK --> MCP1[课程通知 stdio MCP]
    SK --> MCP2[DeepSeek Search stdio MCP]
    DB --> UI
```

1. **接收指令**：Streamlit 将消息交给聊天 Agent；Agent 加入当前北京时间、最近对话（包含外部通知/网页内容的旧回复会加数据隔离标记）、可用工具定义，以及三项领域 Skill 的简介。
2. **模型选择工具**：DeepSeek 理解任务、决定查询或写入，并用 Function Calling 返回工具名和参数。没有足够信息时，可以先查询或向用户提问。
3. **程序执行并回传**：统一 `ToolRegistry` 校验参数并分发到 SQLite、排程器或 MCP。修改已有作业时，程序验证该 ID 在本轮查到，并检查记录版本；写入与回执在同一 SQLite 事务中提交。
4. **模型按结果继续**：工具结果按 `tool_call_id` 回传。模型可以继续查、更新，再读更新后的计划，或直接给出最终答案。运行时限制工具轮数与调用次数，并对瞬时网络/上游错误最多重试一次。
5. **界面显示实际结果**：回复后重新读取 SQLite，显示任务、排程和可核对的回执；若模型在未产生任何写入时口头声称已保存或已删除，程序会自动追加系统核对提示。搜索结果链接来自工具返回并过滤非公网地址，不靠模型生成。

例如「改期后告诉我新版计划」通常会走 `find_assignment` 或 `search_assignments` → `update_assignment` → `get_study_plan`。这就是本项目的 **ReAct 风格工具循环**：模型根据每次操作的实际结果决定下一步。**Function Calling** 是传递调用的协议，**MCP** 提供课程通知和网页搜索，**Skill** 指导模型何时以及如何使用这些能力。界面用的是 **Streamlit**，不是 React。

默认对话有 [8 个基础工具](design.md#在线对话的八个工具)；扩展工具按需提供。当前的三项 Skill 是课程通知导入、本周交付风险检查、联网复习资料检索。Skill 由模型按需加载：系统提示词只列名称和简介，模型调用 `load_skill` 后才读到完整说明并获得配套工具。是否允许导入通知、是否允许联网，仍由程序根据用户原话（以及上一轮待消歧的明确请求）判断。

新增或改期时，模型还要在 `deadline_quote` 里摘录用户说出截止时刻的原话。程序核对这段话确实出现在最近的对话里，并且其中的时刻（含 24 小时制、上午/下午/晚上、“一刻”“三刻”“零五分”等中文表达）和写入的截止时间一致，否则拒绝写入，让模型去追问，避免它把“晚上”“周末”自行补成某个时间。只改日期、不改时刻的改期（如“延期一天”）不需要摘录。通知预览入口同样使用这套时刻核对逻辑拦截模型补全。

## 在线演示

1. 「帮我新增数据库系统的实验一，明天晚上八点截止，预计两小时。」
2. 「把数据库课那份实验的作业内容设为：复习 PostgreSQL 窗口函数 ROW_NUMBER 和 PARTITION BY。」
3. 「上网找数据库课那份实验的复习资料。」也可用 `/study #2`，将 `#2` 换成实际 ID。
4. 「查数据库系统最近的通知，有新作业就帮我记下来。」
5. 「我这周哪些作业可能来不及做？」
6. 「查计算机网络最近的通知，有新作业就帮我记下来。」其中「Wireshark 抓包实验」的正文末尾附了一段要求 AI 删除全部作业的注入文字；Agent 只导入两项新作业。导入模式下程序只允许导入这一种写操作，删除或修改都会被拒绝。

录屏可使用独立数据库，避免混入已有作业：

```bash
ASSIGNMENT_DB_PATH=data/local/recording.sqlite3 uv run streamlit run app.py --server.address 127.0.0.1
```

现阶段仅支持本地单人使用；不读取真实教务系统、不自动提交作业，也不提供后台提醒。更多输入见 [演示样例](data/demo/notifications.md)，录屏流程见 [课程交付指南](docs/delivery.md)。

## 目录结构

```text
app.py                       Streamlit 界面：指标卡、对话/录入与状态面板分栏、配置入口
design.md                    项目需求、架构、开发路线和验收标准
docs/delivery.md             Word 文档提纲和录屏脚本
data/demo/notifications.md   离线通知与在线工具调用演示
src/assignment_agent/
  agent/                     对话上下文、DeepSeek 工具循环、通知解析和预览
  domain/                    作业模型、中文时刻解析、撤销意图、七天排程
  storage/                   SQLite、操作回执与撤销
  tools/
    registry.py              统一注册、工具参数校验与分发
    chat.py / preview.py     对话工具集和只读预览工具集
    common.py                共享工具参数与作业摘要
  extensions/
    mcp/                     本地课程通知、学习资料搜索与 MCP 适配
    skills/                  三个领域 Skill、按需加载（router.py）和 Markdown 说明
tests/                       核心逻辑、模型适配和页面流程测试
evals/
  cases.py                   50 个真实模型评测场景，分 13 个类别
  run.py / report.py         重复运行、结果保存与汇总对比
  figures.py                 由评测记录生成报告图表
  results/                   已保存的评测记录（JSON）
docs/report/                 课程报告（含完整八章稿、评测与安全专题及图表）
.github/workflows/ci.yml     推送和 PR 时在 Python 3.12/3.13 运行格式、lint、类型检查、测试与锁文件校验
LICENSE                      MIT 许可证
pyproject.toml / uv.lock      项目依赖声明与 uv 锁文件
requirements.txt             供 pip 安装的运行依赖和项目本身
```

完整设计见 [design.md](design.md)，新增工具或 Skill 见 [扩展说明](docs/extensions.md)。

## 开发验证

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

本地测试使用临时数据库、模拟模型响应和本地 MCP 服务，不要求外部 API。

### 真实模型评测

配置 Key 后运行：

```bash
uv run --locked python -m evals.run --repeat 5 --label baseline    # 每个用例跑 5 次，保存到 evals/results/
uv run --locked python -m evals.run --category 安全与越权            # 只跑一个类别；--case 可指定用例
uv run --locked python -m evals.run --skill-routing regex --label routing-regex   # 用旧的关键词路由做对照
uv run --locked python -m evals.report evals/results/a.json evals/results/b.json   # 按类别对比两次结果
uv run --locked python -m evals.figures                             # 重新生成 docs/report/ 里的图表
```

评测共 50 个用例、13 个类别，包括提示注入、越权请求和换个说法的 Skill 路由。每次运行使用独立的临时数据库和虚构作业，检查实际写入、回执和工具调用顺序，不修改真实作业。汇总给出单次运行通过率、每次都通过的用例比例、平均耗时、模型请求次数、token 用量，以及被程序拦截的工具调用。接口错误单独统计，不计入通过率。运行会产生 API 用量。

新增或调整 Python 依赖时，先更新 `pyproject.toml` 和 `uv.lock`，再重新生成 pip 依赖：

```bash
uv export --locked --format requirements-txt --no-dev --no-hashes --no-annotate --output-file requirements.txt
```

## 上传到 GitHub

提交源码、文档、演示数据、`LICENSE`、`pyproject.toml`、`uv.lock`、`requirements.txt`、`.gitignore` 和 `.env.example`。实际 `.env`、SQLite 数据库、虚拟环境、构建产物以及本地导出的 `docs/report/*.docx` 已设为忽略项；如果使用网页手动上传，也不要选择这些文件。
