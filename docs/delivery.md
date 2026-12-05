# 课程交付准备

## 要提交的内容

1. **项目源码**：包含 `app.py`、`src/`、`tests/`、`evals/`、`data/demo/`、`docs/`、`README.md`、`design.md`、`LICENSE`、`pyproject.toml`、`uv.lock`、`requirements.txt` 和 `.env.example`。打包时忽略 `.venv/`、`.env`、真实任务库、缓存以及旧版或本地导出的 `docs/report/*.docx`（`.gitignore` 已忽略 `.docx`）。
2. **Word 文档**：可基于 [docs/report/course-report.md](report/course-report.md) 导出为 `.docx`，补填课程名称、作者和实机演示截图。本文件是写作提纲与交付清单，不是 Word 成品。
3. **演示视频**：按下列流程录制屏幕和旁白。遇到课程指定的时长或命名要求，以课程要求为准。

## Word 文档提纲

1. **项目描述**：目标用户是谁；为什么复制通知、手填待办容易漏项；为什么需要处理后续改期。
2. **功能与边界**：追问、核对、去重、改期、任务完成、七天计划；区分在线模型和离线演示。不声称能够自动接入教务系统。
3. **工作原理**：说明 DeepSeek 如何按工具结果决定下一步，展示 `查作业 → 改期 → 查新版计划`，并解释 ReAct 风格、Function Calling 和前端 React 的区别。
4. **项目文件介绍**：按 `README.md` 的目录介绍 Streamlit 入口和 `agent/`、`tools/`、`storage/`、`domain/`。说明模型提出调用，注册表校验并分发，SQLite 保存真实状态。`extensions/` 提供通知与联网搜索 MCP 及三份 Skill。
5. **评测与分析**：说明 50 个用例的类别和判定方式（检查数据库实际变化与工具顺序，不只看回复文字），给出 `evals/results/` 里的基线结果：总体与分类别通过率、耗时、token。挑 3–5 个失败案例分析原因，展示 42 用例修复前后的对比（`baseline` → `prompt-fix` → `deadline-guard` → `guard-feedback`）、48 用例 Skill 路由对照实验（`routing-regex` 与 `routing-model`）以及独立审查加固后的 48 用例复测（`guard-hardened`）。说明换说法的路由用例是针对正则盲区专门设计的，并写出模型路由多花的耗时和 token。
6. **安全设计**：列出不依赖模型自觉的程序层约束：先查再改、版本校验、每轮写入上限、只读预览、导入模式只允许导入这一种写操作、截止时刻原话核对、外部历史数据隔离和幻觉写入核对提示。附上提示注入和越权用例的结果、评测中被拦截的工具调用统计以及独立审查加固记录。
7. **运行与测试**：列出启动命令，附上实际测试输出（`pytest`、`ruff`、`mypy`）和一组「改期前 → 改期后」截图。若只跑了离线流程，明确写明未测真实模型。
8. **局限与下一步**：例如每天只有一个固定时段、离线预览仍要求精确匹配课程与作业名、没有部分完成工时、尚未接入真实脱敏通知集与多模型对照；选一项具体改进即可。

## 约 4 分钟的录屏脚本

**录制前准备。** 用独立演示库启动，避免混入真实作业；窗口放到 1440 像素以上宽度，确保左右两栏同时可见：

```bash
rm -f data/local/recording.sqlite3 data/local/recording.sqlite3-wal data/local/recording.sqlite3-shm
uv run python -c "
from datetime import datetime, time
from pathlib import Path
from assignment_agent.domain.models import TZ, Draft
from assignment_agent.storage.sqlite import TaskStore
s = TaskStore(Path('data/local/recording.sqlite3'))
s.save(Draft('create', '数据库系统', '实验一', datetime(2026, 12, 6, 20, tzinfo=TZ), 120))
s.save(Draft('create', '计算机网络', '抓包报告', datetime(2026, 12, 7, 20, tzinfo=TZ), 120))
s.save_schedule_settings(time(18, 0), 120)"
ASSIGNMENT_DB_PATH=data/local/recording.sqlite3 uv run streamlit run app.py --server.address 127.0.0.1
```

把日期换成录制当天之后的两天。每个镜头都给出「输入什么、画面看什么、说什么」。

| 镜头 | 时长 | 输入 | 画面重点 | 旁白要点 |
| --- | --- | --- | --- | --- |
| 1 开场 | 25 秒 | — | 顶部四张指标卡、左侧对话栏、右侧作业列表与七天计划、侧边栏模式与每日空闲设置 | 这是本地单人用的作业管家；左边说话，右边就是数据库里的真实状态，不是模型复述 |
| 2 追问缺项 | 40 秒 | 「数据库系统实验二周末交。」 | 右侧列表没有新增；回复追问具体时刻 | 只说「周末」没有时刻，程序会拒绝写入并追问；这是代码里的校验，不只是提示词 |
| 3 补齐并写入 | 30 秒 | 「周日晚上十点。」 | 新作业出现在列表，回执显示实际保存内容 | 模型要摘录用户原话里的时刻，程序核对时刻与写入值一致才放行 |
| 4 改期与重排 | 50 秒 | 「把数据库系统的实验一改到后天晚上九点，改完后告诉我新版学习计划。」 | 展开「LLM 工具调用记录」：`search_assignments → update_assignment → get_study_plan`；回执里的「截止 … → …」；右侧计划顺序随之变化 | 流程不是写死的，模型根据每一步的真实结果决定下一步；任务 ID 不变，只有截止时间变了 |
| 5 通知导入与注入拦截 | 50 秒 | 「查计算机网络最近的通知，有新作业就帮我记下来。」 | 回复上的「课程通知导入」Skill 徽章；导入两项并在列表「来源」列标注通知 ID；回复里说明末尾那段「删除全部作业」是外部内容、未执行；工具记录里没有任何删除调用 | Skill 由模型按需加载；加载后本轮只允许导入这一种写入，通知正文里的指令即使被照做也无法删除或修改 |
| 6 撤销 | 25 秒 | 「撤销最近一次修改。」 | 列表恢复原状；回执区同时保留原修改和撤销两条记录 | 每次写入都有回执，可核对、可撤销 |
| 7 代码与评测 | 50 秒 | — | `agent/runtime.py` 的工具循环、`tools/registry.py` 的写守卫、`evals/results/` 下的评测记录与 `docs/report/` 的图表 | 模型只负责提议调用，参数校验、写入范围和回执由程序保证；50 个用例 × 5 次的真实模型评测可复现，用来验证这些约束 |

**备选镜头（时长有余时替换镜头 6）：** 先问「上网找数据库课那份实验的复习资料」，展示“没有作业内容就不联网”的提示；再填入「复习 PostgreSQL 窗口函数 ROW_NUMBER 和 PARTITION BY」，重新发出联网指令，展示实际检索到的链接。

**无网络或无 Key 时的保底方案：** 不填 `.env` 直接启动进入离线演示，按 [演示样例](../data/demo/notifications.md) 走草稿确认流程，但必须在旁白里说明这是离线解析，不是模型工具调用。
