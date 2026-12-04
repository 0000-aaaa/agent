"""Let the model load a skill's instructions and tools in the middle of a turn."""

from datetime import datetime
from typing import Literal

from assignment_agent.extensions.mcp.client import CourseNoticeClient
from assignment_agent.extensions.mcp.importer import IMPORT_TOOL, register_notice_tools
from assignment_agent.extensions.mcp.web_search import StudyWebTools
from assignment_agent.extensions.skills.loader import NOTICE_IMPORT, SKILLS, STUDY_SEARCH, Skill
from assignment_agent.tools.chat import ChatTools
from assignment_agent.tools.common import ToolArgs
from assignment_agent.tools.registry import ToolResult, rejected

LOAD_TOOL = "load_skill"


class SkillArgs(ToolArgs):
    skill_id: Literal["notice-import", "weekly-risk", "study-search"]


def catalog() -> str:
    lines = "\n".join(f"- {skill.id}（{skill.title}）：{skill.description}" for skill in SKILLS)
    return (
        "\n\n应用内技能按需加载。请求涉及下列主题时，先调用 load_skill 读取完整说明，"
        f"再使用它提供的工具；与主题无关时不要加载：\n{lines}"
    )


class SkillRouter:
    """Consent for importing and web search is decided by the caller, never by the model."""

    def __init__(
        self,
        tools: ChatTools,
        now: datetime,
        *,
        can_import: bool,
        web: StudyWebTools | None,
        web_pending_only: bool = False,
    ):
        self.tools = tools
        self.now = now
        self.can_import = can_import
        self.web = web
        self.web_pending_only = web_pending_only
        self.loaded: list[Skill] = []
        tools.registry.register(
            LOAD_TOOL,
            "按技能 ID 加载完整说明和配套工具。加载通知或联网技能后，外部内容会进入对话，"
            "本轮只允许该技能许可的写入；用户要求的其他修改请在加载前完成。",
            SkillArgs,
            self.load,
            effect="read",
        )

    def load(self, args: SkillArgs) -> ToolResult:
        skill = next(skill for skill in SKILLS if skill.id == args.skill_id)
        if skill in self.loaded:
            return ToolResult({"skill_id": skill.id, "loaded": True}, f"技能已加载：{skill.title}")
        if skill == STUDY_SEARCH:
            if self.web is None or (self.web_pending_only and NOTICE_IMPORT in self.loaded):
                return rejected(
                    "search_not_requested", "用户没有明确要求联网检索，未加载；需要用户明确说明"
                )
            self._restrict_writes(frozenset())
            self.web.register(self.tools.registry)
        elif skill == NOTICE_IMPORT:
            self._restrict_writes(frozenset({IMPORT_TOOL}) if self.can_import else frozenset())
            client = CourseNoticeClient(self.now)
            register_notice_tools(self.tools, client, can_import=self.can_import)
        self.loaded.append(skill)
        return ToolResult(
            {"skill_id": skill.id, "instructions": skill.instructions()},
            f"已加载技能：{skill.title}",
        )

    def _restrict_writes(self, permitted: frozenset[str]) -> None:
        """Each external skill narrows the turn's writes; a later one can never widen them."""
        allowed = self.tools.allowed_writes
        self.tools.allowed_writes = permitted if allowed is None else allowed & permitted
