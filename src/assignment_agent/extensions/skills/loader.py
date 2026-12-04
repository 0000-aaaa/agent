import re
from dataclasses import dataclass
from importlib.resources import files

from assignment_agent.domain.models import identity


@dataclass(frozen=True)
class Skill:
    id: str
    title: str
    description: str

    def instructions(self) -> str:
        return (
            files("assignment_agent.extensions.skills")
            .joinpath("library", self.id, "SKILL.md")
            .read_text(encoding="utf-8")
        )


NOTICE_IMPORT = Skill(
    "notice-import",
    "课程通知导入",
    "查询老师发布的课程通知（含课程群、公告），读正文，按用户明确要求导入其中的新作业",
)
WEEKLY_RISK = Skill(
    "weekly-risk",
    "本周交付风险检查",
    "结合未完成作业和真实排程，判断本周哪些作业可能来不及完成",
)
STUDY_SEARCH = Skill(
    "study-search",
    "联网复习资料检索",
    "按作业已保存的内容联网搜索复习资料；只有用户明确要求联网时可用",
)
SKILLS = (NOTICE_IMPORT, WEEKLY_RISK, STUDY_SEARCH)
NOTICE_WORD = re.compile(r"通知|公告|/notices\b")
NOTICE_QUERY = re.compile(r"查|看|找|读|有哪些|什么|最近|新发|最新|/notices\b")
IMPORT_REQUEST = re.compile(
    r"(?:帮我|请|给我|替我|自动|直接|就|顺便)[^\n。！？]{0,8}(?:导入|同步|记下来|记下|加到|加入|录入)"
    r"|^(?:/notices\s+import\b|导入|同步|把[^\n。！？]{0,36}(?:导入|记下来|记下|录入))"
)
NO_IMPORT = re.compile(
    r"别|不要|不用|不必|先不|不保存|不写入|禁止|只(?:查|看|列|读)|只是引用|举例|假设|怎么|如何"
)
RISK_QUERY = re.compile(r"/risk\b|风险|来不及|做不完|排不下|赶不及|排满|来得及|能做完")
RISK_WRITE_REQUEST = re.compile(r"(?:帮我|请|先|直接)(?:删除|恢复|撤销|新增|改期|修改|标记)")


def choose_skills(message: str) -> tuple[Skill, ...]:
    text = identity(message)
    selected = []
    if NOTICE_WORD.search(text) and (NOTICE_QUERY.search(text) or IMPORT_REQUEST.search(text)):
        selected.append(NOTICE_IMPORT)
    if RISK_QUERY.search(text) and not RISK_WRITE_REQUEST.search(text):
        selected.append(WEEKLY_RISK)
    return tuple(selected)


def permits_notice_import(message: str) -> bool:
    text = identity(message)
    return bool(IMPORT_REQUEST.search(text) and not NO_IMPORT.search(text))
