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
    "从演示通知源查询老师发布的课程通知（含课程群、公告）并导入新作业；用户已直接粘贴通知正文或给出完整作业信息时无需加载",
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
QUOTED = re.compile(
    r"""「[^」]*」|『[^』]*』|“[^”]*”|‘[^’]*’|"[^"]*"|(?<![a-zA-Z0-9])'[^']*'(?![a-zA-Z0-9])|`[^`]*`"""
)
CONFIRM_PREFIX = r"(?:(?:好的?|对的?|是的?|可以|行|嗯+|没问题|ok|okay)[，,、。！!\s]+)"
NOTICE_WORD = re.compile(r"通知|公告|/notices\b")
NOTICE_QUERY = re.compile(r"查|看|找|读|有哪些|什么|最近|新发|最新|/notices\b")
IMPORT_ACTION = (
    r"导入|同步(?![查看读]|一[看查])|记下来|记一下|记下|加到|加入|录入|"
    r"保存(?!到(?:网盘|云盘|电脑|手机|桌面))|添加|新增(?!的)"
)
IMPORT_REQUEST = re.compile(
    rf"(?:帮我|请|给我|替我|自动|直接|就|顺便)[^\n。！？!?]{{0,12}}(?:{IMPORT_ACTION})"
    rf"|(?:^|{CONFIRM_PREFIX})(?:/notices\s+import\b|导入|同步(?![查看读]|一[看查])|记下来|记一下|记下|录入|保存(?!到(?:网盘|云盘|电脑|手机|桌面)))"
    rf"|(?:^|[，,、。！!\s]|(?:分别|顺便|帮我|请|给我|替我|直接|就)\s*)把[^\n。！？!?]{{0,36}}(?:{IMPORT_ACTION})"
)
NO_IMPORT = re.compile(
    r"(?<![特分识区类告])别(?!的)|不要|不用|不必|没必要|先不|请勿|(?<![事切])勿|不想|不需要|无需|不得|不允许|暂不"
    r"|不\s*(?:帮我|给我|替我|再|去|直接|顺便)?\s*(?:导入|同步|保存|写入|记下|记了|录入|添加|新增)|禁止"
    r"|只(?:查|看|列|读)(?:通知|公告|列表|正文|一下)?(?:[，,。！？!?\s]*(?:就行|即可|就好|就行了|$))"
    r"|(?:导入|同步|记下来?|保存|录入|添加|新增)了吗"
    r"|只是引用|举例|假设|怎么|如何|算了|取消"
)
ONLY_READ = re.compile(r"只(?:查|看|列|读)")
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


def negates_notice_import(message: str) -> bool:
    text = identity(QUOTED.sub(" ", message))
    return bool(
        NO_IMPORT.search(text) or (ONLY_READ.search(text) and not IMPORT_REQUEST.search(text))
    )


def permits_notice_import(message: str) -> bool:
    text = identity(QUOTED.sub(" ", message))
    return bool(IMPORT_REQUEST.search(text) and not NO_IMPORT.search(text))
