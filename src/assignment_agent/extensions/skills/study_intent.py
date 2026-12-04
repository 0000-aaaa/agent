import re

from assignment_agent.domain.models import identity

WEB = r"联网|上网|网上|网络上|互联网|web"
SEARCH = r"搜索|搜(?:索|一下|一搜)?|查找|查阅|查(?:一查|一下)?|找(?:一找|一下)?|检索"
MATERIAL = r"复习|学习资料|资料|参考文献|教程|教材|讲义|官方文档"
CONTENT_FIELD = r"作业内容|作业说明|内容|题目"
CONTENT_BODY = re.compile(
    rf"(?:{CONTENT_FIELD})\s*(?:(?:设为|改为|更新为|设置为|修改为|补充为|写为|写成|为|是)\s*[:：]?|[:：])"
)
QUOTED = re.compile(
    r"""「[^」]*」|『[^』]*』|“[^”]*”|‘[^’]*’|"[^"]*"|(?<![a-zA-Z0-9])'[^']*'(?![a-zA-Z0-9])|`[^`]*`"""
)
NO_WEB = re.compile(
    rf"(?:不要|别|不用|不必|先不|禁止|无需|不得|不允许|不需要|不想|不)\s*(?:帮我|再|去)?\s*(?:{WEB}|{SEARCH})"
    r"|只(?:用|看|查|从)(?:离线|本地|已有|现有)|假设|只引用|只是引用|举例|(?:如何|怎么|是否支持|怎么才能)上网"
    r"|算了|取消|不用了|不要了|先不用|不找了|不搜了"
)


def content_instruction_header(message: str) -> str:
    """Keep content payload out of target and web-intent parsing."""
    match = CONTENT_BODY.search(message)
    return message[: match.end()] if match else message


def negates_study_search(message: str) -> bool:
    return bool(NO_WEB.search(identity(QUOTED.sub(" ", message))))


def requests_study_search(message: str) -> bool:
    text = identity(QUOTED.sub(" ", message))
    if NO_WEB.search(text):
        return False
    if re.match(r"^/study(?:\s|$)", text):
        return True
    return bool(
        re.search(rf"(?:{WEB})[^。！？；!?;]{{0,16}}(?:{SEARCH})", text)
        or re.search(rf"(?:搜索|检索|查找|找找|搜一下)[^。！？；!?;]{{0,32}}(?:{MATERIAL})", text)
        or re.search(
            rf"(?:帮我|请|给我|替我|能否)[^。！？；!?;]{{0,16}}(?:{SEARCH})[^。！？；!?;]{{0,24}}(?:{MATERIAL})",
            text,
        )
    )


def permits_content_edit(message: str) -> bool:
    text = identity(message)
    if re.search(
        r"(?:不要|别|不用|不必|禁止|假设|只是引用)[^。！？；!?;]{0,16}(?:作业内容|内容|题目|说明)",
        text,
    ):
        return False
    return bool(
        re.search(
            r"(?:作业内容|内容|题目|作业说明)\s*(?:是|为|写[成为]|[:：]|改[成为]|设[成为]|补充[成为]|加上)",
            text,
        )
        or re.search(
            r"(?:补充|填写|清空|删除|设置|修改|新增|添加|更新|记为)[^。！？；!?;]{0,20}(?:作业内容|内容|题目|作业说明)",
            text,
        )
    )
