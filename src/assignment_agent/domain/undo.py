import re

from assignment_agent.domain.models import identity


def requests_undo(message: str) -> bool:
    """Recognize the global undo command; it does not select a task."""
    return bool(
        re.fullmatch(
            r"(?:(?:请|帮我|请帮我|麻烦你?)\s*)?(?:undo|撤销|撤回|取消)"
            r"(?:\s*(?:最近一次|刚才(?:的|那次)?|上一步|上一条)(?:的)?(?:操作|修改|改动|变更|改期|删除|新增)?"
            r"|\s*(?:上次)(?:操作|修改|改动|变更|改期|删除|新增)?)?[。！!\s]*",
            identity(message),
        )
    )
