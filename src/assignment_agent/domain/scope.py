"""Decide whether a message asks for several assignments at once."""

import re

from assignment_agent.domain.models import identity

# “三个小时”/“两个星期” count time, not assignments, so the classifier needs a real noun.
DURATION = r"(?!\s*(?:小时|钟头|分钟|星期|礼拜|月|天|周|点))"
COUNTED = rf"[两二三四五六七八九十0-9]+\s*(?:[项门条份]|个{DURATION})"
MULTIPLE = re.compile(
    rf"所有|全部|统统|全都|批量|一起|一并|分别|这些|那些|多项|几项|{COUNTED}|每(?:一)?[项门个条]"
)


def permits_multiple_targets(message: str) -> bool:
    """A bare “都” is too common to count; the user has to name a scope or a number.

    Unrecognized phrasings fall back to single-target, which costs one clarifying turn.
    """
    return bool(MULTIPLE.search(identity(message)))
