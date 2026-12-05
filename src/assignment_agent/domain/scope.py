"""Decide whether a message asks for several assignments at once."""

import re

from assignment_agent.domain.models import identity

COUNTED = r"[两二三四五六七八九十0-9]+\s*[项门个条份]"
MULTIPLE = re.compile(
    rf"所有|全部|统统|全都|批量|一起|一并|分别|这些|那些|多项|几项|{COUNTED}|每(?:一)?[项门个条]"
)


def permits_multiple_targets(message: str) -> bool:
    """A bare “都” is too common to count; the user has to name a scope or a number."""
    return bool(MULTIPLE.search(identity(message)))
