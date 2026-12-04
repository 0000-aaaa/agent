"""Read clock times out of short Chinese phrases such as “明晚八点半” or “23:59 前”."""

import re

from assignment_agent.domain.models import identity

CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
NUMBER = r"[0-9]{1,2}|[零〇一二两三四五六七八九十]{1,3}"
CLOCK = re.compile(
    rf"(?<![0-9])(?P<hour>{NUMBER})\s*"
    rf"(?:[:：](?P<colon>[0-9]{{2}})|[点时](?:(?P<half>半)|(?P<minute>{NUMBER})分?)?|(?:am|pm))"
)
NOON_OR_MIDNIGHT = re.compile(r"中午|正午|午夜")
SPACE_OUTSIDE_NUMBERS = re.compile(r"(?<![0-9])\s+|\s+(?![0-9])")


def compact(text: str) -> str:
    """Normalize text and drop spaces, except the ones that keep two numbers apart."""
    return SPACE_OUTSIDE_NUMBERS.sub("", identity(text))


def to_number(text: str) -> int | None:
    if text.isdigit():
        return int(text)
    if "十" not in text:
        return CHINESE_DIGITS.get(text) if len(text) == 1 else None
    tens, _, ones = text.partition("十")
    tens_value = CHINESE_DIGITS.get(tens) if tens else 1
    ones_value = CHINESE_DIGITS.get(ones) if ones else 0
    if tens_value is None or ones_value is None:
        return None
    return tens_value * 10 + ones_value


def clock_times(text: str) -> set[tuple[int, int]]:
    """Return (hour % 12, minute) pairs; “八点” fits both 08:00 and 20:00, “12点” noon or midnight."""
    found = set()
    for match in CLOCK.finditer(compact(text)):
        hour = to_number(match["hour"])
        minute_text = match["colon"] or match["minute"]
        minute = 30 if match["half"] else to_number(minute_text) if minute_text else 0
        if hour is not None and minute is not None and hour <= 24 and minute <= 59:
            found.add((hour % 12, minute))
    if not found and NOON_OR_MIDNIGHT.search(text):
        found.add((0, 0))
    return found
