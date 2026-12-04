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
QUARTERS = {"1": 15, "2": 30, "3": 45, "一": 15, "二": 30, "两": 30, "三": 45}
NON_TWENTY_PREFIX = r"(?<!周)(?<!星期)(?<!礼拜)(?<!实验)(?<!作业)(?<!习题)(?<!任务)(?<!第)"
CHINESE_HOUR = (
    rf"{NON_TWENTY_PREFIX}二十[一二三四]?|十[一二三四五六七八九]?|[零〇一二两三四五六七八九]"
)
HOUR = rf"(?<![0-9])[0-9]{{1,2}}|{CHINESE_HOUR}"
MINUTE = (
    r"[0-5][0-9](?![0-9:：点时月日号年字%]|分钟|小时)"
    r"|[0-9](?=分(?!钟))"
    r"|[一二三四五]?十[一二三四五六七八九]?(?![一二三四五六七八九点时月日号年字%]|分钟|小时)"
    r"|[一二三四五六七八九](?=分(?!钟))"
)
ZERO_MINUTE = r"[零〇](?:[0-9]|[一二三四五六七八九])(?![0-9:：点时月日号年字%]|分钟|小时)"
PERIOD = r"凌晨|清晨|早晨|早上|明早|今早|上午|中午|正午|下午|傍晚|晚上|明晚|今晚|后晚|夜里|深夜|半夜|午夜"
CLOCK = re.compile(
    rf"(?P<period>{PERIOD})?"
    rf"(?:"
    rf"(?<![0-9])(?P<colon_hour>[0-9]{{1,2}})\s*[:：](?P<colon>[0-9]{{2}})(?![0-9月日号年字%]|分钟|小时)\s*(?P<colon_meridiem>(?:am|pm)(?![a-z0-9]))?"
    rf"|(?<![0-9])(?P<meridiem_hour>[0-9]{{1,2}})\s*(?P<meridiem>am|pm)(?![a-z0-9])"
    rf"|(?P<hour>{HOUR})\s*(?:点|时(?![间候段期刻代长效差区钟限机]))"
    rf"(?:(?P<half>半)|(?P<quarter>[123一二两三])刻"
    rf"|(?P<zero_min>{ZERO_MINUTE})分?"
    rf"|(?P<minute>{MINUTE})分?)?"
    rf")"
)
NOON = re.compile(r"中午|正午")
MIDNIGHT = re.compile(r"午夜")
NUMERAL = r"[0-9零〇一二两三四五六七八九十]"
SPACE_OUTSIDE_NUMBERS = re.compile(rf"(?<!{NUMERAL})\s+|\s+(?!{NUMERAL})")


def compact(text: str) -> str:
    """Normalize text and drop spaces, except those keeping adjacent numerals apart."""
    return SPACE_OUTSIDE_NUMBERS.sub("", identity(text))


def to_number(text: str) -> int | None:
    if text.isdigit():
        return int(text)
    if "十" not in text:
        return CHINESE_DIGITS.get(text) if len(text) == 1 else None
    if text.count("十") > 1:
        return None
    tens, _, ones = text.partition("十")
    if tens in ("零", "〇") or ones in ("零", "〇"):
        return None
    tens_value = CHINESE_DIGITS.get(tens) if tens else 1
    ones_value = CHINESE_DIGITS.get(ones) if ones else 0
    if tens_value is None or ones_value is None:
        return None
    return tens_value * 10 + ones_value


def _parse_minute(match: re.Match[str]) -> int | None:
    if match["half"]:
        return 30
    if quarter := match["quarter"]:
        return QUARTERS[quarter]
    if zero_min := match["zero_min"]:
        return to_number(zero_min[1])
    minute_text = match["colon"] or match["minute"]
    return to_number(minute_text) if minute_text else 0


def _expand_hours(
    hour: int, *, period: str | None, meridiem: str | None, explicit_24h: bool
) -> set[int]:
    if hour == 24:
        return set() if meridiem is not None else {0}
    if hour == 0 or 13 <= hour <= 23:
        return set() if meridiem is not None else {hour}
    if meridiem == "am":
        return {0 if hour == 12 else hour}
    if meridiem == "pm":
        return {12 if hour == 12 else hour + 12}
    if period == "凌晨":
        return {0 if hour == 12 else hour}
    if period in {"清晨", "早晨", "早上", "明早", "今早", "上午"}:
        return {hour}
    if period in {"中午", "正午"}:
        if hour in (11, 12):
            return {hour}
        return {hour + 12} if 1 <= hour <= 3 else {hour, hour + 12}
    if period == "下午":
        return {12 if hour == 12 else hour + 12}
    if period in {"傍晚", "晚上", "明晚", "今晚", "后晚", "夜里", "深夜", "半夜", "午夜"}:
        if hour == 12:
            return {0}
        return {hour + 12} if hour >= 5 else {hour, hour + 12}
    if explicit_24h:
        return {hour}
    return {hour % 12, hour % 12 + 12}


def clock_spans(text: str) -> list[tuple[int, int, set[tuple[int, int]]]]:
    """Return (start, end, 24h_times) spans indexed against compact(text)."""
    norm = compact(text)
    spans: list[tuple[int, int, set[tuple[int, int]]]] = []
    for match in CLOCK.finditer(norm):
        hour_text = match["colon_hour"] or match["meridiem_hour"] or match["hour"]
        if hour_text is None:
            continue
        hour = to_number(hour_text)
        minute = 0 if match["meridiem_hour"] else _parse_minute(match)
        if hour is None or minute is None or minute > 59:
            continue
        if hour > 24 or (hour == 24 and minute != 0):
            continue
        meridiem = match["meridiem"] or match["colon_meridiem"]
        explicit_24h = (
            match["colon"] is not None and len(hour_text) == 2 and hour_text.startswith("0")
        )
        hours = _expand_hours(
            hour, period=match["period"], meridiem=meridiem, explicit_24h=explicit_24h
        )
        if hours:
            spans.append((match.start(), match.end(), {(h, minute) for h in hours}))
    for pattern, fallback in ((NOON, (12, 0)), (MIDNIGHT, (0, 0))):
        for match in pattern.finditer(norm):
            if not any(start <= match.start() and match.end() <= end for start, end, _ in spans):
                spans.append((match.start(), match.end(), {fallback}))
    spans.sort(key=lambda item: item[0])
    return spans


def clock_times(text: str) -> set[tuple[int, int]]:
    """Return exact 24-hour (hour, minute) candidates matching clock phrases in text."""
    return {pair for _, _, times in clock_spans(text) for pair in times}
