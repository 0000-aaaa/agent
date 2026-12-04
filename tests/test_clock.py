import pytest

from assignment_agent.domain.clock import clock_times, compact


@pytest.mark.parametrize(
    ("text", "times"),
    [
        ("明晚八点", {(8, 0)}),
        ("八点半", {(8, 30)}),
        ("8点30分", {(8, 30)}),
        ("23:59 前", {(11, 59)}),
        ("23：59", {(11, 59)}),
        ("二十三点五十九分", {(11, 59)}),
        ("12 08 0点前", {(0, 0)}),
        ("下午3点", {(3, 0)}),
        ("十八点", {(6, 0)}),
        ("十二点", {(0, 0)}),
        ("中午", {(0, 0)}),
        ("8pm", {(8, 0)}),
        ("后天晚上", set()),
        ("12月8日", set()),
        ("两小时", set()),
        ("预计3小时", set()),
        ("24小时内", set()),
    ],
)
def test_clock_times_read_hour_and_minute_on_a_twelve_hour_dial(text, times):
    assert clock_times(text) == times


def test_compact_keeps_only_the_spaces_between_numbers():
    assert compact("0 点") == "0点"
    assert compact("12 08 0点前") == "12 08 0点前"
    assert compact("12 月 12 日晚上十点") == "12月12日晚上十点"
