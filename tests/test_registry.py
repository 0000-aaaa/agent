import pytest

from assignment_agent.storage.sqlite import TaskStore
from assignment_agent.tools.common import CourseArgs
from assignment_agent.tools.preview import AssignmentTools
from assignment_agent.tools.registry import ToolRegistry, ToolResult, rejected


def test_registration_defines_schema_and_dispatches_validated_arguments():
    registry = ToolRegistry()
    seen = []

    def handler(args: CourseArgs) -> ToolResult:
        seen.append(args.course)
        return ToolResult({"course": args.course}, "查询成功")

    registry.register("course", "读取课程", CourseArgs, handler, effect="read")
    [definition] = registry.definitions()
    assert definition["function"]["name"] == "course"
    assert definition["function"]["parameters"]["required"] == ["course"]
    for bad in ("{}", '{"course": "数学", "extra": 1}', "not JSON"):
        assert registry.dispatch("course", bad)[0]["error"] == "invalid_arguments"
    assert not seen

    data, event = registry.dispatch("course", '{"course": " 数学 "}')
    assert data == {"course": "数学"} and seen == ["数学"]
    assert event.name == "course" and event.summary == "查询成功" and not event.changed
    with pytest.raises(ValueError, match="already registered"):
        registry.register("course", "重复注册", CourseArgs, handler, effect="read")


def test_registry_guard_blocks_only_writes():
    registry = ToolRegistry(write_guard=lambda _: rejected("denied", "未授权"))

    def write(_args: CourseArgs) -> ToolResult:
        pytest.fail("guarded handler should not run")

    registry.register("write", "写", CourseArgs, write, effect="write")
    registry.register(
        "read",
        "读",
        CourseArgs,
        lambda args: ToolResult({"course": args.course}, "已读"),
        effect="read",
    )
    assert registry.dispatch("write", '{"course":"数学"}')[0]["error"] == "denied"
    assert registry.dispatch("read", '{"course":"数学"}')[0] == {"course": "数学"}


def test_preview_registry_advertises_only_reads_and_rejects_writes(tmp_path):
    preview = AssignmentTools(TaskStore(tmp_path / "demo.sqlite3")).registry
    assert {tool["function"]["name"] for tool in preview.definitions()} == {
        "find_assignment",
        "list_course_assignments",
    }

    def write(_args: CourseArgs) -> ToolResult:
        pytest.fail("a write tool must never reach the preview registry")

    with pytest.raises(ValueError, match="read-only"):
        preview.register("create_assignment", "写", CourseArgs, write, effect="write")
    assert preview.dispatch("create_assignment", '{"course":"数学"}')[0]["error"] == "unknown_tool"
