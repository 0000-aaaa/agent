from assignment_agent.storage.sqlite import TaskStore
from assignment_agent.tools.common import CourseArgs, FindArgs, task_details
from assignment_agent.tools.registry import ToolRegistry, ToolResult

COURSE_RESULT_LIMIT = 5


class AssignmentTools:
    def __init__(self, store: TaskStore):
        self.store = store
        self.registry = ToolRegistry(read_only=True)
        self.registry.register(
            "find_assignment",
            "用课程全名和准确作业名精确查询一项作业，包括原截止时间和是否完成。",
            FindArgs,
            self.find_assignment,
            effect="read",
        )
        self.registry.register(
            "list_course_assignments",
            "只列出指定课程最多 5 项未完成作业的名称。改期时作业简称无法精确匹配，或缺少作业名时使用。",
            CourseArgs,
            self.list_course_assignments,
            effect="read",
        )

    def find_assignment(self, args: FindArgs) -> ToolResult:
        task = self.store.find(args.course, args.title)
        return ToolResult(
            {"assignment": task_details(task) if task else None},
            "找到 1 项作业" if task else "没有精确匹配",
        )

    def list_course_assignments(self, args: CourseArgs) -> ToolResult:
        tasks = self.store.list_pending_for_course(args.course, limit=COURSE_RESULT_LIMIT + 1)
        titles = [task.title for task in tasks[:COURSE_RESULT_LIMIT]]
        truncated = len(tasks) > COURSE_RESULT_LIMIT
        suffix = "（还有其他作业）" if truncated else ""
        return ToolResult(
            {"titles": titles, "truncated": truncated},
            f"返回 {len(titles)} 个未完成作业名称{suffix}",
        )
