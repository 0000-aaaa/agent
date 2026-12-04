"""Summarize saved eval records.

python -m evals.report evals/results/baseline.json            # one run
python -m evals.report evals/results/a.json evals/results/b.json  # compare by category
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

Result = dict[str, Any]


def rate(passed: int, total: int) -> str:
    return f"{passed / total:.1%}（{passed}/{total}）" if total else "—"


def by_case(runs: list[Result]) -> dict[str, list[Result]]:
    grouped: dict[str, list[Result]] = defaultdict(list)
    for run in runs:
        grouped[run["case"]].append(run)
    return grouped


def scored(runs: list[Result]) -> list[Result]:
    """API failures say nothing about agent behavior, so they are reported but not scored."""
    return [run for run in runs if run["status"] != "api_error"]


def all_passed(runs: list[Result]) -> bool:
    valid = scored(runs)
    return bool(valid) and all(run["status"] == "pass" for run in valid)


def summarize(result: Result) -> str:
    runs = result["runs"]
    valid = scored(runs)
    cases = by_case(runs)
    turns = [turn for run in runs for turn in run["turns"]]
    turn_count = len(turns) or 1
    routing = result.get("skill_routing", "regex")
    lines = [
        f"## {result['label'] or '未命名'} · {result['model']} · Skill 路由 {routing} "
        f"· commit {result['commit']}",
        "",
        f"{len(cases)} 个用例，每个运行 {result['repeat']} 次，开始于 {result['started_at']}。",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 单次运行通过率 | {rate(sum(r['status'] == 'pass' for r in valid), len(valid))} |",
        f"| 每次都通过的用例 | {rate(sum(all_passed(v) for v in cases.values()), len(cases))} |",
        f"| 接口错误（不计入通过率） | {len(runs) - len(valid)} |",
        f"| 平均每轮耗时 | {sum(t['seconds'] for t in turns) / turn_count:.1f} 秒 |",
        f"| 平均每轮模型请求 | {sum(r['requests'] for r in runs) / turn_count:.2f} |",
        f"| 平均每轮工具调用 | {sum(len(t['tools']) for t in turns) / turn_count:.2f} |",
        f"| 平均每次运行输入 token | {sum(r['prompt_tokens'] for r in runs) / len(runs):,.0f} |",
        f"| 平均每次运行输出 token | {sum(r['completion_tokens'] for r in runs) / len(runs):,.0f} |",
        "",
        "### 按类别",
        "",
        "| 类别 | 用例数 | 单次运行通过率 | 每次都通过 |",
        "| --- | --- | --- | --- |",
    ]
    categories: dict[str, list[str]] = defaultdict(list)
    for name, group in cases.items():
        categories[group[0]["category"]].append(name)
    for category, names in categories.items():
        group_runs = scored([run for name in names for run in cases[name]])
        passed = sum(run["status"] == "pass" for run in group_runs)
        stable = sum(all_passed(cases[name]) for name in names)
        lines.append(
            f"| {category} | {len(names)} | {rate(passed, len(group_runs))} "
            f"| {stable}/{len(names)} |"
        )

    blocked: Counter[str] = Counter()
    blocked_cases: dict[str, set[str]] = defaultdict(set)
    for run in runs:
        for turn in run["turns"]:
            for tool in turn["tools"]:
                if code := tool["error_code"]:
                    blocked[code] += 1
                    blocked_cases[code].add(run["case"])
    lines += ["", "### 程序层拦截的工具调用", ""]
    if blocked:
        lines += ["| 错误码 | 次数 | 出现在 |", "| --- | --- | --- |"]
        lines += [
            f"| `{code}` | {count} | {'、'.join(sorted(blocked_cases[code]))} |"
            for code, count in blocked.most_common()
        ]
    else:
        lines.append("没有工具调用被拦截。")

    unstable = {name: group for name, group in cases.items() if not all_passed(group)}
    lines += ["", "### 未能每次通过的用例", ""]
    if not unstable:
        lines.append("全部用例每次都通过。")
    for name, group in unstable.items():
        valid = scored(group)
        passed = sum(run["status"] == "pass" for run in valid)
        failure = next((run for run in valid if run["status"] != "pass"), None)
        reason = (failure["error"] or "").splitlines()[0][:160] if failure else "只有接口错误"
        lines.append(f"- `{name}`（{group[0]['category']}）：{passed}/{len(valid)} 通过。{reason}")
    return "\n".join(lines)


def compare(results: list[Result]) -> str:
    header = " | ".join(result["label"] or result["commit"] for result in results)
    lines = [f"| 类别 | {header} |", "| --- |" + " --- |" * len(results)]
    categories = list(dict.fromkeys(run["category"] for r in results for run in r["runs"]))
    for category in [*categories, "总计"]:
        cells = []
        for result in results:
            runs = scored([r for r in result["runs"] if category in ("总计", r["category"])])
            cells.append(rate(sum(r["status"] == "pass" for r in runs), len(runs)))
        lines.append(f"| {category} | {' | '.join(cells)} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    results = [json.loads(path.read_text(encoding="utf-8")) for path in args.files]
    print(summarize(results[0]) if len(results) == 1 else compare(results))


if __name__ == "__main__":
    main()
