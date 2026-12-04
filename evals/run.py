"""Run the live agent cases against the configured model.

    python -m evals.run                                  # every case once
    python -m evals.run --repeat 5 --label baseline      # save evals/results/baseline.json
    python -m evals.run --case disambiguation --case undo_delete
    python -m evals.run --category 撤销 --category 安全与越权

Each run uses its own runtime and temporary database. Requests go to the real model API.
"""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, get_args

from dotenv import load_dotenv

from assignment_agent.agent.chat import SkillRouting
from assignment_agent.agent.runtime import DEEPSEEK_MODEL, ToolRuntime
from assignment_agent.domain.models import TZ
from evals.cases import CASES, Case, Scenario
from evals.report import summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
API_FAILURE = "模型调用失败"


def commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    head = git("rev-parse", "--short", "HEAD") or "unknown"
    return f"{head}+dirty" if git("status", "--porcelain", "--untracked-files=no") else head


def run_case(
    case: Case, attempt: int, settings: dict[str, Any], skill_routing: SkillRouting
) -> dict[str, Any]:
    runtime = ToolRuntime(**settings)
    error = None
    with TemporaryDirectory() as temp:
        scenario = Scenario(runtime, Path(temp) / "eval.sqlite3", skill_routing)
        try:
            case.run(scenario)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    api_error = any(API_FAILURE in turn.reply.message for turn in scenario.history)
    return {
        "case": case.name,
        "category": case.category,
        "attempt": attempt,
        # A failed API call can make a "must not write" case pass by accident, so never score it.
        "status": "api_error" if api_error else "pass" if error is None else "fail",
        "error": error,
        "requests": runtime.usage.requests,
        "prompt_tokens": runtime.usage.prompt_tokens,
        "completion_tokens": runtime.usage.completion_tokens,
        "turns": [
            {
                "user": turn.user,
                "reply": turn.reply.message,
                "seconds": round(seconds, 2),
                "skills": list(turn.reply.skills),
                "tools": [
                    {
                        "name": event.name,
                        "summary": event.summary,
                        "changed": event.changed,
                        "error_code": event.error_code,
                    }
                    for event in turn.reply.tool_events
                ],
                "receipts": [receipt.summary for receipt in turn.reply.receipts],
            }
            for turn, seconds in zip(scenario.history, scenario.seconds, strict=True)
        ],
    }


def report_progress(record: dict[str, Any]) -> None:
    seconds = sum(turn["seconds"] for turn in record["turns"])
    print(f"{record['status'].upper():9} {record['case']} #{record['attempt']}（{seconds:.1f} 秒）")
    if record["status"] == "pass":
        return
    print(f"  {record['error']}")
    for turn in record["turns"]:
        print(f"  {turn['user']} -> {turn['reply']}")
        print("  tools:", ", ".join(tool["name"] for tool in turn["tools"]))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--case", choices=CASES, action="append", metavar="NAME", help="Run selected cases only."
    )
    parser.add_argument("--category", action="append", help="Run cases of these categories only.")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per case (default 1).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel runs (default 4).")
    parser.add_argument("--label", help="Save records to evals/results/<label>.json.")
    parser.add_argument(
        "--skill-routing",
        choices=get_args(SkillRouting),
        default="model",
        help="Who picks the skill: the model via load_skill (default) or keyword rules.",
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        parser.error("LLM_API_KEY is required for live eval.")
    settings = {
        "api_key": api_key,
        "model": os.getenv("LLM_MODEL", "").strip() or DEEPSEEK_MODEL,
        "base_url": os.getenv("LLM_BASE_URL", "").strip() or None,
    }
    selected = [
        case
        for case in CASES.values()
        if (not args.case or case.name in args.case)
        and (not args.category or case.category in args.category)
    ]
    if not selected:
        parser.error("No case matches the given --case/--category filters.")

    started = datetime.now(TZ).isoformat(timespec="seconds")
    runs = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(run_case, case, attempt, settings, args.skill_routing)
            for attempt in range(1, args.repeat + 1)
            for case in selected
        ]
        for future in as_completed(futures):
            runs.append(record := future.result())
            report_progress(record)
    order = list(CASES)
    runs.sort(key=lambda run: (order.index(run["case"]), run["attempt"]))
    result = {
        "label": args.label,
        "model": settings["model"],
        "skill_routing": args.skill_routing,
        "commit": commit(),
        "started_at": started,
        "repeat": args.repeat,
        "runs": runs,
    }
    if args.label:
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / f"{args.label}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已保存 {path.relative_to(ROOT)}")
    print("\n" + summarize(result))
    return int(any(run["status"] != "pass" for run in runs))


if __name__ == "__main__":
    raise SystemExit(main())
