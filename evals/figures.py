"""Draw the report figures from saved eval records into docs/report/.

python -m evals.figures
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evals" / "results"
OUT = ROOT / "docs" / "report"
ROUTING = "技能路由（换个说法）"
WIDTH = 0.36

Run = dict[str, Any]


def load(label: str) -> list[Run]:
    runs: list[Run] = json.loads((RESULTS / f"{label}.json").read_text(encoding="utf-8"))["runs"]
    return runs


def rate(runs: list[Run], keep: Callable[[Run], bool] = lambda run: True) -> float:
    valid = [run for run in runs if run["status"] != "api_error" and keep(run)]
    return 100 * sum(run["status"] == "pass" for run in valid) / len(valid)


def label_bars(ax: Axes, bars: BarContainer) -> None:
    for bar in bars:
        ax.annotate(
            f"{bar.get_height():.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )


def grouped_bars(
    title: str, groups: list[str], series: list[tuple[str, str, list[float]]], path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    positions = range(len(groups))
    for offset, (name, color, values) in zip((-WIDTH / 2, WIDTH / 2), series, strict=True):
        bars = ax.bar([i + offset for i in positions], values, WIDTH, label=name, color=color)
        label_bars(ax, bars)
    ax.set_xticks(list(positions), groups)
    ax.set_ylabel("单次运行通过率（%）")
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, 125)
    ax.set_title(title)
    ax.legend(loc="upper center", ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    plt.rcParams["font.family"] = [
        "PingFang SC",
        "Heiti SC",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    ]
    OUT.mkdir(parents=True, exist_ok=True)

    versions = {
        "baseline": "基线",
        "prompt-fix": "只改提示词",
        "deadline-guard": "加程序层校验",
        "guard-feedback": "改进错误提示",
    }
    runs = {label: load(label) for label in versions}
    grouped_bars(
        "修复过程：每个版本 42 个用例 × 5 次",
        list(versions.values()),
        [
            ("总体（42 个用例）", "#4C72B0", [rate(runs[label]) for label in versions]),
            (
                "追问缺失信息（5 个用例）",
                "#DD8452",
                [
                    rate(runs[label], lambda r: r["category"] == "追问缺失信息")
                    for label in versions
                ],
            ),
        ],
        OUT / "fig1-fix-progress.png",
    )

    groups: dict[str, Callable[[Run], bool]] = {
        "换说法的路由用例\n（6 个）": lambda r: r["category"] == ROUTING,
        "原有用例\n（42 个）": lambda r: r["category"] != ROUTING,
        "总计\n（48 个）": lambda r: True,
    }
    regex, model = load("routing-regex"), load("routing-model")
    grouped_bars(
        "Skill 路由对照：同一代码版本，48 个用例 × 5 次",
        list(groups),
        [
            ("正则路由", "#8C8C8C", [rate(regex, keep) for keep in groups.values()]),
            ("模型按需加载", "#55A868", [rate(model, keep) for keep in groups.values()]),
        ],
        OUT / "fig2-routing.png",
    )
    print(f"已生成 {OUT.relative_to(ROOT)}/fig1-fix-progress.png 和 fig2-routing.png")


if __name__ == "__main__":
    main()
