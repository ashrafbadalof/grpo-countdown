import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt

from countdown.eval import read_jsonl

PUZZLES_PER_STEP = 16  # both GRPO and SFT train on 16 puzzles per step
BASE, GRPO, SFT = "#8a8a8a", "#257de0", "#f47230"  # gray reference, then palette slots 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 9,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 2,
})


def solvable_with_plus_minus(numbers: list[int], target: int) -> bool:
    """True if some + / - combination works: parentheses only flip signs, so trying every sign is enough."""
    return any(
        sum(sign * n for sign, n in zip(signs, numbers)) == target and 1 in signs
        for signs in itertools.product((1, -1), repeat=len(numbers))
    )


def rolling_mean(values: list[float], window: int) -> list[float]:
    return [sum(values[max(0, i - window + 1) : i + 1]) / len(values[max(0, i - window + 1) : i + 1]) for i in range(len(values))]


def val_metrics(results: Path, run: str) -> dict:
    return json.loads((results / run / "metrics_val.json").read_text(encoding="utf-8"))


def plot_grpo_training(results: Path, out: Path) -> None:
    """What happened during GRPO training, step by step (training puzzles, sampled answers)."""
    log = [r for r in read_jsonl(results / "grpo_main" / "train_log.jsonl") if "loss" in r]
    steps = [r["step"] for r in log]
    panels = [
        ("Correct answers (share)", [float(r["rewards/correctness/mean"]) for r in log]),
        ("Answer length (tokens)", [float(r["completions/mean_length"]) for r in log]),
        ("Entropy (variety of the model's choices)", [float(r["entropy"]) for r in log]),
        ("Groups that teach (some tries right, some wrong)", [1 - float(r["frac_reward_zero_std"]) for r in log]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
    for ax, (title, values) in zip(axes.flat, panels):
        ax.plot(steps, values, color=GRPO, alpha=0.25, linewidth=1)
        ax.plot(steps, rolling_mean(values, 25), color=GRPO)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel("GRPO training step")
    fig.suptitle("GRPO training on Countdown (thin line: each step; thick line: 25-step average)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "grpo_training.png")
    plt.close(fig)


def plot_val_accuracy(results: Path, out: Path) -> None:
    """Val accuracy of every checkpoint, GRPO vs SFT, starting from the same base model."""
    base = val_metrics(results, "base_qwen2.5-1.5b")
    runs = {
        "GRPO": (GRPO, [val_metrics(results, f"grpo_main_step{s}") for s in range(50, 401, 50)]),
        "SFT": (SFT, [val_metrics(results, f"sft_main_step{s}") for s in range(125, 626, 125)]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, key, title in zip(axes, ["accuracy", "pass@8"], ["Accuracy (first answer)", "pass@8 (at least 1 of 8 tries right)"]):
        for name, (color, metrics) in runs.items():
            x = [0] + [m["config"]["checkpoint"] * PUZZLES_PER_STEP / 1000 for m in metrics]
            y = [base[key]] + [m[key] for m in metrics]
            ax.plot(x, y, color=color, marker="o", markersize=5, markeredgecolor="white", label=name)
            ax.annotate(f"{name} {y[-1]:.0%}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT)
        ax.annotate(f"base {base[key]:.1%}", (0, base[key]), xytext=(6, -10), textcoords="offset points", color=MUTED)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Training puzzles seen (thousands)")
        ax.set_xlim(-0.3, 12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Val accuracy (200 puzzles) of each saved checkpoint", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "val_accuracy.png")
    plt.close(fig)


def plot_shortcut(results: Path, out: Path) -> None:
    """Val accuracy split by whether a puzzle can be solved with + and - alone."""
    runs = [("base", BASE, "base_qwen2.5-1.5b"), ("GRPO", GRPO, "grpo_main_step400"), ("SFT", SFT, "sft_main_step625")]
    problems = read_jsonl(results / runs[0][2] / "samples_val.jsonl")
    easy = {p["id"] for p in problems if solvable_with_plus_minus(p["numbers"], p["target"])}
    groups = [f"Solvable with + and − only ({len(easy)} puzzles)", f"Needs * or / ({len(problems) - len(easy)} puzzles)"]

    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.26
    for i, (name, color, run) in enumerate(runs):
        records = read_jsonl(results / run / "samples_val.jsonl")
        scores = [
            sum(r["greedy"]["correct"] for r in records if (r["id"] in easy) == in_easy)
            / sum((r["id"] in easy) == in_easy for r in records)
            for in_easy in (True, False)
        ]
        x = [g + (i - 1) * width for g in range(2)]
        ax.bar(x, scores, width, color=color, edgecolor="white", linewidth=2, label=name)
        for xi, s in zip(x, scores):
            ax.annotate(f"{s:.0%}", (xi, s), xytext=(0, 3), textcoords="offset points", ha="center", color=TEXT)
    ax.set_xticks(range(2), groups)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(frameon=False, ncols=3, loc="upper right")
    ax.set_title("Val accuracy (first answer) by puzzle type: GRPO step 400, SFT step 625", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "shortcut.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_grpo_training(args.results_dir, args.out_dir)
    plot_val_accuracy(args.results_dir, args.out_dir)
    plot_shortcut(args.results_dir, args.out_dir)
    print(f"Wrote 3 charts to {args.out_dir}")


if __name__ == "__main__":
    main()
