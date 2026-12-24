"""Sort the wrong val answers of each run into failure types.

Writes results/failures/summary.json (counts) and examples.txt (random wrong answers to read).
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import median

from countdown.eval import read_jsonl
from countdown.reward import extract_answer, is_correct, parse_equation, strip_restated_target, uses_exactly

# GRPO early, middle and final, plus the last checkpoint of the other models.
RUNS = (
    "base_qwen2.5-1.5b",
    "grpo_main_step50",
    "grpo_main_step200",
    "grpo_main_step400",
    "sft_main_step625",
    "grpo_from_sft_step400",
    "grpo_random_reward_step400",
)
TYPES = ("no_answer", "invalid", "used_target", "wrong_numbers", "wrong_value")


def failure_type(text: str, numbers: list[int], target: int) -> str:
    """The first check the answer fails, in the same order as the reward checks it."""
    if is_correct(text, numbers, target):
        return "correct"
    answer = extract_answer(text)
    if answer is None:
        return "no_answer"
    parsed = parse_equation(strip_restated_target(answer, target))
    if parsed is None:
        return "invalid"
    used = parsed[1]
    if uses_exactly(used, numbers):
        return "wrong_value"
    return "used_target" if target in used and target not in numbers else "wrong_numbers"


def claims_target(text: str, target: int) -> bool:
    """Writes "<equation> = target". In a wrong answer that is a false claim."""
    return re.search(rf"[\d)]\s*=\s*{target}\b", text) is not None


def thinking_mismatch(text: str) -> bool:
    """The last equation in the think block has a different value than the answer."""
    lines = text.split("</think>")[0].strip().splitlines()
    answer = extract_answer(text)
    if not lines or answer is None:
        return False
    thought, final = (parse_equation(s.split("=")[0].strip()) for s in (lines[-1], answer))
    return thought is not None and final is not None and thought[0] != final[0]


def summarize(rows: list[dict]) -> dict:
    """Counts over the greedy answers. rows come from samples_val.jsonl."""
    wrong = [r for r in rows if not is_correct(r["greedy"]["text"], r["numbers"], r["target"])]
    types = Counter(failure_type(r["greedy"]["text"], r["numbers"], r["target"]) for r in wrong)
    distances = []
    for r in wrong:
        if failure_type(r["greedy"]["text"], r["numbers"], r["target"]) == "wrong_value":
            value, _ = parse_equation(strip_restated_target(extract_answer(r["greedy"]["text"]), r["target"]))
            distances.append(abs(float(value) - r["target"]))
    return {
        "num_problems": len(rows),
        "wrong": len(wrong),
        **{t: types[t] for t in TYPES},
        "false_claim": sum(claims_target(r["greedy"]["text"], r["target"]) for r in wrong),
        "thinking_mismatch": sum(thinking_mismatch(r["greedy"]["text"]) for r in wrong),
        "wrong_value_median_distance": round(median(distances), 1) if distances else None,
    }


def example_lines(run: str, rows: list[dict], count: int, seed: int) -> list[str]:
    wrong = [r for r in rows if not is_correct(r["greedy"]["text"], r["numbers"], r["target"])]
    lines = [f"===== {run} ====="]
    for r in random.Random(seed).sample(wrong, min(count, len(wrong))):
        kind = failure_type(r["greedy"]["text"], r["numbers"], r["target"])
        lines += [f"\n[{kind}] {r['id']}  numbers {r['numbers']}  target {r['target']}", r["greedy"]["text"].strip()]
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--examples", type=int, default=15, help="wrong answers per run in examples.txt")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    summary, examples = {}, []
    for run in RUNS:
        rows = read_jsonl(args.results_dir / run / "samples_val.jsonl")
        summary[run] = summarize(rows)
        examples += example_lines(run, rows, args.examples, args.seed)
        print(run, summary[run])

    out = args.results_dir / "failures"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "examples.txt").write_text("\n".join(examples), encoding="utf-8")


if __name__ == "__main__":
    main()
