import argparse
import json
import random
from pathlib import Path

from countdown.solver import solve

NUMBER_RANGE = (1, 100)
TARGET_RANGE = (1, 100)
NUMBER_COUNTS = (3, 4)
# Problems per number count in each split. Test is generated first, so its contents
# depend only on the seed, never on the sizes of the other splits.
SPLIT_SIZES = {"test": 250, "val": 100, "train": 5000}

Key = tuple[tuple[int, ...], int]


def problem_key(numbers: list[int], target: int) -> Key:
    """Same numbers in any order with the same target count as one problem."""
    return tuple(sorted(numbers)), target


def generate_problem(n: int, rng: random.Random) -> dict:
    """Draw n numbers and a target uniformly until the puzzle is solvable."""
    while True:
        numbers = [rng.randint(*NUMBER_RANGE) for _ in range(n)]
        target = rng.randint(*TARGET_RANGE)
        solution = solve(numbers, target)
        if solution is not None:
            return {"numbers": numbers, "target": target, "solution": solution}


def generate_split(name: str, per_count: int, rng: random.Random, seen: set[Key]) -> list[dict]:
    """per_count new problems for each number count, skipping any key already in seen."""
    problems = []
    for n in NUMBER_COUNTS:
        added = 0
        while added < per_count:
            problem = generate_problem(n, rng)
            key = problem_key(problem["numbers"], problem["target"])
            if key in seen:
                continue
            seen.add(key)
            problems.append(problem)
            added += 1
    rng.shuffle(problems)
    return [{"id": f"{name}-{i:05d}", **problem} for i, problem in enumerate(problems)]


def generate_splits(seed: int, split_sizes: dict[str, int] = SPLIT_SIZES) -> dict[str, list[dict]]:
    """All splits from one seeded RNG, in the order of split_sizes, with no shared problems."""
    rng = random.Random(seed)
    seen: set[Key] = set()
    return {name: generate_split(name, size, rng, seen) for name, size in split_sizes.items()}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    # The test set is frozen once written: never overwrite existing splits.
    existing = [args.out_dir / f"{name}.jsonl" for name in SPLIT_SIZES]
    existing = [path for path in existing if path.exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite existing splits: {[str(p) for p in existing]}")

    splits = generate_splits(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(args.out_dir / f"{name}.jsonl", rows)

    meta = {
        "seed": args.seed,
        "number_range": NUMBER_RANGE,
        "target_range": TARGET_RANGE,
        "number_counts": NUMBER_COUNTS,
        "per_number_count": SPLIT_SIZES,
        "target_method": "uniform target in range, kept if the solver finds a solution",
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} problems")


if __name__ == "__main__":
    main()
