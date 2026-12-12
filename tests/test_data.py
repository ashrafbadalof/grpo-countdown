import json
import re
from collections import Counter
from pathlib import Path

import pytest

from countdown.data import (
    NUMBER_COUNTS,
    NUMBER_RANGE,
    SPLIT_SIZES,
    TARGET_RANGE,
    generate_splits,
    problem_key,
)
from countdown.solver import solve

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def numbers_used(expr: str) -> Counter:
    return Counter(int(n) for n in re.findall(r"\d+", expr))


def test_generation_is_deterministic() -> None:
    sizes = {"test": 3, "val": 2, "train": 4}
    assert generate_splits(7, sizes) == generate_splits(7, sizes)


def test_problem_key_ignores_order() -> None:
    assert problem_key([25, 3, 7], 35) == problem_key([3, 7, 25], 35)


# The tests below check the generated files in data/.


@pytest.fixture(scope="module")
def splits() -> dict[str, list[dict]]:
    paths = {name: DATA_DIR / f"{name}.jsonl" for name in SPLIT_SIZES}
    if not all(path.exists() for path in paths.values()):
        pytest.skip("data/ splits not generated yet")
    return {
        name: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for name, path in paths.items()
    }


def test_split_sizes(splits: dict[str, list[dict]]) -> None:
    for name, rows in splits.items():
        counts = Counter(len(row["numbers"]) for row in rows)
        assert counts == {n: SPLIT_SIZES[name] for n in NUMBER_COUNTS}, name


def test_problems_are_valid_and_solvable(splits: dict[str, list[dict]]) -> None:
    for rows in splits.values():
        for row in rows:
            numbers, target = row["numbers"], row["target"]
            assert all(NUMBER_RANGE[0] <= n <= NUMBER_RANGE[1] for n in numbers), row["id"]
            assert TARGET_RANGE[0] <= target <= TARGET_RANGE[1], row["id"]
            assert numbers_used(row["solution"]) == Counter(numbers), row["id"]
            assert solve(numbers, target) is not None, row["id"]


def test_no_duplicates_within_or_across_splits(splits: dict[str, list[dict]]) -> None:
    keys = [problem_key(row["numbers"], row["target"]) for rows in splits.values() for row in rows]
    assert len(keys) == len(set(keys))


def test_test_split_matches_seed(splits: dict[str, list[dict]]) -> None:
    """test.jsonl must be exactly what the logged seed produces (it is generated first)."""
    seed = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))["seed"]
    regenerated = generate_splits(seed, {"test": SPLIT_SIZES["test"]})["test"]
    assert splits["test"] == regenerated
