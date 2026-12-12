import re
from collections import Counter

import pytest

from countdown.solver import solve


def numbers_used(expr: str) -> Counter:
    return Counter(int(n) for n in re.findall(r"\d+", expr))


@pytest.mark.parametrize(
    "numbers, target",
    [
        ([3, 5, 8], 39),
        ([4, 9, 12], 24),
        ([1, 3, 4, 6], 24),  # only solvable via a fraction: 6 / (1 - 3/4)
        ([3, 3, 8, 8], 24),  # 8 / (3 - 8/3): floats give 23.999..., so this needs exact arithmetic
        ([5, 5, 12], 22),  # repeated number must be used twice
        ([3, 7, 25, 50], 79),
    ],
)
def test_solvable(numbers: list[int], target: int) -> None:
    expr = solve(numbers, target)
    assert expr is not None
    assert numbers_used(expr) == Counter(numbers)


def test_unsolvable_returns_none() -> None:
    assert solve([1, 1, 1], 100) is None


def test_deterministic() -> None:
    assert solve([3, 7, 25, 50], 79) == solve([3, 7, 25, 50], 79)
