import json
from fractions import Fraction
from pathlib import Path

import pytest

from countdown.reward import (
    FORMAT_REWARD,
    correctness_reward,
    extract_answer,
    format_reward,
    has_valid_format,
    is_correct,
    make_random_reward,
    parse_equation,
    uses_exactly,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# --- Step 1: extract_answer ---------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<answer>3 * (5 + 8)</answer>", "3 * (5 + 8)"),
        ("<think>try</think><answer>1</answer> then <answer>2</answer>", "2"),  # last one wins
        ("<answer>\n  3 * (5 + 8)\n</answer>", "3 * (5 + 8)"),  # spans lines, stripped
        ("no tags at all", None),
        ("<answer>3 * (5 + 8)", None),  # never closed
        ("<answer></answer>", ""),
    ],
)
def test_extract_answer(text: str, expected: str | None) -> None:
    assert extract_answer(text) == expected


# --- Step 2: parse_equation ---------------------------------------------------


@pytest.mark.parametrize(
    "expr, value, numbers",
    [
        ("50 + 25 + 7 - 3", 79, [50, 25, 7, 3]),
        ("3 * (5 + 8)", 39, [3, 5, 8]),
        ("3 * 5 + 8", 23, [3, 5, 8]),  # precedence without brackets
        ("8 / (3 - 8 / 3)", 24, [8, 3, 8, 3]),  # exact: floats would give 23.999...
        ("9 / 2 * 6", 27, [9, 2, 6]),  # fractional intermediate
        ("(((3)))", 3, [3]),
    ],
)
def test_parse_equation_valid(expr: str, value: int, numbers: list[int]) -> None:
    assert parse_equation(expr) == (Fraction(value), numbers)


@pytest.mark.parametrize(
    "expr",
    [
        "",
        "5 / (3 - 3)",  # division by zero
        "2 ** 3",  # power
        "7 // 2",  # floor division
        "7 % 2",  # modulo: character not allowed
        "-3 + 82",  # unary minus: -3 is not a given number
        "+3 + 76",  # unary plus
        "True + 78",
        "3.0 * 13",
        "0x10 + 3",  # hex literal would parse as 16
        "1_0 * 4",  # underscore literal would parse as 10
        "07 + 3",  # leading zero
        "50+25+7-3 = 79",  # extra text after the equation
        "5 × 8",  # unicode operator
        "5 x 8",
        "abs(-3)",  # function call
        "(3 + 5",  # unbalanced
        "3 +",
        "1" * 101,  # over the length cap
        "(" * 60 + "1" + ")" * 60,  # deep nesting, also over the cap
    ],
)
def test_parse_equation_invalid(expr: str) -> None:
    assert parse_equation(expr) is None


# --- Step 3: uses_exactly -----------------------------------------------------


@pytest.mark.parametrize(
    "used, given, expected",
    [
        ([50, 25, 7, 3], [3, 7, 25, 50], True),  # order doesn't matter
        ([5, 5, 12], [5, 5, 12], True),  # repeated number used twice
        ([5, 12], [5, 5, 12], False),  # repeated number used once
        ([5, 5, 5, 12], [5, 5, 12], False),  # used three times
        ([50, 25, 4], [3, 7, 25, 50], False),  # 4 not given, 3 and 7 unused
        ([50, 25, 7], [3, 7, 25, 50], False),  # 3 missing
        ([50, 50, 25, 7, 3], [3, 7, 25, 50], False),  # 50 reused
    ],
)
def test_uses_exactly(used: list[int], given: list[int], expected: bool) -> None:
    assert uses_exactly(used, given) is expected


# --- Step 4: is_correct -------------------------------------------------------

NUMBERS, TARGET = [3, 7, 25, 50], 79


@pytest.mark.parametrize(
    "completion, expected",
    [
        ("<think>50+25=75, +7=82, -3=79</think>\n<answer>50 + 25 + 7 - 3</answer>", True),
        ("<answer>(50 + 25) - (3 - 7)</answer>", True),  # no think: still correct
        ("<think>...</think><answer>50 + 25 + 4</answer>", False),  # right value, wrong numbers
        ("<think>...</think><answer>50 + 25 + 7 + 3</answer>", False),  # right numbers, wrong value
        # A trailing "= target" is accepted (decided on Day 4 from the base-model samples)...
        ("<think>...</think><answer>50 + 25 + 7 - 3 = 79</answer>", True),
        ("<think>...</think><answer>50 + 25 + 7 - 3=79</answer>", True),
        # ...but only exactly that: the part before "=" must still be correct on its own.
        ("<think>...</think><answer>50 + 25 + 7 - 3 = 80</answer>", False),  # wrong restated target
        ("<think>...</think><answer>50 + 25 + 7 + 3 = 79</answer>", False),  # wrong equation
        ("<think>...</think><answer>50 + 25 + 4 = 79</answer>", False),  # wrong numbers
        ("<think>...</think><answer>79 = 50 + 25 + 7 - 3</answer>", False),  # target on the left
        ("<think>...</think><answer>50 + 25 + 7 - 3 = 79 = 79</answer>", False),
        ("<think>...</think><answer>50 + 25 + 7 - 3 = 76 + 3</answer>", False),
        ("<think>...</think><answer>= 79</answer>", False),
        ("<think>the answer is 50 + 25 + 7 - 3</think>", False),  # no answer tag
        ("<answer>50 + 25 + 7 - 3</answer> <answer>1</answer>", False),  # last answer is judged
    ],
)
def test_is_correct(completion: str, expected: bool) -> None:
    assert is_correct(completion, NUMBERS, TARGET) is expected


# --- Step 5: correctness_reward (TRL interface) -------------------------------


def test_correctness_reward_plain_strings() -> None:
    completions = ["<answer>3 * (5 + 8)</answer>", "<answer>5 * 8 - 3</answer>"]
    rewards = correctness_reward(completions, numbers=[[3, 5, 8]] * 2, target=[39, 39])
    assert rewards == [1.0, 0.0]


def test_correctness_reward_chat_messages() -> None:
    completions = [
        [{"role": "assistant", "content": "<answer>3 * (5 + 8)</answer>"}],
        [{"role": "assistant", "content": "no answer"}],
    ]
    rewards = correctness_reward(
        completions, numbers=[[3, 5, 8]] * 2, target=[39, 39], solution=["ignored"] * 2
    )
    assert rewards == [1.0, 0.0]


# --- Step 6: format ------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<think>reasoning</think>\n<answer>1 + 2</answer>", True),
        ("  <think>\nline\nline\n</think>\n\n<answer>wrong but formatted</answer>\n", True),
        ("<answer>1 + 2</answer>", False),  # no think
        ("<think>a</think><answer>1</answer><answer>2</answer>", False),  # two answers
        ("<think>a</think><think>b</think><answer>1</answer>", False),  # two thinks
        ("<answer>1 + 2</answer><think>a</think>", False),  # wrong order
        ("<think>a</think><answer>1 + 2</answer> and some chatter", False),  # text after answer
        ("Sure! <think>a</think><answer>1 + 2</answer>", False),  # text before think
    ],
)
def test_has_valid_format(text: str, expected: bool) -> None:
    assert has_valid_format(text) is expected


# The prompt ends with THINK_PREFILL, so completions start inside the think block.
@pytest.mark.parametrize(
    "completion, expected",
    [
        ("reasoning</think>\n<answer>1 + 2</answer>", FORMAT_REWARD),
        ("line\nline\n</think>\n\n<answer>wrong but formatted</answer>\n", FORMAT_REWARD),
        ("<answer>1 + 2</answer>", 0.0),  # never closed the think block
        ("<think>again</think><answer>1 + 2</answer>", 0.0),  # second <think> after the prefill
        ("a</think><answer>1</answer><answer>2</answer>", 0.0),  # two answers
        ("a</think> b</think><answer>1</answer>", 0.0),  # think closed twice
        ("<answer>1 + 2</answer></think>", 0.0),  # wrong order
        ("a</think><answer>1 + 2</answer> and some chatter", 0.0),  # text after answer
    ],
)
def test_format_reward(completion: str, expected: float) -> None:
    assert format_reward([completion]) == [expected]


# --- Step 7: the reward accepts every solver solution -------------------------


def test_reward_accepts_solver_solutions() -> None:
    """The solver and the reward must agree on what 'correct' means. Val only: test is frozen."""
    rows = [json.loads(line) for line in (DATA_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        completion = f"<think>...</think><answer>{row['solution']}</answer>"
        assert is_correct(completion, row["numbers"], row["target"]), row["id"]


# --- Random-reward control (Day 9) ---------------------------------------------


def test_random_reward() -> None:
    """Only 0 or 1, about half of each, ignores the answer, and the same seed repeats."""
    rewards = make_random_reward(seed=1)(["anything"] * 1000)
    assert set(rewards) == {0.0, 1.0}
    assert 400 < sum(rewards) < 600
    assert make_random_reward(seed=1)(["other"] * 1000) == rewards
    assert make_random_reward(seed=2)(["anything"] * 1000) != rewards
