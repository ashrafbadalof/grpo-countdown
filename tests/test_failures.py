import pytest

from countdown.failures import claims_target, failure_type, thinking_mismatch

NUMBERS = [17, 11, 35]
TARGET = 63


@pytest.mark.parametrize(
    "text, expected",
    [
        ("17 - 11\n</think>", "no_answer"),
        ("</think><answer>numbers[0] + 1</answer>", "invalid"),
        ("</think><answer>17 + 11 + 35 = 64</answer>", "invalid"),  # restates another number
        ("</think><answer>(17 - 11) * 35 - 63</answer>", "used_target"),
        ("</think><answer>17 + 11</answer>", "wrong_numbers"),
        ("</think><answer>17 + 11 - 35</answer>", "wrong_value"),
        ("</think><answer>17 + 11 - 35 = 63</answer>", "wrong_value"),
        ("</think><answer>17 + 11 + 35</answer>", "correct"),
    ],
)
def test_failure_type(text: str, expected: str) -> None:
    assert failure_type(text, NUMBERS, TARGET) == expected


def test_target_that_is_also_a_given_number() -> None:
    """Then it's just a given number: used once is fine, used twice is wrong numbers."""
    assert failure_type("<answer>3 * 3 + 73</answer>", [3, 3, 73], 73) == "wrong_value"
    assert failure_type("<answer>73 - (73 - 3)</answer>", [3, 3, 73], 73) == "wrong_numbers"


def test_claims_target() -> None:
    assert claims_target("17 - 11 + 35 = 63\n</think>", 63)
    assert claims_target("<answer>(17 - 11) = 63</answer>", 63)
    assert not claims_target("17 - 11 + 35 = 41\n</think>", 63)
    assert not claims_target("17 * 35 = 630\n</think>", 63)
    assert not claims_target("target = 63\n</think>", 63)


def test_thinking_mismatch() -> None:
    assert thinking_mismatch("17 - 11 + 35\n</think>\n<answer>17 + 11 - 35</answer>")
    assert not thinking_mismatch("17 - 11 = 6\n6 + 35 = 63\n</think>\n<answer>(17 - 11) + 35</answer>")
    assert not thinking_mismatch("let me try\n</think>\n<answer>17 + 11</answer>")  # no equation to compare
    assert not thinking_mismatch("</think>\n<answer>17 + 11</answer>")
