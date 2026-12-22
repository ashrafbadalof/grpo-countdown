import ast
import operator
import random
import re
from collections import Counter
from fractions import Fraction

from countdown.prompts import THINK_PREFILL

FORMAT_REWARD = 0.1
MAX_ANSWER_LENGTH = 100

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
# "50 + 25 + 7 - 3 = 79": an equation followed by one restated integer.
TRAILING_EQUALS_RE = re.compile(r"(.+?)\s*=\s*([0-9]+)")
# Checked before parsing: rejects floats, hex (0x10), underscores (1_0), names, "=", unicode.
ALLOWED_CHARS_RE = re.compile(r"[0-9+\-*/() ]+")
FORMAT_RE = re.compile(r"\s*<think>.*</think>\s*<answer>.*</answer>\s*", re.DOTALL)

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def extract_answer(text: str) -> str | None:
    """The stripped contents of the last <answer>...</answer>, or None if there is none."""
    matches = ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else None


def parse_equation(expr: str) -> tuple[Fraction, list[int]] | None:
    """The exact value of expr and the numbers it uses, or None if expr is not allowed.

    Allowed: non-negative integer literals, + - * /, parentheses and spaces.
    Never eval() model output: the expression is only walked as an ast tree.
    """
    if len(expr) > MAX_ANSWER_LENGTH or not ALLOWED_CHARS_RE.fullmatch(expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return None
    numbers: list[int] = []
    value = _evaluate(tree.body, numbers)
    if value is None:
        return None
    return value, numbers


def _evaluate(node: ast.expr, numbers: list[int]) -> Fraction | None:
    """Evaluate an allowed node exactly, appending every literal to numbers."""
    if isinstance(node, ast.Constant) and type(node.value) is int:  # bool is a subclass of int
        numbers.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left = _evaluate(node.left, numbers)
        right = _evaluate(node.right, numbers)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Div) and right == 0:
            return None
        return OPERATORS[type(node.op)](left, right)
    return None  # anything else: unary minus, **, //, names, calls, ...


def uses_exactly(used: list[int], given: list[int]) -> bool:
    """Each given number used exactly once (as a multiset: repeats must match too)."""
    return Counter(used) == Counter(given)


def strip_restated_target(answer: str, target: int) -> str:
    """Drop a trailing "= target"; anything else after "=" is left in and fails parsing.

    Accepted because base models often restate the target (Day 4 samples), and it is
    harmless: only the part before "=" is evaluated and checked.
    """
    match = TRAILING_EQUALS_RE.fullmatch(answer)
    if match and int(match.group(2)) == target:
        return match.group(1)
    return answer


def is_correct(completion: str, numbers: list[int], target: int) -> bool:
    answer = extract_answer(completion)
    if answer is None:
        return False
    parsed = parse_equation(strip_restated_target(answer, target))
    if parsed is None:
        return False
    value, used = parsed
    return value == target and uses_exactly(used, numbers)


def has_valid_format(completion: str) -> bool:
    """<think>...</think> then exactly one <answer>...</answer>, nothing else around them."""
    tag_counts_ok = all(completion.count(tag) == 1 for tag in ("<think>", "</think>", "<answer>", "</answer>"))
    return tag_counts_ok and FORMAT_RE.fullmatch(completion) is not None


def completion_text(completion: str | list[dict]) -> str:
    """TRL passes plain strings, or a list of chat messages when the prompt is conversational."""
    if isinstance(completion, str):
        return completion
    return completion[0]["content"]


# Reward functions in the form GRPOTrainer calls them (checked against TRL 1.19.0): every
# dataset column arrives as a keyword argument, as a list aligned with completions.


def correctness_reward(
    completions: list, numbers: list[list[int]], target: list[int], **kwargs
) -> list[float]:
    return [
        1.0 if is_correct(completion_text(c), n, t) else 0.0
        for c, n, t in zip(completions, numbers, target, strict=True)
    ]


def format_reward(completions: list, **kwargs) -> list[float]:
    """The prompt ends with THINK_PREFILL, so the full reply is the prefill plus the completion."""
    return [
        FORMAT_REWARD if has_valid_format(THINK_PREFILL + completion_text(c)) else 0.0
        for c in completions
    ]


def make_random_reward(seed: int):
    """Day 9 control: a coin flip per answer, ignoring what it says."""
    rng = random.Random(seed)

    def random_reward(completions: list, **kwargs) -> list[float]:
        return [float(rng.random() < 0.5) for _ in completions]

    return random_reward
