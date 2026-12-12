from fractions import Fraction

# An intermediate result: its exact value and the expression that produced it.
Item = tuple[Fraction, str]


def solve(numbers: list[int], target: int) -> str | None:
    """Return an expression using every number exactly once that equals target, or None.

    Intermediate results may be negative or fractional; only the final value must
    equal the target.
    """
    items = [(Fraction(n), str(n)) for n in numbers]
    expr = _search(items, Fraction(target))
    if expr is None or len(numbers) == 1:
        return expr
    return expr[1:-1]  # drop the outer parentheses around the whole expression


def _search(items: list[Item], target: Fraction) -> str | None:
    if len(items) == 1:
        value, expr = items[0]
        return expr if value == target else None

    # Combining any two items and recursing covers every ordering and bracketing.
    for i in range(len(items)):
        for j in range(len(items)):
            if i == j:
                continue
            rest = [item for k, item in enumerate(items) if k not in (i, j)]
            for combined in _combine(items[i], items[j], include_commutative=i < j):
                found = _search(rest + [combined], target)
                if found is not None:
                    return found
    return None


def _combine(a: Item, b: Item, include_commutative: bool) -> list[Item]:
    """All results of `a op b`. + and * are only tried for one order of (a, b)."""
    (a_val, a_expr), (b_val, b_expr) = a, b
    results = [(a_val - b_val, f"({a_expr} - {b_expr})")]
    if b_val != 0:
        results.append((a_val / b_val, f"({a_expr} / {b_expr})"))
    if include_commutative:
        results.append((a_val + b_val, f"({a_expr} + {b_expr})"))
        results.append((a_val * b_val, f"({a_expr} * {b_expr})"))
    return results
