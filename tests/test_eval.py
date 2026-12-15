import pytest

from countdown.eval import check_split_allowed, compute_metrics


def completion(correct: bool, formatted: bool = True, tokens: int = 10, truncated: bool = False) -> dict:
    return {"text": "", "tokens": tokens, "truncated": truncated, "correct": correct, "formatted": formatted}


def record(numbers: list[int], greedy: dict, samples: list[dict]) -> dict:
    return {"id": "x", "numbers": numbers, "target": 1, "greedy": greedy, "samples": samples, "seconds": 2.0}


def test_metrics() -> None:
    records = [
        record([1, 2, 3], completion(True, tokens=10), [completion(True), completion(False)]),  # mixed
        record([1, 2, 3, 4], completion(False, formatted=False, tokens=30, truncated=True),
               [completion(False), completion(False)]),  # all wrong
    ]
    m = compute_metrics(records, pass_k=2)
    assert m["accuracy"] == 0.5
    assert m["accuracy_3"] == 1.0 and m["accuracy_4"] == 0.0
    assert m["format_rate"] == 0.5
    assert m["mean_tokens"] == 20
    assert m["truncation_rate"] == 0.5
    assert m["pass@2"] == 0.5
    assert m["mixed_group_rate"] == 0.5
    assert m["sample_accuracy"] == 0.25


def test_test_split_needs_final_flag() -> None:
    with pytest.raises(SystemExit):
        check_split_allowed("test", final=False)
    check_split_allowed("test", final=True)
    check_split_allowed("val", final=False)
