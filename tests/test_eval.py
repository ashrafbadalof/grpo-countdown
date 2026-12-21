import json
from pathlib import Path

import pytest

from countdown.eval import adapter_path, check_split_allowed, checkpoint_runs, compute_metrics, rescore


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


def test_rescore_regrades_saved_text(tmp_path: Path) -> None:
    text = "...</think>\n<answer>3 * (5 + 8) = 39</answer>"  # accepted since Day 4
    stale = {"text": text, "tokens": 9, "truncated": False, "correct": False, "formatted": True}
    row = {"id": "x", "numbers": [3, 5, 8], "target": 39, "greedy": stale, "samples": [stale], "seconds": 1.0}
    (tmp_path / "samples_val.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    old = {"split": "val", "accuracy": 0.0, "config": {"pass_k": 1}, "environment": {"gpu": "Tesla T4"}}
    (tmp_path / "metrics_val.json").write_text(json.dumps(old), encoding="utf-8")

    m = rescore(tmp_path, "val")
    assert m["accuracy"] == 1.0 and m["pass@1"] == 1.0
    assert m["environment"] == {"gpu": "Tesla T4"} and m["rescored"] is True
    saved = json.loads((tmp_path / "samples_val.jsonl").read_text(encoding="utf-8"))
    assert saved["greedy"]["correct"] is True


def test_checkpoint_runs() -> None:
    base = {"run_name": "base_qwen2.5-1.5b"}
    assert checkpoint_runs(base) == [base]
    runs = checkpoint_runs({"run_name": "grpo_main", "checkpoints": [50, 100]})
    assert [(r["run_name"], r["checkpoint"]) for r in runs] == [("grpo_main_step50", 50), ("grpo_main_step100", 100)]


def test_adapter_path_from_local_dir(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-25").mkdir()
    (tmp_path / "checkpoint-25" / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert adapter_path(str(tmp_path), 25) == str(tmp_path / "checkpoint-25")
    with pytest.raises(SystemExit):
        adapter_path(str(tmp_path), 50)  # not there: fail clearly instead of inside vLLM
