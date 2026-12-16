import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from countdown.eval import read_jsonl
from countdown.train_grpo import (
    SampleWriter,
    build_dataset,
    check_fresh_start,
    checkpoint_step,
    latest_checkpoint_name,
    make_correctness_reward,
    trim_jsonl,
)

RIGHT = "50 + 29 = 79</think>\n<answer>(25 - 3) * 3 + 13</answer>"
WRONG = "no idea</think>\n<answer>1 + 1</answer>"


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs) -> str:
        return f"<user>{messages[0]['content']}</user><assistant>\n"


def test_build_dataset_keeps_reward_columns() -> None:
    dataset = build_dataset([{"id": "train-0", "numbers": [3, 5, 8], "target": 39, "solution": "x"}], FakeTokenizer(), None)
    row = dataset[0]
    assert row["numbers"] == [3, 5, 8] and row["target"] == 39
    assert row["prompt"].endswith("<assistant>\n<think>\n")


def test_sample_writer_steps(tmp_path: Path) -> None:
    writer = SampleWriter(tmp_path / "s.jsonl", every=5)
    for step in [1, 1, 2, 4, 5, 5, 10]:  # repeats: a step is written once
        writer.write(step, [WRONG], [[1, 2]], [3], [[0] * 7], [0.0])
    assert [r["step"] for r in read_jsonl(tmp_path / "s.jsonl")] == [1, 5, 10]


def test_correctness_reward_writes_samples(tmp_path: Path) -> None:
    writer = SampleWriter(tmp_path / "s.jsonl", every=5)
    reward = make_correctness_reward(writer)
    state = SimpleNamespace(global_step=0, is_world_process_zero=True)
    rewards = reward(
        completions=[RIGHT, WRONG],
        numbers=[[25, 3, 3, 13]] * 2,
        target=[79, 79],
        completion_ids=[[0] * 20, [0] * 9],
        trainer_state=state,
        prompts=["p", "p"],
    )
    assert rewards == [1.0, 0.0]
    records = read_jsonl(tmp_path / "s.jsonl")
    assert [(r["step"], r["correct"], r["formatted"], r["tokens"]) for r in records] == [
        (1, True, True, 20),
        (1, False, True, 9),
    ]


def test_trim_jsonl_drops_steps_after_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    path.write_text("".join(json.dumps({"step": s}) + "\n" for s in [1, 2, 3, 4]), encoding="utf-8")
    trim_jsonl(path, 2)
    assert [r["step"] for r in read_jsonl(path)] == [1, 2]
    trim_jsonl(tmp_path / "missing.jsonl", 2)  # no file: nothing to do


def test_latest_checkpoint_name() -> None:
    files = [
        "README.md",
        "train_log.jsonl",
        "checkpoint-25/adapter_model.safetensors",
        "checkpoint-100/trainer_state.json",  # numeric, not alphabetical: 100 > 75
        "checkpoint-75/trainer_state.json",
    ]
    assert latest_checkpoint_name(files) == "checkpoint-100"
    assert latest_checkpoint_name(["README.md"]) is None


def test_checkpoint_step() -> None:
    assert checkpoint_step("results/run/trainer/checkpoint-25") == 25


def test_fresh_start_refuses_used_dir(tmp_path: Path) -> None:
    check_fresh_start(tmp_path / "new")  # missing dir is fine
    check_fresh_start(tmp_path)  # empty dir is fine
    (tmp_path / "train_log.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        check_fresh_start(tmp_path)
