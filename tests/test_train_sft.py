from pathlib import Path

from countdown.eval import read_jsonl
from countdown.reward import FORMAT_REWARD, format_reward, is_correct
from countdown.train_sft import sft_completion


def test_every_sft_target_gets_full_reward() -> None:
    # What SFT teaches must be exactly what the GRPO reward pays for.
    for p in read_jsonl(Path("data/train.jsonl")):
        completion = sft_completion(p["solution"])
        assert is_correct(completion, p["numbers"], p["target"]), p
        assert format_reward([completion]) == [FORMAT_REWARD]
