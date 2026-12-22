"""GRPO training with LoRA from a YAML config. Writes results/<run_name>/ and pushes checkpoints to the Hub."""

import argparse
import json
import re
import shutil
from pathlib import Path

import yaml
from datasets import Dataset
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError
from peft import LoraConfig
from transformers import AutoTokenizer, PreTrainedTokenizerBase, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from countdown.eval import environment, hub_repo_id, read_jsonl
from countdown.prompts import render_prompt
from countdown.reward import completion_text, correctness_reward, format_reward, make_random_reward

# Written inside the trainer's output_dir, so every checkpoint push to the Hub carries them too.
LOG_FILES = ("train_log.jsonl", "train_samples.jsonl")


# --- Data ----------------------------------------------------------------------


def build_dataset(problems: list[dict], tokenizer: PreTrainedTokenizerBase, chat_template_kwargs: dict | None) -> Dataset:
    """One row per problem. TRL passes the extra columns (numbers, target) to the reward functions."""
    return Dataset.from_list(
        [
            {
                "prompt": render_prompt(tokenizer, p["numbers"], p["target"], chat_template_kwargs),
                "numbers": p["numbers"],
                "target": p["target"],
            }
            for p in problems
        ]
    )


def check_no_extra_bos(tokenizer: PreTrainedTokenizerBase) -> None:
    # TRL tokenizes text prompts with special tokens on. The chat template already added any BOS,
    # so a tokenizer that adds one itself (Llama) would get two. Qwen adds none.
    if tokenizer.bos_token_id is not None and tokenizer("x").input_ids[:1] == [tokenizer.bos_token_id]:
        raise ValueError(f"{tokenizer.name_or_path} adds a BOS token: text prompts would start with two.")


# --- Logging -------------------------------------------------------------------


def append_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


class SampleWriter:
    """Writes every completion of a training step to train_samples.jsonl, on step 1 and every `every` steps."""

    def __init__(self, path: Path, every: int) -> None:
        self.path = path
        self.every = every
        self.last_step: int | None = None

    def write(self, step: int, completions: list, numbers: list, target: list, completion_ids: list, rewards: list) -> None:
        if (step != 1 and step % self.every) or step == self.last_step:
            return
        self.last_step = step
        append_jsonl(
            self.path,
            [
                {
                    "step": step,
                    "numbers": nums,
                    "target": t,
                    "completion": completion_text(c),
                    "tokens": len(ids),
                    "correct": r > 0,
                    "formatted": format_reward([c])[0] > 0,
                }
                for c, nums, t, ids, r in zip(completions, numbers, target, completion_ids, rewards, strict=True)
            ],
        )


def make_correctness_reward(writer: SampleWriter):
    """correctness_reward, plus writing samples: the reward function is where TRL hands over the completions."""

    def correctness(completions, numbers, target, completion_ids, trainer_state, **kwargs) -> list[float]:
        rewards = correctness_reward(completions, numbers, target)
        if trainer_state.is_world_process_zero:
            # global_step counts finished steps, so these completions train step global_step + 1.
            writer.write(trainer_state.global_step + 1, completions, numbers, target, completion_ids, rewards)
        return rewards

    return correctness


class JsonlLogger(TrainerCallback):
    """Appends every metrics line to train_log.jsonl and copies the log files to the run dir at each save."""

    def __init__(self, output_dir: Path, run_dir: Path) -> None:
        self.output_dir = output_dir
        self.run_dir = run_dir

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            append_jsonl(self.output_dir / "train_log.jsonl", [{"step": state.global_step, **logs}])

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            copy_logs(self.output_dir, self.run_dir)


def copy_logs(output_dir: Path, run_dir: Path) -> None:
    for name in LOG_FILES:
        if (output_dir / name).exists():
            shutil.copy(output_dir / name, run_dir / name)


# --- Checkpoints and resume ----------------------------------------------------


def latest_checkpoint_name(repo_files: list[str]) -> str | None:
    """'checkpoint-50' from paths like 'checkpoint-50/adapter_model.safetensors'."""
    steps = {int(m.group(1)) for f in repo_files if (m := re.match(r"checkpoint-(\d+)/", f))}
    return f"checkpoint-{max(steps)}" if steps else None


def download_checkpoint(repo_id: str, output_dir: Path) -> str | None:
    """Fetch the newest checkpoint-N/ and the log files from the Hub: a new Kaggle session starts empty."""
    try:
        name = latest_checkpoint_name(HfApi().list_repo_files(repo_id))
    except RepositoryNotFoundError:
        return None
    if name is None:
        return None
    snapshot_download(repo_id, local_dir=output_dir, allow_patterns=[f"{name}/*", *LOG_FILES])
    return str(output_dir / name)


def find_checkpoint(output_dir: Path, repo_id: str | None) -> str:
    checkpoint = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    if checkpoint is None and repo_id:
        checkpoint = download_checkpoint(repo_id, output_dir)
    if checkpoint is None:
        raise SystemExit(f"--resume: no checkpoint in {output_dir} or on the Hub ({repo_id}).")
    return checkpoint


def checkpoint_step(checkpoint: str) -> int:
    return int(Path(checkpoint).name.removeprefix("checkpoint-"))


def trim_jsonl(path: Path, max_step: int) -> None:
    """Drop lines logged after the checkpoint: those steps are trained (and logged) again."""
    if path.exists():
        kept = [r for r in read_jsonl(path) if r["step"] <= max_step]
        path.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")


def check_fresh_start(output_dir: Path) -> None:
    if output_dir.is_dir() and any(output_dir.iterdir()):
        raise SystemExit(f"{output_dir} is not empty: pass --resume, or use a new run_name.")


# --- Main ----------------------------------------------------------------------


def start_run(description: str | None) -> tuple[argparse.Namespace, dict, Path, Path, str | None, str | None]:
    """Shared by GRPO and SFT: read the config, prepare results/<run_name>/ and find the checkpoint to resume."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--resume", action="store_true", help="continue from the latest checkpoint (local or Hub)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_dir = args.out_dir / cfg["run_name"]
    # Everything the Trainer writes (checkpoints, adapter, tokenizer) stays in trainer/, which git ignores.
    output_dir = run_dir / "trainer"
    repo_id = hub_repo_id(cfg.get("hub_repo"))

    if args.resume:
        checkpoint = find_checkpoint(output_dir, repo_id)
        for name in LOG_FILES:
            trim_jsonl(output_dir / name, checkpoint_step(checkpoint))
        print(f"Resuming from {checkpoint}")
    else:
        check_fresh_start(output_dir)
        checkpoint = None
    output_dir.mkdir(parents=True, exist_ok=True)
    for folder in (run_dir, output_dir):
        shutil.copy(args.config, folder / "config.yaml")
        (folder / "environment.json").write_text(json.dumps(environment(), indent=2) + "\n", encoding="utf-8")
    return args, cfg, run_dir, output_dir, repo_id, checkpoint


def common_settings(cfg: dict, output_dir: Path, repo_id: str | None) -> dict:
    """Trainer settings shared by GRPO and SFT; the rest comes from the config."""
    return {
        "output_dir": str(output_dir),
        "seed": cfg["seed"],
        "data_seed": cfg["seed"],
        "push_to_hub": repo_id is not None,
        "hub_model_id": repo_id,
        # Push every checkpoint as checkpoint-N/: resume uses the newest, val eval compares several.
        "hub_strategy": "all_checkpoints",
        "hub_private_repo": True,
    }


def finish_run(trainer, output_dir: Path, run_dir: Path, repo_id: str | None) -> None:
    trainer.save_model()
    copy_logs(output_dir, run_dir)
    if repo_id:
        trainer.push_to_hub()


def main() -> None:
    args, cfg, run_dir, output_dir, repo_id, checkpoint = start_run(__doc__)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    check_no_extra_bos(tokenizer)
    problems = read_jsonl(args.data_dir / "train.jsonl")[: cfg.get("train_limit")]
    dataset = build_dataset(problems, tokenizer, cfg.get("chat_template_kwargs"))

    writer = SampleWriter(output_dir / "train_samples.jsonl", cfg["sample_every"])
    reward_funcs = [make_correctness_reward(writer), format_reward]
    if cfg.get("random_reward"):
        # Day 9 control. The config sets correctness's weight to 0, so it's still logged but not trained on.
        reward_funcs.append(make_random_reward(cfg["seed"]))
    trainer = GRPOTrainer(
        model=cfg["model_id"],
        reward_funcs=reward_funcs,
        args=GRPOConfig(**common_settings(cfg, output_dir, repo_id), **cfg["grpo"]),
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(**cfg["lora"]),
        callbacks=[JsonlLogger(output_dir, run_dir)],
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    finish_run(trainer, output_dir, run_dir, repo_id)


if __name__ == "__main__":
    main()
