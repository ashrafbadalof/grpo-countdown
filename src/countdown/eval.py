"""Generate answers for a split, score them with reward.py and write results/<run_name>/."""

import argparse
import json
import platform
import random
import shutil
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean

import torch
import yaml
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from countdown.prompts import render_prompt
from countdown.reward import format_reward, is_correct

DTYPES = {"float16": torch.float16, "float32": torch.float32}

# A generated completion: {"text": str, "tokens": int, "truncated": bool}.
Completion = dict


# --- Generation backends -------------------------------------------------------
# Both set every sampling option explicitly. Otherwise the model's own generation_config
# fills the gaps (Qwen2.5 ships repetition_penalty=1.1, top_p=0.8, top_k=20).


class HFGenerator:
    """transformers generate(): works anywhere (used locally on Windows), but slow."""

    def __init__(self, cfg: dict, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer
        self.max_new_tokens = cfg["max_new_tokens"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=DTYPES[cfg["dtype"]])
        self.model.to(self.device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])

    def set_adapter(self, path: str, name: str) -> None:
        from peft import PeftModel

        # unload() removes the previous adapter and gives back the untouched base model.
        base = self.model.unload() if isinstance(self.model, PeftModel) else self.model
        self.model = PeftModel.from_pretrained(base, path, adapter_name=name).eval()

    @torch.no_grad()
    def generate(self, prompt_ids: list[list[int]], n: int, temperature: float) -> list[list[Completion]]:
        pad_id = self.tokenizer.pad_token_id
        width = max(len(ids) for ids in prompt_ids)
        # Left padding, so every prompt ends right where generation starts.
        input_ids = torch.tensor([[pad_id] * (width - len(ids)) + ids for ids in prompt_ids])
        attention_mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in prompt_ids])
        # Greedy ignores temperature/top_p/top_k, so they are only passed when sampling.
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
        output = self.model.generate(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device),
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=1.0,
            num_return_sequences=n,
            pad_token_id=pad_id,
            **(sampling if temperature > 0 else {"do_sample": False}),
        )
        completions = [self._completion(row[width:].tolist()) for row in output]
        # generate() returns the n sequences of each prompt next to each other.
        return [completions[i * n : (i + 1) * n] for i in range(len(prompt_ids))]

    def _completion(self, new_ids: list[int]) -> Completion:
        end = next((i + 1 for i, token in enumerate(new_ids) if token in self.eos_ids), None)
        kept = new_ids if end is None else new_ids[:end]
        text = self.tokenizer.decode(kept, skip_special_tokens=True)
        return {"text": text, "tokens": len(kept), "truncated": end is None}


class VLLMGenerator:
    """vLLM: much faster generation, Linux only (Kaggle/Colab)."""

    def __init__(self, cfg: dict) -> None:
        # Imported here, not at the top: vLLM is Linux-only and not installed on Windows.
        from vllm import LLM  # pyright: ignore[reportMissingImports]

        self.max_new_tokens = cfg["max_new_tokens"]
        self.lora_request = None
        self.lora_count = 0
        # enable_lora: apply LoRA adapters at generation time, no merging needed.
        # max_lora_rank: the largest adapter rank to reserve memory for (ours is r=16).
        lora = {"enable_lora": True, "max_lora_rank": cfg["max_lora_rank"]} if cfg.get("adapter_repo") else {}
        self.llm = LLM(
            model=cfg["model_id"],
            dtype=cfg["dtype"],
            seed=cfg["seed"],
            generation_config="vllm",  # ignore the model's sampling defaults
            max_model_len=cfg["max_model_len"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            language_model_only=cfg.get("language_model_only", False),
            **lora,
        )

    def set_adapter(self, path: str, name: str) -> None:
        from vllm.lora.request import LoRARequest  # pyright: ignore[reportMissingImports]

        # vLLM caches adapters by this integer id, so every adapter needs a new one.
        self.lora_count += 1
        self.lora_request = LoRARequest(name, self.lora_count, path)

    def generate(self, prompt_ids: list[list[int]], n: int, temperature: float) -> list[list[Completion]]:
        from vllm import SamplingParams  # pyright: ignore[reportMissingImports]
        from vllm.inputs import TokensPrompt  # pyright: ignore[reportMissingImports]

        params = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            max_tokens=self.max_new_tokens,
        )
        # Token ids, not text: vLLM would otherwise add a second BOS for Llama.
        outputs = self.llm.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids], params, lora_request=self.lora_request
        )
        return [
            [
                {"text": o.text, "tokens": len(o.token_ids), "truncated": o.finish_reason == "length"}
                for o in output.outputs
            ]
            for output in outputs
        ]


def make_generator(cfg: dict, tokenizer: PreTrainedTokenizerBase) -> HFGenerator | VLLMGenerator:
    if cfg["backend"] == "hf":
        return HFGenerator(cfg, tokenizer)
    if cfg["backend"] == "vllm":
        return VLLMGenerator(cfg)
    raise ValueError(f"Unknown backend: {cfg['backend']}")


def load_tokenizer(model_id: str) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# --- Trained checkpoints -------------------------------------------------------


def hub_repo_id(name: str | None) -> str | None:
    """A bare repo name goes under the account of the HF_TOKEN in the environment."""
    if not name:
        return None
    return name if "/" in name else f"{HfApi().whoami()['name']}/{name}"


def checkpoint_runs(cfg: dict) -> list[dict]:
    """One run per checkpoint, written to results/<run_name>_step<N>/; without checkpoints, the base model."""
    if not cfg.get("checkpoints"):
        return [cfg]
    return [{**cfg, "run_name": f"{cfg['run_name']}_step{step}", "checkpoint": step} for step in cfg["checkpoints"]]


def adapter_path(adapter_repo: str, step: int) -> str:
    """A checkpoint's LoRA adapter: from a local trainer dir, or only its adapter files from the Hub."""
    name = f"checkpoint-{step}"
    if Path(adapter_repo).is_dir():
        path = Path(adapter_repo) / name
    else:
        path = Path(snapshot_download(hub_repo_id(adapter_repo), allow_patterns=[f"{name}/adapter_*"])) / name
    # Without this check a missing checkpoint only fails later, inside vLLM, with a confusing error.
    if not (path / "adapter_config.json").exists():
        raise SystemExit(f"{name} not found in {adapter_repo}: no adapter_config.json at {path}")
    return str(path)


# --- Scoring and metrics -------------------------------------------------------


def score_completion(completion: Completion, numbers: list[int], target: int) -> dict:
    text = completion["text"]
    return {
        **completion,
        "correct": is_correct(text, numbers, target),
        "formatted": format_reward([text])[0] > 0,
    }


def rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def compute_metrics(records: list[dict], pass_k: int) -> dict:
    greedy = [r["greedy"] for r in records]
    metrics = {
        "num_problems": len(records),
        "accuracy": rate([g["correct"] for g in greedy]),
        "accuracy_3": rate([r["greedy"]["correct"] for r in records if len(r["numbers"]) == 3]),
        "accuracy_4": rate([r["greedy"]["correct"] for r in records if len(r["numbers"]) == 4]),
        "format_rate": rate([g["formatted"] for g in greedy]),
        "mean_tokens": mean(g["tokens"] for g in greedy) if greedy else None,
        "truncation_rate": rate([g["truncated"] for g in greedy]),
        "seconds_per_problem": mean(r["seconds"] for r in records) if records else None,
    }
    if pass_k:
        counts = [sum(s["correct"] for s in r["samples"]) for r in records]
        samples = [s for r in records for s in r["samples"]]
        metrics[f"pass@{pass_k}"] = rate([c > 0 for c in counts])
        # Groups with some right and some wrong answers: the only ones GRPO can learn from.
        metrics["mixed_group_rate"] = rate([0 < c < pass_k for c in counts])
        metrics["sample_accuracy"] = rate([s["correct"] for s in samples])
        metrics["sample_format_rate"] = rate([s["formatted"] for s in samples])
        metrics["sample_truncation_rate"] = rate([s["truncated"] for s in samples])
    return metrics


def environment() -> dict:
    """Versions and commit for traceability (uv.lock is not committed)."""
    packages = {}
    for name in ("torch", "transformers", "trl", "peft", "vllm"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        repo = Path(__file__).resolve().parent
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True
        ).stdout.strip()
    except FileNotFoundError:
        commit = ""
    return {
        "python": platform.python_version(),
        "packages": packages,
        "git_commit": commit or None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


# --- Running an evaluation -----------------------------------------------------


def check_split_allowed(split: str, final: bool) -> None:
    if split == "test" and not final:
        raise SystemExit(
            "The test set is frozen until the final evaluation (Day 11). "
            "Use val for every decision; pass --final only for that last run."
        )


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate(
    cfg: dict,
    config_path: Path,
    split: str,
    limit: int | None,
    data_dir: Path,
    out_dir: Path,
    tokenizer: PreTrainedTokenizerBase,
    generator: HFGenerator | VLLMGenerator,
) -> dict:
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    run_dir = out_dir / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, run_dir / "config.yaml")
    samples_path = run_dir / f"samples_{split}.jsonl"

    problems = read_jsonl(data_dir / f"{split}.jsonl")[:limit]
    # Resume: problems already in samples_<split>.jsonl are not generated again.
    done = {r["id"] for r in read_jsonl(samples_path)}
    todo = [p for p in problems if p["id"] not in done]
    print(f"{split}: {len(problems)} problems, {len(done)} already done, {len(todo)} to go")

    if todo:
        pass_k = cfg["pass_k"]
        for start in range(0, len(todo), cfg["batch_size"]):
            batch = todo[start : start + cfg["batch_size"]]
            prompts = [
                render_prompt(tokenizer, p["numbers"], p["target"], cfg.get("chat_template_kwargs"))
                for p in batch
            ]
            # add_special_tokens=False: the chat template already added any BOS token.
            prompt_ids = [tokenizer(text, add_special_tokens=False).input_ids for text in prompts]

            began = time.perf_counter()
            greedy = generator.generate(prompt_ids, n=1, temperature=0.0)
            sampled = (
                generator.generate(prompt_ids, n=pass_k, temperature=cfg["sample_temperature"])
                if pass_k
                else [[] for _ in batch]
            )
            seconds = (time.perf_counter() - began) / len(batch)

            with samples_path.open("a", encoding="utf-8") as f:
                for problem, g, s in zip(batch, greedy, sampled, strict=True):
                    record = {
                        "id": problem["id"],
                        "numbers": problem["numbers"],
                        "target": problem["target"],
                        "greedy": score_completion(g[0], problem["numbers"], problem["target"]),
                        "samples": [score_completion(c, problem["numbers"], problem["target"]) for c in s],
                        "seconds": seconds,
                    }
                    f.write(json.dumps(record) + "\n")
            print(f"  {min(start + len(batch), len(todo))}/{len(todo)} done, {seconds:.1f}s per problem")

    wanted = {p["id"] for p in problems}
    records = [r for r in read_jsonl(samples_path) if r["id"] in wanted]
    metrics = {
        "split": split,
        "limit": limit,
        **compute_metrics(records, cfg["pass_k"]),
        "config": cfg,
        "environment": environment(),
    }
    (run_dir / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def rescore(run_dir: Path, split: str) -> dict:
    """Re-grade saved completions with the current reward.py: no model, no GPU.

    Used after a reward change, so base and trained runs are always scored the same way.
    The original run's config and environment (GPU, versions) are kept.
    """
    samples_path = run_dir / f"samples_{split}.jsonl"
    metrics_path = run_dir / f"metrics_{split}.json"
    old = json.loads(metrics_path.read_text(encoding="utf-8"))
    records = read_jsonl(samples_path)
    for r in records:
        r["greedy"] = score_completion(r["greedy"], r["numbers"], r["target"])
        r["samples"] = [score_completion(s, r["numbers"], r["target"]) for s in r["samples"]]
    samples_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    metrics = {**old, **compute_metrics(records, old["config"]["pass_k"]), "rescored": True}
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=None, help="only the first N problems")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--final", action="store_true", help="required for --split test (Day 11 only)")
    parser.add_argument("--rescore", action="store_true", help="re-grade saved samples, no generation")
    args = parser.parse_args()

    check_split_allowed(args.split, args.final)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    runs = checkpoint_runs(cfg)
    if not args.rescore:
        # Loaded once: every checkpoint reuses the same base model with a different adapter.
        tokenizer = load_tokenizer(cfg["model_id"])
        generator = make_generator(cfg, tokenizer)
    for run in runs:
        if args.rescore:
            metrics = rescore(args.out_dir / run["run_name"], args.split)
        else:
            if "checkpoint" in run:
                generator.set_adapter(adapter_path(cfg["adapter_repo"], run["checkpoint"]), run["run_name"])
            metrics = evaluate(run, args.config, args.split, args.limit, args.data_dir, args.out_dir, tokenizer, generator)
        summary = {k: v for k, v in metrics.items() if k not in ("config", "environment")}
        print(run["run_name"], json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
