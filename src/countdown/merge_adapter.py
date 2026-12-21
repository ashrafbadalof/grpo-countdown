"""Merge a LoRA checkpoint into its base model and save it as a normal model folder.

Used for SFT -> GRPO: the merged SFT model becomes the model_id that GRPO trains a new LoRA on.
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from countdown.eval import adapter_path


def merge(base: str, adapter_repo: str, checkpoint: int, out: Path) -> None:
    if (out / "config.json").exists():
        print(f"{out} already exists, nothing to do")
        return
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter_path(adapter_repo, checkpoint))
    merged = model.merge_and_unload()  # adds the LoRA changes into the weights and removes the LoRA layers
    merged.to(torch.float16).save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    print(f"Merged {adapter_repo} checkpoint-{checkpoint} into {base} -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="base model id, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-repo", required=True, help="HF repo (or local trainer dir) with checkpoint-N/")
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    merge(args.base, args.adapter_repo, args.checkpoint, args.out)


if __name__ == "__main__":
    main()
