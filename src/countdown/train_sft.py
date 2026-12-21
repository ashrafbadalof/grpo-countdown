"""SFT baseline with LoRA: the model imitates the solver's solutions for the same training puzzles as GRPO."""

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

from countdown.eval import read_jsonl
from countdown.prompts import render_prompt
from countdown.train_grpo import JsonlLogger, check_no_extra_bos, common_settings, finish_run, start_run


def sft_completion(solution: str) -> str:
    """What the model should write after the prompt, which already ends with "<think>\\n".

    The think block is left empty: the solver has a solution but no reasoning to imitate.
    """
    return f"</think>\n<answer>{solution}</answer>"


def build_sft_dataset(problems: list[dict], tokenizer: PreTrainedTokenizerBase, chat_template_kwargs: dict | None) -> Dataset:
    # TRL trains only on "completion" (not the prompt) and adds the end token after it.
    return Dataset.from_list(
        [
            {
                "prompt": render_prompt(tokenizer, p["numbers"], p["target"], chat_template_kwargs),
                "completion": sft_completion(p["solution"]),
            }
            for p in problems
        ]
    )


def main() -> None:
    args, cfg, run_dir, output_dir, repo_id, checkpoint = start_run(__doc__)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    check_no_extra_bos(tokenizer)
    problems = read_jsonl(args.data_dir / "train.jsonl")[: cfg.get("train_limit")]
    dataset = build_sft_dataset(problems, tokenizer, cfg.get("chat_template_kwargs"))

    trainer = SFTTrainer(
        model=cfg["model_id"],
        args=SFTConfig(**common_settings(cfg, output_dir, repo_id), **cfg["sft"]),
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(**cfg["lora"]),
        callbacks=[JsonlLogger(output_dir, run_dir)],
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    finish_run(trainer, output_dir, run_dir, repo_id)


if __name__ == "__main__":
    main()
