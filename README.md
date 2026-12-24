# GRPO on Countdown

Can reinforcement learning teach a small language model to solve number puzzles, and does it do better than simply showing the model solutions?

In a Countdown puzzle you get 3 or 4 numbers and a target, and must reach the target with `+ - * /`, using each number exactly once. For example, with `[78, 14, 4, 9]` and target `100`: `(78 - 14) + (4 * 9)`.

I trained Qwen2.5-1.5B-Instruct with LoRA in three ways and compared them with the base model:

- **SFT** (supervised fine-tuning): the model sees 10,000 puzzles with a solution.
- **GRPO** (reinforcement learning): the model only sees puzzles. It writes 8 answers to each one, and the correct ones are rewarded.
- **SFT → GRPO**: GRPO that starts from the SFT model.

## Results

Test set: 500 puzzles, used once, after all decisions were made.

| model | accuracy | 3 numbers | 4 numbers | pass@8 | valid format | mean tokens |
|---|---|---|---|---|---|---|
| Base | 3.2% | 5.2% | 1.2% | 9.8% | 97.8% | 50 |
| SFT | 17.0% | 28.0% | 6.0% | 49.2% | 100.0% | 22 |
| GRPO | 24.8% | 39.6% | 10.0% | 35.0% | 100.0% | 34 |
| SFT → GRPO | 30.4% | 54.8% | 6.0% | 47.2% | 100.0% | 22 |
| GRPO, random reward (control) | 1.0% | 1.6% | 0.4% | 8.2% | 100.0% | 39 |

*Accuracy* is the model's single most likely answer (greedy decoding). *pass@8* is the share of puzzles where at least one of 8 sampled answers is right.

What the test shows:

- **SFT → GRPO is the most accurate** (30.4%), followed by GRPO (24.8%) and SFT (17.0%).
- **SFT is better with several tries.** Its pass@8 is 49.2%, against 35.0% for GRPO, because GRPO made the model less varied.
- **4-number puzzles are still hard.** No model gets more than 10% of them right. The gain from combining SFT and GRPO comes only from 3-number puzzles.

With 500 puzzles, each accuracy is uncertain by up to about 4 points. The accuracy gaps between the three trained models are larger than chance differences in the puzzles would explain, but each model was trained only once.

Some answers from the test set (✓ correct, ✗ wrong):

| puzzle | Base | SFT | GRPO | SFT → GRPO |
|---|---|---|---|---|
| `[89, 4, 19]` → 66 | `(89 - 19) * 4 = 66` ✗ | `19 + (89 - 4)` ✗ | `89 - 19 - 4` ✓ | `89 - (19 + 4)` ✓ |
| `[85, 17, 71]` → 76 | `(85 - 17) * 71 = 76` ✗ | `71 + (85 / 17)` ✓ | `85 + 71 - 17` ✗ | `71 + (85 / 17)` ✓ |
| `[1, 63, 2, 55]` → 86 | `(63 - 2) * 55 = 86` ✗ | `(1 + 63) + (2 + 55)` ✗ | `63 + 55 + 2` ✗ | `(1 + 63) + (55 - 2)` ✗ |

The same models on the 200 validation puzzles, which I used for all decisions:

| model | accuracy | 3 numbers | 4 numbers | pass@8 |
|---|---|---|---|---|
| Base | 2.5% | 4% | 1% | 12.5% |
| SFT | 23.0% | 34% | 12% | 53.0% |
| GRPO | 24.0% | 38% | 10% | 35.5% |
| SFT → GRPO | 34.0% | 54% | 14% | 49.0% |
| GRPO, random reward (control) | 1.5% | 3% | 0% | 10.0% |

On validation, SFT and GRPO looked equally good. On the test set, SFT dropped from 23% to 17% while GRPO stayed about the same. I trust the test result more: it has more puzzles, and none of my decisions were based on it.

![Validation accuracy of each checkpoint](results/plots/val_accuracy.png)

## GRPO found a shortcut

After about 80 steps, the GRPO model almost completely stopped using `*` and `/`. By the end it only adds and subtracts, which is enough for 112 of the 200 validation puzzles. It solves none of the other 88.

| model | solvable with + and - only (112) | needs * or / (88) |
|---|---|---|
| Base | 1% | 5% |
| SFT | 35% | 8% |
| GRPO | 43% | 0% |
| SFT → GRPO | 54% | 8% |

![Accuracy by puzzle type](results/plots/shortcut.png)

This isn't cheating: the answers it gets right really are right. But the reward pays for whatever works most often, and the model stopped trying anything else. The entropy curve below shows this loss of variety. Starting from the SFT model kept some `*` and `/` in use.

The test set shows the same thing: GRPO solves 124 of the 267 puzzles that need only `+` and `-`, and 0 of the other 233.

![GRPO training curves](results/plots/grpo_training.png)

## Is it really the reward that teaches the model?

Some Qwen2.5 models improve at maths even when the reward is random ([Shao et al., 2025](https://arxiv.org/abs/2506.10947)). To check that here, I repeated the GRPO run with a coin flip in place of the correctness reward and kept everything else the same.

The model learned the answer format, which was still rewarded, but accuracy didn't improve: 1.0% on the test set, against 3.2% for the base model. So in this setup the correctness reward does the teaching.

## What still goes wrong

I sorted every wrong validation answer by type ([counts](results/failures/summary.json), [examples](results/failures/examples.txt)).

- **Almost all remaining mistakes are valid equations with the wrong value.** For GRPO that is 149 of 152 wrong answers. The trained models follow the rules but miss the target.
- **Early in training, GRPO made false claims** such as `56 - 43 + 94 = 81` (it is 107). At step 50, 108 of 179 wrong answers did this. By step 200 none did, because the model had stopped writing results at all.
- **The models don't reason.** GRPO's thinking block just repeats the answer. The SFT data has an empty thinking block, so the SFT models go straight to the answer.

I found no reward hacking. As a check, I regraded all 34,200 validation answers of the base model and every checkpoint with a separate calculator. All 4,560 accepted answers were correct. Five of the 29,640 rejected answers were correct but written backwards, as `target = equation`.

## Setup

**Data.** The numbers and the target are drawn at random from 1 to 100, and a puzzle is kept if a brute-force solver finds a solution. There are 10,000 training, 200 validation and 500 test puzzles, half with 3 numbers and half with 4. No puzzle appears twice, even with its numbers reordered.

**Model.** I compared three small models on the validation set before training:

| model | accuracy | pass@8 | answers cut off at 512 tokens |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 2.5% | 12.5% | 0% |
| Llama-3.2-1B-Instruct | 0.5% | 1.0% | 60% |
| Qwen3.5-2B | 0.0% | 1.0% | 100% |

I chose Qwen2.5-1.5B-Instruct because GRPO can only learn from puzzles where some of the 8 answers are right and some are wrong. Qwen2.5 had this on 12.5% of the puzzles, the other two on only 1%. Qwen3.5-2B wrote sensible reasoning but never finished within 512 tokens, and it took about 7 times longer per puzzle.

**Reward.** 1 for a correct answer, plus 0.1 for the right format (`<think>...</think>` followed by `<answer>...</answer>`). Answers are parsed and calculated with exact fractions, never with `eval()`.

**Training.** LoRA with rank 16. GRPO ran for 400 steps of 16 puzzles × 8 answers, and SFT for one pass over the training set. All settings are in [configs/](configs/). The final checkpoint of each run is the one reported.

## Limitations

- One task, one small model and one seed per run. I didn't measure how much results change between seeds, so small differences mean little.
- I didn't try to fix the shortcut directly, for example with a reward for variety or more puzzles that need `*` or `/`.
- SFT and GRPO saw different amounts of data (10,000 and 6,400 puzzles), so this isn't a comparison at equal cost.
- An empty thinking block in the SFT data means this project says little about teaching a model to reason.

## Run it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/). Training and evaluation use vLLM, so they need Linux and a GPU.

```
uv sync --extra vllm
uv run pytest
uv run python -m countdown.train_sft --config configs/sft_main.yaml
uv run python -m countdown.train_grpo --config configs/grpo_main.yaml
uv run python -m countdown.eval --config configs/eval_grpo_main.yaml --split val
```

Checkpoints are pushed to private repos on your Hugging Face account, so set `HF_TOKEN` first. If a run is interrupted, add `--resume` to continue it.

For SFT → GRPO, first merge the SFT adapter into the base model with `countdown.merge_adapter`, into the folder named as `model_id` in `configs/grpo_from_sft.yaml`.

Each run has a folder in [results/](results/) with its config, metrics and the model's answers.

GRPO comes from [DeepSeekMath](https://arxiv.org/abs/2402.03300) (Shao et al., 2024). I used the implementation in [TRL](https://github.com/huggingface/trl).
