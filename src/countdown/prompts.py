from transformers import PreTrainedTokenizerBase

THINK_PREFILL = "<think>\n"

PROMPT_TEMPLATE = (
    "Using the numbers {numbers}, create an equation that equals {target}. "
    "You can use +, -, *, / and parentheses, and each number must be used exactly once. "
    "Think step by step inside <think> </think> tags, then give only the equation inside "
    "<answer> </answer> tags, for example <answer>(1 + 2) / 3</answer>."
)


def build_messages(numbers: list[int], target: int) -> list[dict]:
    return [{"role": "user", "content": PROMPT_TEMPLATE.format(numbers=numbers, target=target)}]


def render_prompt(
    tokenizer: PreTrainedTokenizerBase,
    numbers: list[int],
    target: int,
    chat_template_kwargs: dict | None = None,
) -> str:
    """The full prompt text, ending inside an open <think> block. Used by eval, GRPO and SFT.

    Tokenize the result with add_special_tokens=False: the chat template already added any BOS.
    """
    text = tokenizer.apply_chat_template(
        build_messages(numbers, target),
        tokenize=False,
        add_generation_prompt=True,
        **(chat_template_kwargs or {}),
    )
    if text.rstrip().endswith("</think>"):
        raise ValueError("The chat template closed the think block: turn thinking on (enable_thinking=True).")
    if not text.endswith(THINK_PREFILL):
        text += THINK_PREFILL
    return text
