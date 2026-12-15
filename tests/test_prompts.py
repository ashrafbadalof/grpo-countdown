import pytest

from countdown.prompts import THINK_PREFILL, build_messages, render_prompt


class FakeTokenizer:
    """Stands in for a real chat template, so the tests need no model download."""

    def __init__(self, generation_prompt: str) -> None:
        self.generation_prompt = generation_prompt

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs) -> str:
        return f"<user>{messages[0]['content']}</user>" + self.generation_prompt


def test_messages_contain_numbers_and_target() -> None:
    content = build_messages([3, 7, 25, 50], 79)[0]["content"]
    assert "[3, 7, 25, 50]" in content and "equals 79" in content


def test_prefill_added_when_template_has_no_thinking() -> None:  # Qwen2.5, Llama
    text = render_prompt(FakeTokenizer("<assistant>\n"), [3, 5, 8], 39)
    assert text.endswith("<assistant>\n" + THINK_PREFILL)


def test_prefill_not_doubled_when_template_opens_think() -> None:  # Qwen3.5, thinking on
    text = render_prompt(FakeTokenizer("<assistant>\n<think>\n"), [3, 5, 8], 39)
    assert text.endswith("</user><assistant>\n<think>\n")


def test_closed_think_block_is_rejected() -> None:  # Qwen3.5, thinking off
    with pytest.raises(ValueError):
        render_prompt(FakeTokenizer("<assistant>\n<think>\n\n</think>\n\n"), [3, 5, 8], 39)
