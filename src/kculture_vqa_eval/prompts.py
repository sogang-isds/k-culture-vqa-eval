"""Prompt templates and option rotation.

`dialogue` and `image_dialogue` reproduce, character for character, the prompts used
in the original K-Culture-VQA experiments. `question` and `image_question` drop the
dialogue; they are extra diagnostics for how much a model relies on the image alone.
"""
from __future__ import annotations

from .data import LETTERS, Item

INSTRUCTION_TEXT = "주어진 대화문을 천천히 읽고, 질문에 대한 적절한 정답을 A, B, C, D 중에 골라 알파벳 하나로 답하시오."
INSTRUCTION_IMAGE = "아래 한국 문화 시나리오 이미지와 대화문을 함께 참고하고, 질문에 대한 적절한 정답을 A, B, C, D 중에 골라 알파벳 하나로 답하시오."
INSTRUCTION_TEXT_NO_DIALOGUE = "질문에 대한 적절한 정답을 A, B, C, D 중에 골라 알파벳 하나로 답하시오."
INSTRUCTION_IMAGE_NO_DIALOGUE = "아래 한국 문화 시나리오 이미지를 참고하고, 질문에 대한 적절한 정답을 A, B, C, D 중에 골라 알파벳 하나로 답하시오."

# condition -> (uses image, uses dialogue, instruction)
CONDITIONS = {
    "dialogue": (False, True, INSTRUCTION_TEXT),
    "image_dialogue": (True, True, INSTRUCTION_IMAGE),
    "question": (False, False, INSTRUCTION_TEXT_NO_DIALOGUE),
    "image_question": (True, False, INSTRUCTION_IMAGE_NO_DIALOGUE),
}
DEFAULT_CONDITIONS = ("dialogue", "image_dialogue")
SHIFTS = (0, 1, 2, 3)


def rotate(item: Item, shift: int) -> tuple[list[str], str]:
    """Cyclically rotate the options by `shift`; return (options, gold letter after rotation).

    With shift s, displayed position i shows original option (i + s) % 4, so every
    option appears once in every position across the four shifts.
    """
    opts = [item.options[(i + shift) % 4] for i in range(4)]
    gold = LETTERS[(LETTERS.index(item.answer) - shift) % 4]
    return opts, gold


def build_prompt(item: Item, condition: str, shift: int) -> tuple[str, str]:
    """Return (prompt_text, gold letter) for one item/condition/shift."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; choose from {sorted(CONDITIONS)}")
    _, uses_dialogue, instruction = CONDITIONS[condition]
    opts, gold = rotate(item, shift)
    parts = [instruction, ""]
    if uses_dialogue:
        parts += ["대화문:", item.dialogue]
    parts += [f"질문: {item.question}", "선택지:"]
    parts += [f"{L}. {o}" for L, o in zip(LETTERS, opts)]
    parts.append("정답:")
    return "\n".join(parts), gold


def uses_image(condition: str) -> bool:
    return CONDITIONS[condition][0]
