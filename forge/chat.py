"""The chat format shared by F6's training data and the Forge engine, so a chat model sees at answer
time exactly what it was trained on:

    <|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|>…<|endoftext|>

Message text is encoded without special tokens: text that looks like "<|user|>" inside a message stays
plain text and can never start a new turn. In training, only the assistant's words and the `<|end|>`
that closes them are targets (mask 1); everything else is context (mask 0).
"""

from collections.abc import Sequence

from forge.tokenizer import ENDOFTEXT, Tokenizer

ROLES = ("system", "user", "assistant")
Turn = tuple[str, str]  # (role, text)


class ChatFormatError(ValueError):
    pass


def _role_id(tok: Tokenizer, role: str) -> int:
    if role not in ROLES:
        raise ChatFormatError(f"unknown role {role!r}")
    return tok.specials[f"<|{role}|>"]


def chat_ids(tok: Tokenizer, turns: Sequence[Turn], generation_prompt: bool = True) -> list[int]:
    """Token ids of a conversation; with `generation_prompt`, ending in `<|assistant|>` for the reply."""
    end = tok.specials["<|end|>"]
    ids: list[int] = []
    for role, text in turns:
        ids += [_role_id(tok, role), *tok.encode_ordinary(text), end]
    if generation_prompt:
        ids.append(tok.specials["<|assistant|>"])
    return ids


def check_turns(turns: Sequence[Turn]) -> None:
    """An optional system turn, then user and assistant turns in turn, ending with the assistant."""
    body = list(turns[1:]) if turns and turns[0][0] == "system" else list(turns)
    if not body or len(body) % 2:
        raise ChatFormatError("a conversation needs user and assistant turns in pairs")
    for i, (role, text) in enumerate(body):
        if role != ("user" if i % 2 == 0 else "assistant"):
            raise ChatFormatError(f"turn {i} should not be {role!r}")
        if not text.strip():
            raise ChatFormatError(f"turn {i} is empty")


def chat_example(tok: Tokenizer, turns: Sequence[Turn]) -> tuple[list[int], list[int]]:
    """A training example: ids and a mask that is 1 on the assistant's words and their `<|end|>`."""
    check_turns(turns)
    end = tok.specials["<|end|>"]
    ids: list[int] = []
    mask: list[int] = []
    for role, text in turns:
        body = [*tok.encode_ordinary(text), end]
        ids += [_role_id(tok, role), *body]
        mask += [0, *([1] * len(body) if role == "assistant" else [0] * len(body))]
    ids.append(tok.specials[ENDOFTEXT])
    mask.append(0)
    return ids, mask
