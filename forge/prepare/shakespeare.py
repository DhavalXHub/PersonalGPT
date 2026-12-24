"""F1 data: Tiny Shakespeare as characters, split 90/10 exactly as nanoGPT's prepare.py does.

Usage: python -m forge.prepare.shakespeare
"""

import numpy as np

from forge.data import write_tokens
from forge.paths import DATASETS
from forge.tokenizer import CharTokenizer


def main() -> None:
    text = (DATASETS / "raw" / "tinyshakespeare" / "input.txt").read_text(encoding="utf-8")
    tok = CharTokenizer("".join(sorted(set(text))))
    ids = np.array(tok.encode(text), dtype=np.int64)
    cut = int(len(text) * 0.9)
    out = DATASETS / "tokens" / "shakespeare-char"
    out.mkdir(parents=True, exist_ok=True)
    tok.save(out / "tokenizer.json")
    write_tokens(out / "train.bin", [ids[:cut]], len(text[:cut].encode()), "shakespeare-char")
    write_tokens(out / "val.bin", [ids[cut:]], len(text[cut:].encode()), "shakespeare-char")
    print(f"{tok.vocab_size} characters; {cut:,} train and {len(text) - cut:,} validation tokens")  # noqa: T201


if __name__ == "__main__":
    main()
