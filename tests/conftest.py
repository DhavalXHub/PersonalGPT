import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from forge.data import write_tokens
from forge.model import ModelConfig
from forge.tokenizer import Tokenizer, count_chunks

INVENTED_TEXT = """\
Mira kept a small garden behind the library. Every spring she planted beans, basil and three rows
of sunflowers. The sunflowers grew taller than the fence, and the bees came from two streets away.
On rainy days Mira read about rivers, mountains and the people who mapped them. She liked numbers
too: 12 jars of honey, 7 baskets of beans, and 1,024 seeds counted twice to be sure.
"Don't forget the tomatoes," her neighbour said. "They're the best part!" Mira laughed. It's true.
"""


def pytest_configure(config: pytest.Config) -> None:
    """Keep test folders out of AppData: the app refuses folders there (scripts/env.ps1 does the same)."""
    local = os.environ.get("LOCALAPPDATA")
    if config.option.basetemp or not local:
        return
    if Path(tempfile.gettempdir()).resolve().is_relative_to(Path(local).resolve()):
        config.option.basetemp = str(Path(__file__).resolve().parents[1] / ".cache" / "pytest")


@pytest.fixture(scope="session")
def tiny_tokenizer() -> Tokenizer:
    return Tokenizer.train(count_chunks([INVENTED_TEXT * 3]), vocab_size=320)


@pytest.fixture
def tiny_config(tiny_tokenizer: Tokenizer) -> ModelConfig:
    return ModelConfig(
        vocab_size=tiny_tokenizer.vocab_size,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        d_model=32,
        ffn_hidden=64,
    )


@pytest.fixture
def token_files(tmp_path: Path, tiny_tokenizer: Tokenizer) -> Iterator[tuple[Path, Path, Path]]:
    ids = np.array(tiny_tokenizer.encode(INVENTED_TEXT * 20))
    split = int(len(ids) * 0.8)
    train = write_tokens(tmp_path / "train.bin", [ids[:split]], len(INVENTED_TEXT) * 16, "tiny")
    val = write_tokens(tmp_path / "val.bin", [ids[split:]], len(INVENTED_TEXT) * 4, "tiny")
    tok_path = tmp_path / "tokenizer.json"
    tiny_tokenizer.save(tok_path)
    yield train.path, val.path, tok_path


@pytest.fixture
def network_resolves(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Network paths that something tried to resolve. Resolving //host/share makes Windows contact that
    host and send it the person's sign-in, so the spy refuses instead of resolving (no test touches it)."""
    tried: list[str] = []
    real = Path.resolve

    def spy(self: Path, strict: bool = False) -> Path:
        if str(self).startswith(("\\\\", "//")):
            tried.append(str(self))
            raise OSError("a network path was resolved")
        return real(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", spy)
    return tried
