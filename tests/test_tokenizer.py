import time
from collections import Counter
from pathlib import Path

import regex
from hypothesis import given, settings
from hypothesis import strategies as st

from forge.tokenizer import ENDOFTEXT, SPLIT_PATTERN, CharTokenizer, Tokenizer, count_chunks, load_tokenizer
from tests.conftest import INVENTED_TEXT


@settings(max_examples=300, deadline=None)
@given(st.text())
def test_any_text_round_trips(tiny_tokenizer: Tokenizer, text: str) -> None:
    assert tiny_tokenizer.decode(tiny_tokenizer.encode_ordinary(text)) == text
    assert tiny_tokenizer.decode(tiny_tokenizer.encode(text)) == text


@settings(max_examples=100, deadline=None)
@given(st.text(alphabet=st.characters(codec="utf-8"), min_size=1))
def test_split_pattern_covers_every_character(text: str) -> None:
    assert "".join(regex.findall(SPLIT_PATTERN, text)) == text


def test_more_merges_compress_more() -> None:
    counts = count_chunks([INVENTED_TEXT])
    lengths = [len(Tokenizer.train(counts, size).encode(INVENTED_TEXT)) for size in (270, 300, 400, 600)]
    assert lengths == sorted(lengths, reverse=True) and lengths[0] > lengths[-1]
    assert lengths[0] < len(INVENTED_TEXT.encode())


def test_fast_encoder_equals_applying_merges_in_learned_order(tiny_tokenizer: Tokenizer) -> None:
    ordered = sorted(tiny_tokenizer.merges.items(), key=lambda kv: kv[1])
    for chunk in regex.findall(SPLIT_PATTERN, INVENTED_TEXT + " zebra quokka"):
        ids = list(chunk.encode())
        for (a, b), new_id in ordered:
            i, out = 0, []
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        assert tiny_tokenizer.encode_ordinary(chunk) == ids


def test_special_tokens_are_single_ids_only_when_allowed(tiny_tokenizer: Tokenizer) -> None:
    text = f"one{ENDOFTEXT}two"
    ids = tiny_tokenizer.encode(text)
    assert tiny_tokenizer.specials[ENDOFTEXT] in ids
    plain = tiny_tokenizer.encode(text, allow_special=False)
    assert tiny_tokenizer.specials[ENDOFTEXT] not in plain
    assert tiny_tokenizer.decode(plain) == text


def test_vocab_size_and_ids_are_dense(tiny_tokenizer: Tokenizer) -> None:
    assert tiny_tokenizer.vocab_size == 320
    ids = set(tiny_tokenizer.vocab) | set(tiny_tokenizer.specials.values())
    assert ids == set(range(320))


def test_training_is_deterministic() -> None:
    counts = count_chunks([INVENTED_TEXT])
    a = Tokenizer.train(counts, 300)
    b = Tokenizer.train(Counter(dict(reversed(list(counts.items())))), 300)
    assert a.merges == b.merges


def test_first_merge_is_the_most_frequent_pair() -> None:
    tok = Tokenizer.train(Counter({"aaab": 10, "ab": 3}), 256 + 1, specials=())
    assert list(tok.merges) == [(ord("a"), ord("a"))]


def test_save_and_load(tmp_path: Path, tiny_tokenizer: Tokenizer) -> None:
    path = tmp_path / "tok.json"
    tiny_tokenizer.save(path)
    loaded = load_tokenizer(path)
    assert isinstance(loaded, Tokenizer)
    assert loaded.encode(INVENTED_TEXT) == tiny_tokenizer.encode(INVENTED_TEXT)


def test_char_tokenizer(tmp_path: Path) -> None:
    tok = CharTokenizer("abc ")
    assert tok.decode(tok.encode("a cab")) == "a cab"
    tok.save(tmp_path / "c.json")
    assert isinstance(load_tokenizer(tmp_path / "c.json"), CharTokenizer)


@settings(max_examples=300, deadline=None)
@given(st.text(alphabet="ab ac\u00e9\u4e2d", min_size=0, max_size=400))
def test_long_chunk_merge_equals_simple_merge(text: str) -> None:
    tok = _shared_tokenizer()
    data = text.encode("utf-8")
    if data:
        assert tok._merge_long(data) == tok._merge_short(list(data))  # pyright: ignore[reportPrivateUsage]


def test_very_long_chunk_encodes_quickly() -> None:
    tok = _shared_tokenizer()
    text = "ab" * 100_000 + "=" * 50_000  # two chunks of 200,000 and 50,000 bytes
    started = time.perf_counter()
    ids = tok.encode_ordinary(text)
    assert time.perf_counter() - started < 10
    assert tok.decode(ids) == text


_TOKENIZER: list[Tokenizer] = []


def _shared_tokenizer() -> Tokenizer:
    if not _TOKENIZER:
        corpus = "abab acac aaa bbb ab ac \u00e9\u00e9 \u4e2d\u4e2d " * 50 + "==== ---- " * 20
        _TOKENIZER.append(Tokenizer.train(count_chunks([corpus]), vocab_size=300))
    return _TOKENIZER[0]
