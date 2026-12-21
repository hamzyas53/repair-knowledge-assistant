import pytest

from repair_assistant.chunking import Tokenizer, chunk_text, normalize
from repair_assistant.config import ChunkingConfig


def word_count(text: str, special: bool) -> int:
    return len(text.split()) + (2 if special else 0)


def char_count(text: str, special: bool) -> int:
    return len(text) + (2 if special else 0)


def test_normalization_preserves_punctuation_and_lines() -> None:
    assert normalize("  Feed\t Check\r\n\r\n\r\n  Z-08/A  P.N-4 ") == "Feed Check\n\nZ-08/A P.N-4"


def test_overlap_and_cap_count_exact_input() -> None:
    prefix = "Model: FIC-ONE\n\n"
    body = "one two three four five six seven eight nine ten"
    settings = ChunkingConfig(max_tokens=8, overlap_tokens=2)
    windows = list(chunk_text(body, prefix, Tokenizer("fake-word", word_count), settings))
    assert [w.text.removeprefix(prefix) for w in windows] == [
        "one two three four", "three four five six", "five six seven eight", "seven eight nine ten",
    ]
    assert all(w.text == prefix + body[w.start:w.end] for w in windows)
    assert all(w.tokens == word_count(w.text, True) <= 8 for w in windows)


def test_oversized_word_retains_all_characters() -> None:
    prefix = "X\n"
    body = "ABCDEFGHIJK"
    settings = ChunkingConfig(max_tokens=8, overlap_tokens=2)
    windows = list(chunk_text(body, prefix, Tokenizer("fake-char", char_count), settings))
    assert "".join(w.text.removeprefix(prefix) for w in windows) == body
    assert all(w.tokens <= 8 for w in windows)


def test_empty_body_and_exhausted_budget() -> None:
    tokenizer = Tokenizer("fake-char", char_count)
    settings = ChunkingConfig(max_tokens=4, overlap_tokens=0)
    assert list(chunk_text("", "X\n", tokenizer, settings)) == []
    with pytest.raises(ValueError, match="prefix consumes"):
        list(chunk_text("Z", "X\n", tokenizer, settings))


def test_injected_strategy_never_uses_silent_truncation_to_fit() -> None:
    counter = Tokenizer("fake-char", char_count)
    body = "x" * 400
    windows = list(chunk_text(body, "Prefix\n", counter, ChunkingConfig()))
    assert "".join(body[w.start:w.end] for w in windows) == body
    assert len(windows) == 3
    assert max(w.tokens for w in windows) == 180
