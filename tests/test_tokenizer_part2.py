"""
Part 2 tokenizer tests.

These tests target the first stage of Part 2 for a master's-level workflow:
students should be able to train a small BPE tokenizer, verify merge behavior,
and round-trip through save/load before moving on to the heavier training stack.
"""

import pytest

from src.tokenizer.bpe import BPETokenizer

pytestmark = [pytest.mark.part2, pytest.mark.part2_tokenizer]


class TestBPETokenizerPart2:
    """Tokenizer-focused tests for Part 2."""

    def _make_tokenizer(self) -> BPETokenizer:
        texts = [
            "hello world hello world",
            "hello there general kenobi",
            "low lower lowest",
            "machine learning learning machine",
        ]
        tokenizer = BPETokenizer()
        tokenizer.train(texts, vocab_size=40, min_frequency=1)
        return tokenizer

    def test_bpe_training_creates_merges(self):
        tokenizer = self._make_tokenizer()

        assert tokenizer.vocab_size > 4
        assert tokenizer.merges
        assert tokenizer.merge_priority

    def test_encode_decode_round_trip(self):
        tokenizer = self._make_tokenizer()

        token_ids = tokenizer.encode("hello world", add_special_tokens=True)
        decoded = tokenizer.decode(token_ids, skip_special_tokens=True)

        assert token_ids[0] == tokenizer.bos_token_id
        assert token_ids[-1] == tokenizer.eos_token_id
        assert "hello" in decoded
        assert "world" in decoded

    def test_save_and_load_preserves_merge_priority(self, tmp_path):
        tokenizer = self._make_tokenizer()

        # BACKUP FIX: on Windows a NamedTemporaryFile cannot be opened a second time while it is
        # still open, so save/load failed with PermissionError. pytest's tmp_path folder works everywhere.
        path = str(tmp_path / "tokenizer.json")
        tokenizer.save(path)

        loaded = BPETokenizer()
        loaded.load(path)

        assert loaded.token_to_id == tokenizer.token_to_id
        assert loaded.merges == tokenizer.merges
        assert loaded.merge_priority == tokenizer.merge_priority
