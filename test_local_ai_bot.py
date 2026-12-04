import numpy as np
import pytest

from local_ai_bot import (
    KnowledgeStore,
    MAX_FILE_BYTES,
    ReasoningBot,
    chunk_text,
)


class DeterministicHashEmbedder:
    """Maps text to a deterministic 8D unit vector based on keyword presence."""

    KEYWORDS = ["python", "ecu", "can", "stm32", "memory", "vlsi", "clock", "uart"]

    def embed(self, texts):
        vecs = []
        for t in texts:
            lower = t.lower()
            v = np.array([1.0 if kw in lower else 0.0 for kw in self.KEYWORDS], dtype=np.float32)
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else v)
        return np.vstack(vecs) if vecs else np.empty((0, len(self.KEYWORDS)), dtype=np.float32)


class FakeLLM:
    def __init__(self) -> None:
        self.last_messages = []

    def chat(self, messages):
        self.last_messages = messages
        return f"ECHO_REPLY({len(messages)} msgs)"


def test_chunk_text_boundaries():
    assert chunk_text("   ") == []
    assert chunk_text("hello", chunk_size=10, overlap=2) == ["hello"]
    chunks = chunk_text("a" * 100, chunk_size=40, overlap=10)
    assert len(chunks) == 3
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_knowledge_store_dedup_and_search(tmp_path):
    db = str(tmp_path / "mem.db")
    store = KnowledgeStore(db, DeterministicHashEmbedder())
    try:
        added_first = store.add_text("STM32 uses UART and CAN for ECU communication.")
        added_dup = store.add_text("STM32 uses UART and CAN for ECU communication.")
        assert added_first == 1
        assert added_dup == 0  # Deduplication enforced

        results = store.search("How does STM32 talk to ECU?", top_k=2)
        assert len(results) == 1
        assert "STM32" in results[0].content
        assert results[0].score > 0.5
    finally:
        store.close()


def test_zero_norm_query_does_not_crash(tmp_path):
    db = str(tmp_path / "mem.db")
    store = KnowledgeStore(db, DeterministicHashEmbedder())
    try:
        store.add_text("Python is great for VLSI scripts.")
        # Query contains none of the keywords -> zero vector
        assert store.search("completely unrelated banana") == []
        assert store.search("   ") == []
    finally:
        store.close()


def test_file_ingestion_guardrails(tmp_path):
    db = str(tmp_path / "mem.db")
    store = KnowledgeStore(db, DeterministicHashEmbedder())
    try:
        bad_ext = tmp_path / "secret.bin"
        bad_ext.write_bytes(b"\x00\x01\x02")
        with pytest.raises(ValueError, match="Unsupported file type"):
            store.add_file(str(bad_ext))

        oversized = tmp_path / "huge.txt"
        oversized.write_bytes(b"a" * (MAX_FILE_BYTES + 1))
        with pytest.raises(ValueError, match="safety limit"):
            store.add_file(str(oversized))

        good_file = tmp_path / "notes.md"
        good_file.write_text("VLSI clock tree synthesis optimizes skew.", encoding="utf-8")
        assert store.add_file(str(good_file)) == 1
    finally:
        store.close()


def test_reasoning_bot_context_budget_and_history(tmp_path):
    db = str(tmp_path / "mem.db")
    store = KnowledgeStore(db, DeterministicHashEmbedder())
    llm = FakeLLM()
    bot = ReasoningBot(store, llm, max_history_turns=2, max_context_chars=600)
    try:
        store.add_text("Python memory management uses reference counting.")
        reply1 = bot.ask("Tell me about Python memory.")
        assert "ECHO_REPLY" in reply1
        assert "Learned Knowledge:" in llm.last_messages[0]["content"]

        # Push history beyond max_history_turns
        bot.ask("Second turn about python.")
        bot.ask("Third turn about python.")
        assert len(bot.history) == 4  # 2 turns * 2 messages
    finally:
        store.close()