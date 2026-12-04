"""
local_ai_bot.py
A local-first, continually learning reasoning assistant optimized for 16 GB RAM laptops.
Dependencies: numpy, requests, sentence-transformers
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import requests


# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

DEFAULT_DB_PATH = "bot_memory.db"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_LLM_MODEL = "qwen2.5:7b"
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB cap to protect 16 GB host RAM
ALLOWED_EXTENSIONS = {".txt", ".md"}
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
MAX_CONTEXT_CHARS = 12_000
MIN_SIMILARITY_THRESHOLD = 0.25

REASONING_SYSTEM_PROMPT = (
    "You are an analytical, helpful local AI assistant. "
    "For complex questions, think step-by-step internally before giving a clear, "
    "well-structured final answer. "
    "When 'Learned Knowledge' is provided below, prioritize it as ground truth and "
    "explicitly integrate it into your reasoning. If you do not know something, say so."
)


# ---------------------------------------------------------------------------
# Interfaces (Protocols) for Clean Dependency Injection & Testing
# ---------------------------------------------------------------------------

class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 2D float32 array of shape (len(texts), dim)."""
        ...


class LLMClient(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages and return assistant text response."""
        ...


# ---------------------------------------------------------------------------
# Concrete ML & LLM Providers
# ---------------------------------------------------------------------------

class LocalSentenceEmbedder:
    """CPU-friendly local embedder (~90 MB RAM with all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class OllamaClient:
    """HTTP client for local Ollama server with strict timeouts."""

    def __init__(
        self,
        model: str = DEFAULT_LLM_MODEL,
        url: str = DEFAULT_OLLAMA_URL,
        timeout_sec: float = 120.0,
    ) -> None:
        self.model = model
        self.url = url
        self.timeout_sec = timeout_sec

    def chat(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3},
        }
        try:
            resp = requests.post(self.url, json=payload, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Failed to reach Ollama at {self.url} (model={self.model}). "
                f"Ensure Ollama is running and the model is pulled. Details: {exc}"
            ) from exc
        except ValueError as exc:
            raise RuntimeError(f"Invalid JSON returned by Ollama: {exc}") from exc

        content = data.get("message", {}).get("content")
        if not isinstance(content, str):
            raise RuntimeError(f"Unexpected Ollama response structure: {data}")
        return content.strip()


# ---------------------------------------------------------------------------
# Text Chunking Utility
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks without infinite loops."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    step = chunk_size - overlap

    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(cleaned[start:end])
        if end == length:
            break
        start += step

    return chunks


# ---------------------------------------------------------------------------
# Persistent Semantic Knowledge Store (SQLite + NumPy)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemoryRecord:
    record_id: int
    source: str
    content: str
    score: float = 0.0


class KnowledgeStore:
    """ACID-backed semantic memory using SQLite and float32 NumPy blobs."""

    def __init__(self, db_path: str, embedder: Embedder) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content_hash TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                dim INTEGER NOT NULL,
                embedding BLOB NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def add_text(self, text: str, source: str = "user") -> int:
        """Chunk, embed, deduplicate, and store text. Returns count of newly added chunks."""
        chunks = chunk_text(text)
        if not chunks:
            return 0

        vectors = self.embedder.embed(chunks)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedder returned invalid vector shape.")

        added = 0
        with self._conn:
            for chunk, vec in zip(chunks, vectors):
                content_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                vec_f32 = np.asarray(vec, dtype=np.float32)
                cursor = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO knowledge (content_hash, source, content, dim, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (content_hash, source, chunk, int(vec_f32.shape[0]), vec_f32.tobytes()),
                )
                if cursor.rowcount > 0:
                    added += 1
        return added

    def add_file(self, file_path: str) -> int:
        """Safely ingest a local .txt or .md file."""
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{path.suffix}'. Allowed: {ALLOWED_EXTENSIONS}")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB safety limit.")

        content = path.read_text(encoding="utf-8", errors="replace")
        return self.add_text(content, source=path.name)

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = MIN_SIMILARITY_THRESHOLD,
    ) -> list[MemoryRecord]:
        """Return top-k semantically similar knowledge records above min_score."""
        cleaned = query.strip()
        if not cleaned or top_k <= 0:
            return []

        query_vecs = self.embedder.embed([cleaned])
        if query_vecs.ndim != 2 or query_vecs.shape[0] != 1:
            return []
        q_vec = query_vecs[0].astype(np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm < 1e-10:
            return []
        q_vec = q_vec / q_norm

        rows = self._conn.execute(
            "SELECT id, source, content, dim, embedding FROM knowledge"
        ).fetchall()
        if not rows:
            return []

        valid_meta: list[tuple[int, str, str]] = []
        matrix_rows: list[np.ndarray] = []

        for rec_id, source, content, dim, blob in rows:
            if dim != q_vec.shape[0]:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape[0] != dim:
                continue
            valid_meta.append((rec_id, source, content))
            matrix_rows.append(vec)

        if not matrix_rows:
            return []

        mat = np.vstack(matrix_rows)
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-10)
        mat_normed = mat / norms
        scores = mat_normed @ q_vec

        ranked_indices = np.argsort(scores)[::-1]
        results: list[MemoryRecord] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score >= min_score:
                rec_id, source, content = valid_meta[int(idx)]
                results.append(MemoryRecord(rec_id, source, content, score))
        return results

    def list_all(self, limit: int = 50) -> list[MemoryRecord]:
        rows = self._conn.execute(
            "SELECT id, source, content FROM knowledge ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [MemoryRecord(r[0], r[1], r[2]) for r in rows]

    def delete(self, record_id: int) -> bool:
        with self._conn:
            cursor = self._conn.execute("DELETE FROM knowledge WHERE id = ?", (record_id,))
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Reasoning Bot Orchestrator
# ---------------------------------------------------------------------------

class ReasoningBot:
    """Combines semantic memory retrieval, sliding-window history, and LLM reasoning."""

    def __init__(
        self,
        store: KnowledgeStore,
        llm: LLMClient,
        max_history_turns: int = 6,
        max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        self.store = store
        self.llm = llm
        self.max_history_turns = max_history_turns
        self.max_context_chars = max_context_chars
        self.history: list[dict[str, str]] = []

    def clear_history(self) -> None:
        self.history.clear()

    def _build_messages(self, user_query: str, memories: list[MemoryRecord]) -> list[dict[str, str]]:
        system_parts = [REASONING_SYSTEM_PROMPT]
        if memories:
            mem_lines = [
                f"- [{m.source} | score={m.score:.2f}]: {m.content}" for m in memories
            ]
            system_parts.append("Learned Knowledge:\n" + "\n".join(mem_lines))

        system_msg = {"role": "system", "content": "\n\n".join(system_parts)}
        user_msg = {"role": "user", "content": user_query}

        # Enforce character budget: always keep system_msg and current user_msg,
        # then pack as many recent history messages as fit.
        budget = self.max_context_chars - len(system_msg["content"]) - len(user_msg["content"])
        selected_history: list[dict[str, str]] = []

        recent = self.history[-(self.max_history_turns * 2) :]
        for msg in reversed(recent):
            msg_len = len(msg["content"])
            if budget - msg_len < 0:
                break
            selected_history.append(msg)
            budget -= msg_len

        selected_history.reverse()
        return [system_msg, *selected_history, user_msg]

    def ask(self, user_query: str) -> str:
        cleaned = user_query.strip()
        if not cleaned:
            return "Please enter a non-empty question or command."

        memories = self.store.search(cleaned, top_k=4)
        messages = self._build_messages(cleaned, memories)
        reply = self.llm.chat(messages)

        self.history.append({"role": "user", "content": cleaned})
        self.history.append({"role": "assistant", "content": reply})
        # Trim in-memory history list to prevent unbounded growth
        max_msgs = self.max_history_turns * 2
        if len(self.history) > max_msgs:
            self.history = self.history[-max_msgs:]

        return reply


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------

def run_cli() -> None:
    model = os.getenv("BOT_LLM_MODEL", DEFAULT_LLM_MODEL)
    db_path = os.getenv("BOT_DB_PATH", DEFAULT_DB_PATH)

    print(f"Initializing local embedder ({DEFAULT_EMBED_MODEL}) on CPU...")
    embedder = LocalSentenceEmbedder(DEFAULT_EMBED_MODEL)
    store = KnowledgeStore(db_path, embedder)
    llm = OllamaClient(model=model)
    bot = ReasoningBot(store, llm)

    print(f"Ready. Model: {model} | Memory DB: {db_path}")
    print("Commands: /learn <text_or_file>, /memory, /forget <id>, /clear, /quit\n")

    try:
        while True:
            try:
                raw = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not raw:
                continue

            if raw == "/quit":
                break
            if raw == "/clear":
                bot.clear_history()
                print("Bot> Conversation history cleared.")
                continue
            if raw == "/memory":
                records = store.list_all()
                if not records:
                    print("Bot> No learned memories yet.")
                else:
                    for rec in records:
                        preview = rec.content[:90] + ("..." if len(rec.content) > 90 else "")
                        print(f"  [{rec.record_id}] ({rec.source}) {preview}")
                continue
            if raw.startswith("/forget "):
                arg = raw[len("/forget ") :].strip()
                if not arg.isdigit():
                    print("Bot> Usage: /forget <numeric_id>")
                    continue
                deleted = store.delete(int(arg))
                print("Bot> Memory deleted." if deleted else "Bot> ID not found.")
                continue
            if raw.startswith("/learn "):
                target = raw[len("/learn ") :].strip()
                if not target:
                    print("Bot> Usage: /learn <text_or_file_path>")
                    continue
                try:
                    if Path(target).expanduser().is_file():
                        count = store.add_file(target)
                    else:
                        count = store.add_text(target, source="user_note")
                    print(f"Bot> Learned {count} new knowledge chunk(s).")
                except Exception as exc:
                    print(f"Bot> Learning failed: {exc}")
                continue

            try:
                answer = bot.ask(raw)
                print(f"\nBot> {answer}\n")
            except RuntimeError as exc:
                print(f"Bot> Error: {exc}")
    finally:
        store.close()


if __name__ == "__main__":
    run_cli()