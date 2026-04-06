"""Structured external memory for Architecture B (ReAct + Memory).

Supports three entry types:
  - world_state:      facts about object locations, attributes, relations
  - subgoal_progress: current subgoal status and completion
  - constraint:       discovered constraints or failures

Retrieval uses TF-IDF similarity for simplicity and reproducibility
(no embedding model dependency).  Can be swapped for embedding-based
retrieval via the `retriever` parameter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class EntryType(str, Enum):
    WORLD_STATE = "world_state"
    SUBGOAL_PROGRESS = "subgoal_progress"
    CONSTRAINT = "constraint"


@dataclass
class MemoryEntry:
    key: str
    content: str
    entry_type: EntryType
    step: int
    tokens_estimate: int = 0  # rough token count for budget tracking

    def __post_init__(self):
        # ~4 chars per token as rough estimate
        self.tokens_estimate = (len(self.key) + len(self.content)) // 4


class ExternalMemory:
    """Fixed-capacity memory with write, query, and eviction."""

    def __init__(
        self,
        max_entries: int = 50,
        max_total_tokens: int = 2000,
        retriever: Callable | None = None,
    ):
        self.max_entries = max_entries
        self.max_total_tokens = max_total_tokens
        self.entries: list[MemoryEntry] = []
        self._retriever = retriever or self._tfidf_retrieve

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    def write(
        self,
        key: str,
        content: str,
        entry_type: EntryType,
        step: int,
    ) -> None:
        """Add or update a memory entry.

        If *key* already exists, the entry is updated in place (preserving
        slot count) rather than duplicated.
        """
        # Update existing entry with same key
        for i, e in enumerate(self.entries):
            if e.key == key:
                self.entries[i] = MemoryEntry(key, content, entry_type, step)
                self._enforce_token_budget()
                return

        entry = MemoryEntry(key, content, entry_type, step)
        self.entries.append(entry)
        self._enforce_limits()

    def query(self, query_text: str, top_k: int = 5) -> list[MemoryEntry]:
        """Retrieve the *top_k* most relevant entries for *query_text*."""
        if not self.entries:
            return []
        return self._retriever(query_text, self.entries, top_k)

    def get_all(self) -> list[MemoryEntry]:
        return list(self.entries)

    def clear(self) -> None:
        self.entries.clear()

    def to_text(self, entries: list[MemoryEntry] | None = None) -> str:
        """Format entries as text for injection into the LLM prompt."""
        entries = entries if entries is not None else self.entries
        if not entries:
            return "(no memory entries)"
        lines = []
        for e in entries:
            lines.append(f"[{e.entry_type.value}] {e.key}: {e.content}")
        return "\n".join(lines)

    @property
    def total_tokens(self) -> int:
        return sum(e.tokens_estimate for e in self.entries)

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------
    def _enforce_limits(self) -> None:
        # Entry count limit — evict oldest
        while len(self.entries) > self.max_entries:
            self.entries.pop(0)
        self._enforce_token_budget()

    def _enforce_token_budget(self) -> None:
        # Token budget limit — evict oldest
        while self.total_tokens > self.max_total_tokens and self.entries:
            self.entries.pop(0)

    # ------------------------------------------------------------------
    # Default retriever (TF-IDF cosine similarity)
    # ------------------------------------------------------------------
    @staticmethod
    def _tfidf_retrieve(
        query: str, entries: list[MemoryEntry], top_k: int
    ) -> list[MemoryEntry]:
        """Simple word-overlap scoring; no external dependencies."""
        query_words = set(re.findall(r"\w+", query.lower()))
        if not query_words:
            return entries[:top_k]

        scored = []
        for entry in entries:
            entry_words = set(
                re.findall(r"\w+", (entry.key + " " + entry.content).lower())
            )
            if not entry_words:
                scored.append((0.0, entry))
                continue
            overlap = len(query_words & entry_words)
            score = overlap / (len(query_words) ** 0.5 * len(entry_words) ** 0.5)
            scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]
