"""Metadata-only retrieval and prompt provenance for LangChain Core."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document

from rudriq.core.schema import EdgeKind, LinkMethod, NodeKind, TraceEdge, TraceGraph, TraceNode
from rudriq.core.span_attributes import (
    FULL_TEXT_VERIFICATION,
    RUDRIQ_PROMPT_VERIFICATION,
    RUDRIQ_UNDECLARED_SOURCE_COUNT,
    RUDRIQ_UNRESOLVED_SOURCE_COUNT,
)
from rudriq.recording import write_recording


def _label(value: Any, limit: int = 512) -> str | None:
    if isinstance(value, str) and 0 < len(value) <= limit and value.isprintable():
        return value
    return None


def _source_id(document: Document) -> str | None:
    return _label(document.metadata.get("rudriq.source_id", document.id))


def _chunk(document: Document) -> tuple[str | None, str]:
    return _source_id(document), " ".join(document.page_content.split())


def _contains_chunk(text: str, chunk: str) -> bool:
    """Require the whole normalized chunk, without cutting through a word."""
    def word(char: str) -> bool:
        return char.isalnum() or char == "_"

    start = text.find(chunk)
    while start != -1:
        end = start + len(chunk)
        if (not start or not (word(chunk[0]) and word(text[start - 1]))) and (
            end == len(text) or not (word(chunk[-1]) and word(text[end]))
        ):
            return True
        start = text.find(chunk, start + 1)
    return False


class LangChainRecorder(BaseCallbackHandler):
    """Capture one request through a LangChain retriever and its prompt boundary.

    Add this instance to ``config["callbacks"]`` on a retriever or chain.
    Pass the selected documents and final text sent to the model to ``record_prompt``.
    Use a stable, safe ``Document.id`` (or ``metadata["rudriq.source_id"]``)
    per chunk. Retrieved text stays in request-local memory for comparison;
    snapshots and recordings contain only metadata and links.
    """

    run_inline = True

    def __init__(self) -> None:
        self._graph = TraceGraph(uuid4().hex, datetime.now(timezone.utc))
        self._active: dict[UUID, tuple[datetime, str]] = {}
        self._retrieved: dict[tuple[str | None, str], list[str]] = defaultdict(list)
        self._lock = Lock()

    def on_retriever_start(
        self, serialized: dict[str, Any] | None, query: str, *, run_id: UUID,
        name: str | None = None, **kwargs: Any,
    ) -> None:
        """Track the operation's timing and stable name without storing the query."""
        with self._lock:
            label = _label(name, limit=480) or "retriever"
            self._active[run_id] = (datetime.now(timezone.utc), label)

    def on_retriever_end(
        self, documents: Sequence[Document], *, run_id: UUID, **kwargs: Any,
    ) -> None:
        """Record result ranks and safe identifiers from the retriever callback."""
        with self._lock:
            finished = datetime.now(timezone.utc)
            started, label = self._active.pop(run_id, (finished, "retriever"))
            for rank, document in enumerate(documents, start=1):
                node_id = f"{run_id.hex}:{rank}"
                metadata = {"rudriq.step_key": f"{label}/rank-{rank}"}
                source, text = _chunk(document)
                if source:
                    metadata["rudriq.source_id"] = source
                self._retrieved[source, text].append(node_id)
                self._graph.add_node(TraceNode(
                    node_id, NodeKind.RETRIEVAL, "langchain", "retrieve_document",
                    started, finished, metadata=metadata,
                ))

    def on_retriever_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """Clean up timing state; do not retain exception contents."""
        with self._lock:
            self._active.pop(run_id, None)

    def record_prompt(
        self, documents: Sequence[Document], *,
        prompt_text: str | Sequence[str] | None = None, step_key: str = "rag-prompt",
    ) -> str:
        """Check retrieved chunks against final model input, never persisting text.

        Pass a string or the final message texts separately. A list-only call
        records an unverified boundary for compatibility and cannot pass a
        prompt-scope check. Match whole chunks, not partial or semantic matches.
        """
        parts = (prompt_text,) if isinstance(prompt_text, str) else prompt_text
        if parts is not None and (
            not isinstance(parts, Sequence) or not all(isinstance(part, str) for part in parts)
        ):
            raise TypeError("prompt_text must be a string or a sequence of message strings")
        messages = tuple(" ".join(part.split()) for part in parts) if parts is not None else ()

        with self._lock:
            started = datetime.now(timezone.utc)
            node_id = f"prompt:{uuid4().hex}"
            metadata: dict[str, Any] = {"rudriq.step_key": _label(step_key) or "rag-prompt"}
            parents: set[str] = set()
            if parts is not None:
                metadata[RUDRIQ_PROMPT_VERIFICATION] = FULL_TEXT_VERIFICATION
                declared = {_chunk(document) for document in documents}
                retrieved_text = {text for _, text in self._retrieved if text}
                matched_text = {
                    text for text in retrieved_text
                    if any(_contains_chunk(message, text) for message in messages)
                }
                present = {key for key in self._retrieved if key[1] in matched_text}
                ids_by_text: dict[str, set[str | None]] = defaultdict(set)
                for source, text in present:
                    ids_by_text[text].add(source)
                # Identical text under different IDs cannot establish either ID.
                confirmed = {
                    (source, text) for source, text in present
                    if source is not None and len(ids_by_text[text]) == 1
                }
                unresolved = len((declared | present) - confirmed)
                undeclared = len(present - declared)
                if unresolved:
                    metadata[RUDRIQ_UNRESOLVED_SOURCE_COUNT] = unresolved
                if undeclared:
                    metadata[RUDRIQ_UNDECLARED_SOURCE_COUNT] = undeclared
                for key in confirmed:
                    parents.update(self._retrieved[key])

            self._graph.add_node(TraceNode(
                node_id, NodeKind.PROMPT_ASSEMBLY, "langchain", "assemble_prompt",
                started, datetime.now(timezone.utc), metadata=metadata,
            ))
            for parent_id in sorted(parents):
                self._graph.add_edge(TraceEdge(
                    parent_id, node_id, EdgeKind.LINEAGE_LINK, link_method=LinkMethod.SUBSTRING,
                ))
            return node_id

    def snapshot(self) -> TraceGraph:
        """Return a detached metadata-only graph of the observed request."""
        with self._lock:
            return deepcopy(self._graph)

    def write(self, path: str | Path) -> Path:
        """Write a portable .rq file without a database or model API."""
        return write_recording(self.snapshot(), path)
