"""A small, offline GraphRAG example with explicitly instrumented retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from rudriq.core.schema import EdgeKind, NodeKind, TraceEdge, TraceGraph, TraceNode
from rudriq.recording import write_recording


@dataclass(frozen=True)
class Article:
    """Synthetic article metadata and the excerpt a retriever can return."""

    title: str
    excerpt: str


_ANCHOR = "river-restoration-notes"
_AUTHORS = {
    "alex-ecology": "Alex Rivera",
    "alex-history": "Alex Rivera",
}
_ARTICLES = {
    _ANCHOR: Article("River Restoration Notes", "A field report on restoring native vegetation."),
    "wetland-planting:excerpt-1": Article(
        "Wetland Planting Guide", "A guide to planting native species along tidal wetlands.",
    ),
    "oral-histories:excerpt-1": Article(
        "Oral Histories of the City", "A collection of interviews about 20th-century city life.",
    ),
}
_WRITES = {
    "alex-ecology": ["wetland-planting:excerpt-1"],
    "alex-history": ["oral-histories:excerpt-1"],
}


def _mock_model(prompt: str) -> str:
    """Deterministic stand-in: recommend the candidate sent in the prompt."""
    candidate = json.loads(prompt)["retrieved_candidate"]
    return f"Read next: {candidate['title']}."


def run_graph_demo(*, recording_path: str | Path | None = None, fixed: bool = False) -> str:
    """Traverse the author graph, run the stub, and optionally export the trace."""
    graph = TraceGraph(run_id=uuid4().hex, created_at=datetime.now(timezone.utc))

    def observe(
        node_id: str, kind: NodeKind, operation: str, start: datetime, source_id: str | None = None,
    ) -> None:
        graph.add_node(TraceNode(
            node_id, kind, "graph-demo", operation, start, datetime.now(timezone.utc),
            metadata={"rudriq.source_id": source_id} if source_id is not None else {},
        ))

    started = datetime.now(timezone.utc)
    anchor = _ARTICLES[_ANCHOR]
    anchor_node = f"article:{_ANCHOR}"
    observe(anchor_node, NodeKind.DATA_READ, "read_anchor", started)

    # The source record's author ID is alex-ecology. The faulty graph has an
    # authored_by edge to the other Alex Rivera, as can happen on a name join.
    authored_by = {_ANCHOR: "alex-ecology" if fixed else "alex-history"}
    started = datetime.now(timezone.utc)
    author_id = authored_by[_ANCHOR]
    author_name = _AUTHORS[author_id]
    author_node = f"authored-by:{author_id}"
    observe(author_node, NodeKind.RETRIEVAL, "follow_authored_by_edge", started, author_id)
    graph.add_edge(TraceEdge(anchor_node, author_node, EdgeKind.DIRECT))

    started = datetime.now(timezone.utc)
    candidate_id = _WRITES[author_id][0]
    candidate = _ARTICLES[candidate_id]
    candidate_node = f"chunk:{candidate_id}"
    observe(candidate_node, NodeKind.RETRIEVAL, "retrieve_author_article", started, candidate_id)
    graph.add_edge(TraceEdge(author_node, candidate_node, EdgeKind.DIRECT))

    started = datetime.now(timezone.utc)
    prompt = json.dumps({
        "question": "What should I read next by the same author?",
        "current_article": anchor.title,
        "retrieved_candidate": {"title": candidate.title, "excerpt": candidate.excerpt},
    })
    observe("prompt", NodeKind.PROMPT_ASSEMBLY, "assemble_prompt", started)
    graph.add_edge(TraceEdge(anchor_node, "prompt", EdgeKind.DIRECT))
    # The example knows which chunk it inserted; this link is observed at
    # assembly, not inferred from similarity with the answer.
    graph.add_edge(TraceEdge(candidate_node, "prompt", EdgeKind.LINEAGE_LINK))

    started = datetime.now(timezone.utc)
    answer = _mock_model(prompt)
    observe("recommendation", NodeKind.LLM_CHAT, "recommend", started)
    graph.add_edge(TraceEdge("prompt", "recommendation", EdgeKind.DIRECT))

    lines = [
        "Offline GraphRAG demo (synthetic articles, in-memory graph, mocked model)",
        f"Starting article: {anchor.title}",
        f"Expected author ID: alex-ecology ({author_name})",
        f"Selected authored_by edge: {_ANCHOR} -> {author_id} ({author_name})",
        f"Retrieved chunk: {candidate_id}",
        "Expected recommendation: Wetland Planting Guide.",
        answer,
    ]
    if recording_path is not None:
        output = write_recording(graph, recording_path)
        lines.extend(["", f"Portable recording: {output}",
                      f'rudriq replay "{output}" --target recommendation'])
    return "\n".join(lines)
