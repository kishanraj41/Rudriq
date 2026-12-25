"""Reproduce a vector ranking regression with an in-memory corpus."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from math import hypot
from pathlib import Path
from uuid import uuid4

from rudriq.core.schema import EdgeKind, NodeKind, TraceEdge, TraceGraph, TraceNode
from rudriq.recording import write_recording


@dataclass(frozen=True)
class _Chunk:
    source_id: str
    title: str
    text: str
    embedding: tuple[float, float]


_CORPUS = (
    _Chunk("wetland-guide:excerpt-1", "Wetland Planting Guide", "A guide to planting tidal marshes.", (1.0, 0.15)),
    _Chunk("bus-schedule:excerpt-1", "City Bus Schedule", "A timetable for weekday routes.", (4.0, 8.0)),
    _Chunk("restoration-notes:excerpt-2", "Restoration Field Notes", "A report on streambank plants.", (0.8, 0.3)),
)


def _score(query: tuple[float, float], chunk: _Chunk, *, cosine: bool) -> float:
    dot = sum(q * v for q, v in zip(query, chunk.embedding, strict=True))
    return dot / (hypot(*query) * hypot(*chunk.embedding)) if cosine else dot


def run_vector_demo(*, recording_path: str | Path | None = None, fixed: bool = False) -> str:
    """Compare raw dot product with cosine similarity on a fixed set of embeddings."""
    graph = TraceGraph(run_id=uuid4().hex, created_at=datetime.now(timezone.utc))

    def observe(
        node_id: str, kind: NodeKind, operation: str, started: datetime,
        metadata: dict[str, str] | None = None,
    ) -> None:
        graph.add_node(TraceNode(
            node_id, kind, "vector-demo", operation, started,
            datetime.now(timezone.utc), metadata=metadata or {},
        ))

    started = datetime.now(timezone.utc)
    query = (1.0, 0.0)  # Mock embedding for a question about wetland planting.
    observe("query", NodeKind.LLM_EMBEDDING, "embed_query", started)

    # Regression: raw dot product favors the irrelevant but much larger
    # transit vector. With cosine, the vectors' directions determine rank.
    started = datetime.now(timezone.utc)
    scored = [(_score(query, chunk, cosine=fixed), chunk) for chunk in _CORPUS]
    top_two = sorted(scored, key=lambda pair: (-pair[0], pair[1].source_id))[:2]
    for rank, (_, retrieved) in enumerate(top_two, start=1):
        rank_key = f"rank-{rank}"
        observe(rank_key, NodeKind.RETRIEVAL, "vector_search_result", started, {
            "rudriq.source_id": retrieved.source_id,
            "rudriq.step_key": rank_key,
        })
        graph.add_edge(TraceEdge("query", rank_key, EdgeKind.DIRECT))

    started = datetime.now(timezone.utc)
    chosen = top_two[0][1]
    prompt = json.dumps({
        "question": "What should I read about wetland planting?",
        "candidate": {"title": chosen.title, "excerpt": chosen.text},
    })
    observe("prompt", NodeKind.PROMPT_ASSEMBLY, "assemble_prompt", started)
    graph.add_edge(TraceEdge("rank-1", "prompt", EdgeKind.LINEAGE_LINK))
    started = datetime.now(timezone.utc)
    answer = f"Read next: {json.loads(prompt)['candidate']['title']}."
    observe("recommendation", NodeKind.LLM_CHAT, "recommend", started)
    graph.add_edge(TraceEdge("prompt", "recommendation", EdgeKind.DIRECT))

    metric = "cosine similarity" if fixed else "raw dot product"
    lines = [
        "Offline vector RAG demo (in-memory corpus, mocked embeddings and model)",
        f"Ranking metric: {metric}",
        *(f"  {rank}. {chunk.source_id} ({score:.3f}){' -> prompt' if rank == 1 else ''}"
          for rank, (score, chunk) in enumerate(top_two, start=1)),
        "Expected recommendation: Wetland Planting Guide.",
        answer,
    ]
    if recording_path is not None:
        output = write_recording(graph, recording_path)
        lines.extend(["", f"Portable recording: {output}",
                      f'rudriq replay "{output}" --target recommendation'])
    return "\n".join(lines)
