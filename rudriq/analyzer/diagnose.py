"""
Cross-domain root-cause localization.

When an LLM response changes between runs, this analyzer walks the
unified trace to identify which upstream operation most likely caused
the change. Adapts AutoLineage's deviation-weighted scoring algorithm
to operate across the data-lineage / LLM seam.

Stored runs use the same deviation ranking as the CLI. Calls without
a run ID preserve the original in-memory summary interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rudriq.analyzer.deviation_rca import DeviationRCA
from rudriq.core.schema import TraceGraph
from rudriq.core.tracker import get_tracker


@dataclass
class RootCause:
    """A single ranked candidate for the cause of an LLM behavior change."""

    node_id: str
    operation: str
    domain: str
    impact_score: float  # in [0.0, 1.0]
    evidence: dict[str, Any] = field(default_factory=dict)


def diagnose(
    target_metric: str | None = None,
    baseline_path: str | None = None,
    *,
    run_id: str | None = None,
    target_node_id: str | None = None,
    baseline_run_id: str | None = None,
    top: int = 5,
) -> dict[str, Any]:
    """Rank upstream suspects for a node in a stored run.

    Supply ``run_id`` and ``target_node_id`` together. The optional
    ``baseline_run_id`` enables structural comparison. Missing baselines
    fall back to single-run scoring with a warning in ``notes``.
    ``root_causes`` contains up to ``top`` candidate dictionaries, not
    verified causes. Without a run, the two legacy positional arguments
    only annotate the in-memory structural summary.
    """
    if top < 1:
        raise ValueError("top must be positive")
    if run_id is None:
        if target_node_id is not None or baseline_run_id is not None:
            raise ValueError("run_id is required for stored-run diagnosis")
        current = get_tracker().get_full_graph()
        return {
            "summary": {
                "node_count": current["node_count"],
                "version": current["version"],
                "target_metric": target_metric,
                "has_baseline": baseline_path is not None,
            },
            "root_causes": [],
            "notes": ["Legacy v0.0.1 summary only. Supply run_id and target_node_id to rank suspects."],
        }

    if target_metric is not None or baseline_path is not None:
        raise ValueError("use target_node_id and baseline_run_id with a stored run")
    if not target_node_id:
        raise ValueError("target_node_id (--target NODE_ID) is required with run_id")

    from rudriq.storage import get_default_storage

    storage = get_default_storage()
    graph = storage.load_run(run_id)
    if graph is None:
        raise LookupError(f"no run found with id {run_id}")

    baseline = storage.load_run(baseline_run_id) if baseline_run_id is not None else None
    result = diagnose_graph(graph, target_node_id, baseline=baseline, top=top)
    if baseline_run_id is not None and baseline is None:
        result["notes"].append(f"Baseline run {baseline_run_id} not found; using single-run scoring.")
    return result


def diagnose_graph(
    graph: TraceGraph,
    target_node_id: str,
    *,
    baseline: TraceGraph | None = None,
    top: int = 5,
) -> dict[str, Any]:
    """Rank upstream suspects in a graph without opening a trace store."""
    if top < 1:
        raise ValueError("top must be positive")
    if graph.get_node(target_node_id) is None:
        raise ValueError(f"target node {target_node_id} not found in run {graph.run_id}")
    candidates = DeviationRCA(baseline_graph=baseline).analyze(graph, target_node_id)
    return {
        "summary": {
            "run_id": graph.run_id,
            "target_node_id": target_node_id,
            "node_count": len(graph.nodes),
            "has_baseline": baseline is not None,
        },
        "root_causes": [candidate.to_dict() for candidate in candidates[:top]],
        "notes": ["Heuristic ranking by deviation, not a causal proof."],
    }
