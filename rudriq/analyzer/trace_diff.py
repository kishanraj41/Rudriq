"""Compare recorded operations and check source flow without rerunning the app."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from rudriq.core.schema import EdgeKind, NodeKind, TraceGraph, TraceNode
from rudriq.core.span_attributes import (
    FULL_TEXT_VERIFICATION,
    RUDRIQ_PROMPT_VERIFICATION,
    RUDRIQ_UNDECLARED_SOURCE_COUNT,
    RUDRIQ_UNRESOLVED_SOURCE_COUNT,
)

StepKey = tuple[str, str, str, str]
_FLOW_EDGES = (EdgeKind.DIRECT, EdgeKind.LINEAGE_LINK)


def _step_key(node: TraceNode) -> StepKey:
    key = node.metadata.get("rudriq.step_key")
    return node.kind.value, node.library, node.operation, key if isinstance(key, str) else ""


def _step(key: StepKey) -> dict[str, str]:
    kind, library, operation, label = key
    result = {"kind": kind, "library": library, "operation": operation}
    if label:
        result["step_key"] = label
    return result


def _source_id(node: TraceNode) -> str | None:
    value = node.metadata.get("rudriq.source_id")
    if isinstance(value, str) and value:
        return value
    # Earlier versions of the bundled GraphRAG demo put the source in
    # the node ID. Never assume that arbitrary span IDs encode a source.
    if node.library == "graph-demo":
        prefix = {
            "follow_authored_by_edge": "authored-by:",
            "retrieve_author_article": "chunk:",
        }.get(node.operation)
        if prefix and node.node_id.startswith(prefix):
            return node.node_id[len(prefix):] or None
    return None


@dataclass(frozen=True)
class _PromptFlow:
    ancestry: set[str]
    has_prompt: bool
    missing: set[str]
    coverage_notes: tuple[str, ...]


def _prompt_count(graph: TraceGraph, key: str) -> int:
    counts = (
        node.metadata.get(key)
        for node in graph.nodes if node.kind == NodeKind.PROMPT_ASSEMBLY
    )
    return sum(value for value in counts if type(value) is int and value > 0)


def unresolved_prompt_sources(graph: TraceGraph) -> int:
    """Count prompt inputs a recorder explicitly could not link."""
    return _prompt_count(graph, RUDRIQ_UNRESOLVED_SOURCE_COUNT)


def _unverified_prompts(graph: TraceGraph) -> set[str]:
    return {
        node.node_id for node in graph.nodes
        if node.kind == NodeKind.PROMPT_ASSEMBLY and node.library == "langchain"
        and node.metadata.get(RUDRIQ_PROMPT_VERIFICATION) != FULL_TEXT_VERIFICATION
    }


def prompt_verification_warnings(graph: TraceGraph) -> tuple[str, ...]:
    """Explain which recorded prompt-source claims are incomplete."""
    notes = []
    if unverified := _unverified_prompts(graph):
        notes.append(f"{len(unverified)} LangChain prompt(s) have no final-text verification; re-record.")
    if unresolved := unresolved_prompt_sources(graph):
        notes.append(f"{unresolved} prompt source(s) could not be linked.")
    if undeclared := _prompt_count(graph, RUDRIQ_UNDECLARED_SOURCE_COUNT):
        notes.append(f"{undeclared} undeclared retrieved chunk(s) matched the final prompt text.")
    return tuple(notes)


def _prompt_flow(graph: TraceGraph) -> _PromptFlow:
    known = {node.node_id for node in graph.nodes}
    unverified = _unverified_prompts(graph)
    parents: dict[str, list[str]] = defaultdict(list)
    missing: set[str] = set()
    for edge in graph.edges:
        if edge.kind not in _FLOW_EDGES:
            continue
        missing.update(nid for nid in (edge.parent_id, edge.child_id) if nid not in known)
        if edge.parent_id in known and edge.child_id in known:
            parents[edge.child_id].append(edge.parent_id)
    prompts = {node.node_id for node in graph.nodes if node.kind == NodeKind.PROMPT_ASSEMBLY}
    visited = set(prompts)
    pending = list(prompts - unverified)
    while pending:
        for parent in parents.get(pending.pop(), ()):
            if parent not in visited:
                visited.add(parent)
                pending.append(parent)
    return _PromptFlow(visited - prompts, bool(prompts), missing, prompt_verification_warnings(graph))


def _evidence(node: TraceNode, flow: _PromptFlow) -> dict[str, Any]:
    result = {}
    source_id = _source_id(node)
    if source_id is not None:
        result["source_id"] = source_id
    if node.kind == NodeKind.RETRIEVAL or source_id is not None:
        if node.node_id in flow.ancestry:
            result["reached_prompt"] = True
        else:
            complete = flow.has_prompt and not flow.missing and not flow.coverage_notes
            result["reached_prompt"] = False if complete else None
    return result


def _group(graph: TraceGraph) -> dict[StepKey, list[TraceNode]]:
    result: dict[StepKey, list[TraceNode]] = defaultdict(list)
    for node in graph.nodes:
        result[_step_key(node)].append(node)
    return result


def _links(graph: TraceGraph, matched: dict[str, StepKey]) -> Counter:
    return Counter(
        (matched[e.parent_id], matched[e.child_id], e.kind.value)
        for e in graph.edges if e.parent_id in matched and e.child_id in matched
    )


def _link_changes(counts: Counter) -> list[dict[str, Any]]:
    return [
        {"from": _step(parent), "to": _step(child), "kind": kind, "count": count}
        for (parent, child, kind), count in sorted(counts.items())
    ]


def compare_traces(baseline: TraceGraph, current: TraceGraph) -> dict[str, Any]:
    """Compare source IDs and graph structure, ignoring timestamps and span IDs.

    An operation signature must be unique on each side to align. Explicit
    ``rudriq.step_key`` labels can distinguish repeated operations. No
    positional matching is done for ambiguous groups.
    """
    before, after = _group(baseline), _group(current)
    baseline_flow, current_flow = _prompt_flow(baseline), _prompt_flow(current)
    matches_before: dict[str, StepKey] = {}
    matches_after: dict[str, StepKey] = {}
    changed, added, removed, ambiguous = [], [], [], []

    for key in sorted(before.keys() | after.keys()):
        left, right = before.get(key, []), after.get(key, [])
        step = _step(key)
        if len(left) > 1 or len(right) > 1:
            ambiguous.append({"step": step, "before_count": len(left), "after_count": len(right)})
        elif not left:
            added.append({"step": step, **_evidence(right[0], current_flow)})
        elif not right:
            removed.append({"step": step, **_evidence(left[0], baseline_flow)})
        else:
            matches_before[left[0].node_id] = key
            matches_after[right[0].node_id] = key
            old = _evidence(left[0], baseline_flow)
            new = _evidence(right[0], current_flow)
            if old != new:
                changed.append({"step": step, "before": old, "after": new})

    before_links = _links(baseline, matches_before)
    after_links = _links(current, matches_after)
    warnings = []
    for label, flow in (("Baseline", baseline_flow), ("Current", current_flow)):
        if not flow.has_prompt:
            warnings.append(f"{label} recording has no prompt assembly; prompt reach is unknown.")
        if flow.missing:
            warnings.append(f"{label} recording has {len(flow.missing)} missing lineage endpoint(s).")
        warnings.extend(f"{label}: {note}" for note in flow.coverage_notes)
    return {
        "changed_steps": changed,
        "added_steps": added,
        "removed_steps": removed,
        "ambiguous_steps": ambiguous,
        "added_links": _link_changes(after_links - before_links),
        "removed_links": _link_changes(before_links - after_links),
        "warnings": warnings,
    }


def check_sources(
    graph: TraceGraph, *, require: set[str], forbid: set[str], scope: str = "prompt",
    source_catalog: set[str] | None = None,
) -> dict[str, Any]:
    """Check exact source IDs among retrieval results or prompt ancestors."""
    if not require and not forbid:
        raise ValueError("specify at least one source to require or forbid")
    if require & forbid:
        raise ValueError("the same source cannot be both required and forbidden")
    if scope not in ("prompt", "retrieval"):
        raise ValueError("source check scope must be prompt or retrieval")

    if source_catalog is not None and (
        not source_catalog or not all(
            isinstance(source, str) and 0 < len(source) <= 512 and source.isprintable()
            for source in source_catalog
        )
    ):
        raise ValueError("source catalog must contain nonempty printable IDs of at most 512 characters")

    flow = _prompt_flow(graph) if scope == "prompt" else None
    retrieved = {
        source for node in graph.nodes if node.kind == NodeKind.RETRIEVAL
        if (source := _source_id(node)) is not None
    }
    candidates = (
        (node for node in graph.nodes if node.node_id in flow.ancestry)
        if flow is not None
        else (node for node in graph.nodes if node.kind == NodeKind.RETRIEVAL)
    )
    sources: set[str] = set()
    unlabelled = 0
    for node in candidates:
        source = _source_id(node)
        if source is not None:
            sources.add(source)
        elif node.kind == NodeKind.RETRIEVAL:
            unlabelled += 1

    coverage_errors = []
    if flow is not None:
        if not flow.has_prompt:
            coverage_errors.append("No prompt assembly was recorded.")
        elif not sources:
            coverage_errors.append("No labelled sources were linked upstream of a prompt.")
        if flow.missing:
            coverage_errors.append("Recording contains missing lineage endpoints.")
        coverage_errors.extend(flow.coverage_notes)
    elif not sources:
        coverage_errors.append("No labelled retrieval sources were recorded.")
    if unlabelled:
        location = " upstream of a prompt" if flow is not None else ""
        coverage_errors.append(f"{unlabelled} retrieval step(s){location} have no source ID.")
    # Absence only proves anything once a rule's ID belongs to an observed
    # namespace or an independently supplied catalog for the app's corpus.
    known = retrieved | sources if source_catalog is None else source_catalog
    unknown_forbidden = forbid - known
    for source in sorted(unknown_forbidden):
        coverage_errors.append(
            f"Forbidden source ID is unknown: {source!r}. Check the spelling and stable IDs "
            "or supply the corpus catalog."
        )
    uncatalogued = retrieved - source_catalog if source_catalog is not None else set()
    if uncatalogued:
        coverage_errors.append(
            f"{len(uncatalogued)} observed retrieval source ID(s) are not in the supplied catalog."
        )
    missing = require - sources
    forbidden = forbid & sources
    return {
        "passed": not (coverage_errors or missing or forbidden),
        "scope": scope,
        "sources": sorted(sources),
        "missing_required_sources": sorted(missing),
        "observed_forbidden_sources": sorted(forbidden),
        "unknown_forbidden_sources": sorted(unknown_forbidden),
        "uncatalogued_retrieval_sources": sorted(uncatalogued),
        "coverage_errors": coverage_errors,
    }
