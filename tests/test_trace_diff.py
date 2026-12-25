"""Portable retrieval comparisons and CI source checks."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from rudriq.analyzer.trace_diff import check_sources, compare_traces
from rudriq.cli import main
from rudriq.core.schema import EdgeKind, NodeKind, TraceEdge, TraceGraph, TraceNode
from rudriq.recording import read_recording, write_recording


def _trace(prefix, sources, *, linked=(0,), keys=None, time_offset=0):
    start = datetime(2026, 12, 24, tzinfo=timezone.utc) + timedelta(days=time_offset)
    graph = TraceGraph(prefix, start)
    for i, source in enumerate(sources):
        metadata = {}
        if source is not None:
            metadata["rudriq.source_id"] = source
        if keys is not None:
            metadata["rudriq.step_key"] = keys[i]
        graph.add_node(TraceNode(f"{prefix}-{i}", NodeKind.RETRIEVAL, "test", "retrieve", start,
                                 metadata=metadata))
    graph.add_node(TraceNode(f"{prefix}-prompt", NodeKind.PROMPT_ASSEMBLY, "test", "prompt", start))
    for idx in linked:
        graph.add_edge(TraceEdge(f"{prefix}-{idx}", f"{prefix}-prompt", EdgeKind.LINEAGE_LINK))
    return graph


def test_ignores_run_ids_span_ids_timestamps_and_step_order():
    good = _trace("old", ["a", "b"], keys=["first", "second"])
    new = _trace("new", ["b", "a"], linked=(1,), keys=["second", "first"], time_offset=1)
    assert not any(compare_traces(good, new).values())


def test_reports_ambiguous_repeated_operations_without_guessing():
    good = _trace("old", ["a", "b"])
    new = _trace("new", ["c", "a"], linked=(1,))
    result = compare_traces(good, new)
    assert not result["changed_steps"]
    assert not result["added_links"]
    assert not result["removed_links"]
    assert result["ambiguous_steps"] == [
        {"step": {"kind": "retrieval", "library": "test", "operation": "retrieve"},
         "before_count": 2, "after_count": 2},
    ]


def test_reports_rewired_prompt_edges_even_if_all_sources_still_retrieved():
    good = _trace("old", ["a", "b"], keys=["first", "second"])
    new = _trace("new", ["a", "b"], linked=(1,), keys=["first", "second"])
    result = compare_traces(good, new)
    assert [entry["after"] for entry in result["changed_steps"]] == [
        {"source_id": "a", "reached_prompt": False},
        {"source_id": "b", "reached_prompt": True},
    ]
    assert result["removed_links"][0]["from"]["step_key"] == "first"
    assert result["added_links"][0]["from"]["step_key"] == "second"
    assert check_sources(new, require={"b"}, forbid={"a"})["passed"]


def test_added_and_removed_operations():
    good = _trace("old", ["a", "b"], keys=["first", "second"])
    new = _trace("new", ["a", "c"], keys=["first", "third"])
    result = compare_traces(good, new)
    assert result["removed_steps"][0]["source_id"] == "b"
    assert result["added_steps"][0]["source_id"] == "c"


def test_graph_demo_diff_supports_recordings_made_before_source_metadata(tmp_path, capsys):
    good, bad = tmp_path / "good.rq", tmp_path / "bad.rq"
    assert main(["demo", "graph-rag", "--fixed", "--output", str(good)]) == 0
    assert main(["demo", "graph-rag", "--output", str(bad)]) == 0
    capsys.readouterr()
    legacy = read_recording(bad)
    for node in legacy.nodes:
        node.metadata.pop("rudriq.source_id", None)
    write_recording(legacy, bad)
    assert main(["diff", str(good), str(bad)]) == 0
    result = capsys.readouterr().out
    assert "alex-ecology (reached prompt) -> alex-history (reached prompt)" in result
    assert "wetland-planting:excerpt-1 (reached prompt) -> oral-histories:excerpt-1" in result


@pytest.mark.parametrize(("scenario", "args", "exit_code"), [
    ("fixed", ["--require-source", "wetland-guide:excerpt-1"], 0),
    ("fixed", ["--forbid-source", "bus-schedule:excerpt-1"], 2),
    ("broken", ["--require-source", "wetland-guide:excerpt-1"], 1),
    ("broken", ["--forbid-source", "bus-schedule:excerpt-1"], 1),
    ("broken", ["--forbid-source", "wetland-guide:excerpt-1"], 0),
    ("broken", ["--scope", "retrieval", "--require-source", "wetland-guide:excerpt-1"], 0),
    ("broken", ["--scope", "retrieval", "--forbid-source", "wetland-guide:excerpt-1"], 1),
    ("broken", [], 2),
    ("broken", ["--require-source", "same", "--forbid-source", "same"], 2),
])
def test_vector_source_gate_exit_codes(tmp_path, capsys, scenario, args, exit_code):
    path = tmp_path / "run.rq"
    flags = ["--fixed"] if scenario == "fixed" else []
    assert main(["demo", "vector-rag", "--output", str(path), *flags]) == 0
    capsys.readouterr()
    assert main(["check", str(path), "--format", "json", *args]) == exit_code
    if exit_code != 2:
        data = json.loads(capsys.readouterr().out)
        assert data["passed"] == (exit_code == 0)
        assert not data["coverage_errors"]


def test_check_fails_closed_when_coverage_is_incomplete(tmp_path, capsys):
    graph = _trace("run", ["a", None], linked=(0, 1))
    graph.add_edge(TraceEdge("unknown", "run-prompt", EdgeKind.LINEAGE_LINK))
    path = write_recording(graph, tmp_path / "partial.rq")
    assert main(["check", str(path), "--require-source", "a", "--format", "json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"]
    assert len(result["coverage_errors"]) == 2


@pytest.mark.parametrize("scope", ["prompt", "retrieval"])
def test_catalog_validates_typo_and_ids_even_when_forbidden_source_is_absent(tmp_path, capsys, scope):
    catalog = tmp_path / "source-ids.json"
    catalog.write_text(json.dumps(["current", "archived"]), encoding="utf-8")
    current = write_recording(_trace("fixed", ["current"]), tmp_path / "fixed.rq")
    generated = write_recording(_trace("generated", ["random-store-id"]), tmp_path / "ids.rq")
    options = ["--format", "json", "--scope", scope]
    with_catalog = [*options, "--source-catalog", str(catalog)]
    assert main(["check", str(current), *options, "--forbid-source", "archvied"]) == 2
    assert json.loads(capsys.readouterr().out)["unknown_forbidden_sources"] == ["archvied"]
    assert main(["check", str(current), *with_catalog, "--forbid-source", "archvied"]) == 2
    assert json.loads(capsys.readouterr().out)["unknown_forbidden_sources"] == ["archvied"]
    assert main(["check", str(current), *with_catalog, "--forbid-source", "archived"]) == 0
    capsys.readouterr()
    assert main(["check", str(generated), *with_catalog, "--forbid-source", "archived"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["uncatalogued_retrieval_sources"] == ["random-store-id"]
    assert not result["unknown_forbidden_sources"]


@pytest.mark.parametrize("value", [{"current": 3}, ["current", {}], [], [" "] + ["\n"]])
def test_rejects_malformed_source_catalog(tmp_path, capsys, value):
    catalog = tmp_path / "source-ids.json"
    catalog.write_text(json.dumps(value), encoding="utf-8")
    path = write_recording(_trace("run", ["current"]), tmp_path / "run.rq")
    assert main(["check", str(path), "--require-source", "current",
                 "--source-catalog", str(catalog)]) == 2
    assert capsys.readouterr().err.startswith("error: source catalog")


def test_no_prompt_or_sibling_edges_are_not_proof_of_exclusion():
    no_prompt = _trace("trace", ["a"], linked=())
    no_prompt.nodes.pop()
    assert not check_sources(no_prompt, require=set(), forbid={"a"})["passed"]
    assert check_sources(no_prompt, require={"a"}, forbid=set(), scope="retrieval")["passed"]
    sibling = _trace("trace", ["a"], linked=())
    sibling.add_edge(TraceEdge("trace-0", "trace-prompt", EdgeKind.SIBLING))
    result = check_sources(sibling, require=set(), forbid={"a"})
    assert not result["passed"]
    assert result["sources"] == []


def test_vector_diff_distinguishes_prompt_bound_and_retrieved_only(tmp_path, capsys):
    good, bad = tmp_path / "good.rq", tmp_path / "bad.rq"
    assert main(["demo", "vector-rag", "--fixed", "--output", str(good)]) == 0
    assert main(["demo", "vector-rag", "--output", str(bad)]) == 0
    output = capsys.readouterr().out
    assert "Read next: City Bus Schedule." in output
    assert "Read next: Wetland Planting Guide." in output
    assert main(["diff", str(good), str(bad), "--format", "json"]) == 0
    diff = json.loads(capsys.readouterr().out)
    top, second = diff["changed_steps"]
    assert top["step"]["step_key"] == "rank-1"
    assert top["after"] == {"source_id": "bus-schedule:excerpt-1", "reached_prompt": True}
    assert second["step"]["step_key"] == "rank-2"
    assert second["after"] == {"source_id": "wetland-guide:excerpt-1", "reached_prompt": False}
    assert not diff["ambiguous_steps"]


def test_diff_invalid_input_fails_without_partial_output(tmp_path, capsys):
    path = tmp_path / "bad.rq"
    path.write_text("invalid", encoding="utf-8")
    assert main(["diff", str(path), str(path), "--format", "json"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert not captured.out
