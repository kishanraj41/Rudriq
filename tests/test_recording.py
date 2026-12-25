"""Compatibility, privacy and validation tests for portable trace recordings."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from rudriq.analyzer.diagnose import diagnose_graph
from rudriq.cli import main
from rudriq.core.schema import EdgeKind, LinkMethod, NodeKind, TraceEdge, TraceGraph, TraceNode
from rudriq.recording import read_recording, write_recording


def _graph(run_id: str = "incident", rows: int = 2) -> TraceGraph:
    now = datetime(2026, 12, 24, tzinfo=timezone.utc)
    return TraceGraph(
        run_id=run_id,
        created_at=now,
        metadata={"customer": "private-customer"},
        nodes=[
            TraceNode("data", NodeKind.DATA_TRANSFORM, "pandas", "filter", now, metadata={
                "path": "private-source.csv",
                "autolineage.shape": [rows],
                "autolineage.columns": ["private-column"],
                "rudriq.content_preview": "private-document",
            }, content_hash="private-hash"),
            TraceNode("chat", NodeKind.LLM_CHAT, "openai", "chat", now, now + timedelta(seconds=1),
                      metadata={
                          "gen_ai.request.model": "mock-model",
                          "gen_ai.usage.input_tokens": 23,
                          "gen_ai.input.messages": "private-prompt",
                          "rudriq.completion_preview": "private-completion",
                          "nested": {"tool_result": "private-tool-result"},
                      }),
        ],
        edges=[
            TraceEdge("data", "chat", EdgeKind.LINEAGE_LINK, 0.7, LinkMethod.SUBSTRING,
                      {"excerpt": "private-excerpt"}),
        ],
    )


def test_recording_is_deterministic_and_drops_content_even_when_capture_is_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("RUDRIQ_CAPTURE_CONTENT", "true")
    graph = _graph()
    path = write_recording(graph, tmp_path / "run.rq")
    first = path.read_bytes()
    write_recording(graph, path)
    assert first == path.read_bytes()
    assert b"private-" not in first
    replayed = read_recording(path)
    assert replayed.created_at == graph.created_at
    assert replayed.get_node("chat").duration_ms == 1000
    assert replayed.get_node("data").metadata["autolineage.columns"] == 1
    assert replayed.get_node("chat").metadata["gen_ai.usage.input_tokens"] == 23
    assert replayed.edges[0].link_method == LinkMethod.SUBSTRING
    assert replayed.edges[0].confidence == 0.7
    assert replayed.get_node("data").content_hash is None


def test_replay_baseline_has_same_diagnosis_as_original_graphs(tmp_path, capsys):
    incident = _graph()
    baseline = _graph("baseline", rows=8)
    path = write_recording(incident, tmp_path / "incident.rq")
    reference = write_recording(baseline, tmp_path / "baseline.rq")
    assert main(["replay", str(path), "--target", "chat", "--baseline", str(reference),
                 "--format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["diagnosis"] == diagnose_graph(incident, "chat", baseline=baseline)
    assert result["diagnosis"]["root_causes"][0]["evidence"]["structural_deviation"] > 0


def test_incomplete_legacy_trace_has_missing_coverage_warnings(tmp_path, capsys):
    graph = _graph()
    graph.nodes.pop()
    path = write_recording(graph, tmp_path / "partial.rq")
    assert main(["replay", str(path), "--format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["trace"]["edge_count"] == 1
    assert result["warnings"] == [
        "No LLM calls were recorded.", "1 linked operation(s) are missing from the recording.",
    ]
    assert main(["replay", str(path), "--target", "chat"]) == 1
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize(("mutation", "message"), [
    (lambda doc: doc.update(schema_version="rudriq.recording/999"), "Unsupported"),
    (lambda doc: doc.update(created_at="2026-12-24T11:00:00"), "include an offset"),
    (lambda doc: doc["nodes"].append(doc["nodes"][0]), "Duplicate recording node"),
    (lambda doc: doc["nodes"][0].update(kind="future_kind"), "Unknown NodeKind"),
    (lambda doc: doc["nodes"][0]["metadata"].update(prompt="secret"), "node metadata"),
    (lambda doc: doc["edges"][0].update(confidence=True), "edge confidence"),
    (lambda doc: doc["edges"][0].update(confidence=2), "edge confidence"),
])
def test_rejects_invalid_recordings(tmp_path, mutation, message):
    path = write_recording(_graph(), tmp_path / "invalid.rq")
    payload = json.loads(path.read_bytes())
    mutation(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_recording(path)


@pytest.mark.parametrize("data", [b'{"x":0,"x":1}', b'{"value":NaN}', b"{", b"\xff"])
def test_replay_fails_cleanly_on_malformed_json(tmp_path, capsys, data):
    path = tmp_path / "bad.rq"
    path.write_bytes(data)
    assert main(["replay", str(path)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err.startswith("error:")


def test_invalid_or_oversized_export_does_not_replace_valid_file(tmp_path, monkeypatch):
    path = write_recording(_graph(), tmp_path / "run.rq")
    original = path.read_bytes()
    graph = _graph()
    graph.nodes.append(graph.nodes[0])
    with pytest.raises(ValueError, match="Duplicate recording node"):
        write_recording(graph, path)
    monkeypatch.setattr("rudriq.recording.MAX_RECORDING_BYTES", 10)
    with pytest.raises(ValueError, match="size limit"):
        write_recording(_graph(), path)
    with pytest.raises(ValueError, match="size limit"):
        read_recording(path)
    assert path.read_bytes() == original
