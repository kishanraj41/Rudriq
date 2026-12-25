"""Exercise process-global OTel configuration in fresh, offline interpreters."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rudriq.core.schema import EdgeKind, LinkMethod, NodeKind
from rudriq.storage.duckdb_backend import DuckDBStorage

_OFFLINE = """
import sys
attempts = []
def guard(event, args):
    # asyncio on Windows builds its wake-up pipe with a loopback socketpair.
    if event == 'socket.connect' and sys.platform == 'win32':
        if args[1][0] in ('127.0.0.1', '::1') and sys._getframe(1).f_code.co_name == '_fallback_socketpair':
            return
    if event in ('socket.connect', 'socket.getaddrinfo'):
        attempts.append(event)
        raise AssertionError(event)
sys.addaudithook(guard)
"""


def _run(home: Path, script: str) -> str:
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "TRACELOOP_API_KEY", "TRACELOOP_TRACE_CONTENT",
                "RUDRIQ_CAPTURE_CONTENT", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"):
        env.pop(key, None)
    env["RUDRIQ_HOME"] = str(home)
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _OFFLINE + script + "\nassert not attempts, attempts"],
        capture_output=True, encoding="utf-8", env=env, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_demo_records_and_links_sdk_calls_offline(tmp_path):
    pytest.importorskip("autolineage")
    pytest.importorskip("openai")
    pytest.importorskip("opentelemetry.instrumentation.openai")
    output = _run(tmp_path, """
import os
from pathlib import Path
from rudriq.cli import main
assert main(["demo", "--output", str(Path(os.environ["RUDRIQ_HOME"]) / "demo.rq")]) == 0
from opentelemetry import trace
import rudriq.auto
assert rudriq.auto.install_processor(trace.get_tracer_provider()) is rudriq.auto.get_processor()
""")
    assert "Expected fee: $0. Recorded answer: The refund fee is $15." in output
    match = re.search(r"rudriq diagnose --run-id (\w+) --target (\w+)", output)
    assert match, output
    run_id, target = match.groups()
    db = DuckDBStorage(db_path=tmp_path / "traces.duckdb")
    try:
        graph = db.load_run(run_id)
        assert graph is not None
        assert graph.get_node(target).kind == NodeKind.LLM_CHAT
        llm = [n for n in graph.nodes if n.kind in (NodeKind.LLM_CHAT, NodeKind.LLM_EMBEDDING)]
        assert len(llm) == 2
        links = [e for e in graph.edges if e.kind == EdgeKind.LINEAGE_LINK]
        assert {e.child_id for e in links} == {n.node_id for n in llm}
        assert all(graph.get_node(e.parent_id).operation == "filter" for e in links)
        assert any(e.link_method == LinkMethod.OBJECT_IDENTITY for e in links)
        stored = str(graph.to_dict())
        assert "Customers returning unused goods" not in stored
        assert "What is the fee?" not in stored
        assert "The refund fee is" not in stored
    finally:
        db.close()

    recording = tmp_path / "demo.rq"
    clean_home = tmp_path / "clean-replay"
    replay = _run(clean_home, f"""
import duckdb
from rudriq.cli import main
def refuse_database(*args, **kwargs):
    raise AssertionError("replay attempted to connect to DuckDB")
duckdb.connect = refuse_database
assert main(["replay", {str(recording)!r}, "--target", {target!r}, "--format", "json"]) == 0
assert "openai" not in sys.modules and "rudriq.auto" not in sys.modules
""")
    data = json.loads(replay)
    assert data["trace"]["node_count"] == 4
    assert not data["warnings"]
    assert data["diagnosis"]["root_causes"][0]["operation"] == "filter"
    assert not clean_home.exists()


def test_existing_provider_preserved_and_manual_setup_has_no_auto_side_effect(tmp_path):
    _run(tmp_path, """
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from rudriq.processors import RudriQSpanProcessor
RudriQSpanProcessor()
assert "rudriq.auto" not in sys.modules
provider = TracerProvider()
trace.set_tracer_provider(provider)
import rudriq.auto
from rudriq.storage import get_default_storage
assert trace.get_tracer_provider() is provider
proc = rudriq.auto.get_processor()
assert rudriq.auto.install_processor(provider) is proc
with provider.get_tracer("test").start_as_current_span("custom"):
    pass
assert len(get_default_storage().load_run(proc.run_id).nodes) == 1
""")


def test_failed_recording_warns_once_without_logging_content(tmp_path, monkeypatch, caplog):
    from opentelemetry.sdk.trace import TracerProvider

    from rudriq.processors import RudriQSpanProcessor
    from rudriq.storage import duckdb_backend

    db = DuckDBStorage(db_path=tmp_path / "failed.duckdb")
    monkeypatch.setattr(duckdb_backend, "_default", db)
    provider = TracerProvider()
    processor = RudriQSpanProcessor()
    provider.add_span_processor(processor)
    db.close()
    tracer = provider.get_tracer("test")
    for _ in range(2):
        with tracer.start_as_current_span("private-input"):
            pass
    assert caplog.text.count("span capture failed") == 1
    assert processor.run_id in caplog.text
    assert "private-input" not in caplog.text


def test_provider_neutral_otel_span_links_and_replays(tmp_path):
    _run(tmp_path, """
import os
from pathlib import Path
from datetime import datetime, timezone
from opentelemetry.sdk.trace import TracerProvider
from rudriq.core.schema import NodeKind, TraceNode
from rudriq.linker import register_object_identity
from rudriq.processors import RudriQSpanProcessor
from rudriq.processors.linking import record_llm_input
from rudriq.cli import main
from rudriq.recording import read_recording
from rudriq.storage import get_default_storage

provider = TracerProvider()
processor = RudriQSpanProcessor()
provider.add_span_processor(processor)
storage = get_default_storage()
storage.save_node(
    TraceNode("source", NodeKind.DATA_READ, "pandas", "read_csv", datetime.now(timezone.utc)),
    run_id=processor.run_id,
)
docs = ["Synthetic policy"]
register_object_identity(docs, "source")
with provider.get_tracer("test").start_as_current_span("invoke model", attributes={
    "gen_ai.provider.name": "aws.bedrock",
    "gen_ai.operation.name": "chat",
    "gen_ai.usage.input_tokens": 12,
}) as span:
    span_id = format(span.get_span_context().span_id, "016x")
    record_llm_input(span_id, docs)

recording = Path(os.environ["RUDRIQ_HOME"]) / "bedrock.rq"
assert main(["record", "--run-id", processor.run_id, "--output", str(recording)]) == 0
graph = read_recording(recording)
node = graph.get_node(span_id)
assert node.kind == NodeKind.LLM_CHAT and node.library == "aws.bedrock"
assert node.metadata["gen_ai.usage.input_tokens"] == 12
assert [p.node_id for p in graph.get_lineage_parents(span_id)] == ["source"]
assert "openai" not in sys.modules
""")


def test_graph_recommendations_trace_selected_author_edge_and_chunk(tmp_path):
    wrong = tmp_path / "wrong-author.rq"
    fixed = tmp_path / "correct-author.rq"
    home = tmp_path / "no-database"
    output = _run(home, f"""
import duckdb
from rudriq.cli import main
def refuse_database(*args, **kwargs):
    raise AssertionError("GraphRAG demo attempted to connect to DuckDB")
duckdb.connect = refuse_database
assert main(["demo", "graph-rag", "--output", {str(wrong)!r}]) == 0
assert main(["demo", "graph-rag", "--fixed", "--output", {str(fixed)!r}]) == 0
assert "openai" not in sys.modules and "rudriq.auto" not in sys.modules
""")
    assert "Read next: Oral Histories of the City." in output
    assert "Read next: Wetland Planting Guide." in output
    assert not home.exists()

    for recording, author, chunk, excluded in [
        (wrong, "alex-history", "oral-histories:excerpt-1", "alex-ecology"),
        (fixed, "alex-ecology", "wetland-planting:excerpt-1", "alex-history"),
    ]:
        output = _run(home, f"""
from rudriq.cli import main
assert main(["replay", {str(recording)!r}, "--target", "recommendation", "--format", "json"]) == 0
""")
        payload = json.loads(output)
        assert not payload["warnings"]
        nodes = {n["node_id"]: n for n in payload["trace"]["nodes"]}
        assert f"authored-by:{excluded}" not in nodes
        assert nodes[f"authored-by:{author}"]["operation"] == "follow_authored_by_edge"
        assert nodes[f"chunk:{chunk}"]["kind"] == NodeKind.RETRIEVAL
        assert nodes["recommendation"]["kind"] == NodeKind.LLM_CHAT
        edges = {(e["parent_id"], e["child_id"], e["kind"]) for e in payload["trace"]["edges"]}
        assert (f"authored-by:{author}", f"chunk:{chunk}", "direct") in edges
        assert (f"chunk:{chunk}", "prompt", "lineage") in edges
        assert ("prompt", "recommendation", "direct") in edges
        assert f"authored-by:{author}" in {
            candidate["node_id"] for candidate in payload["diagnosis"]["root_causes"]
        }
        assert b"A collection of interviews" not in recording.read_bytes()
        assert b"A guide to planting native species" not in recording.read_bytes()
    assert not home.exists()


def test_vector_diff_and_source_gate_need_no_service_or_trace_store(tmp_path):
    baseline = str(tmp_path / "vector-good.rq")
    current = str(tmp_path / "vector-bad.rq")
    home = tmp_path / "no-database"
    stdout = _run(home, f"""
import duckdb
from rudriq.cli import main
def refuse_database(*args, **kwargs):
    raise AssertionError("offline vector workflow attempted to connect to DuckDB")
duckdb.connect = refuse_database
assert main(["demo", "vector-rag", "--fixed", "--output", {baseline!r}]) == 0
assert main(["demo", "vector-rag", "--output", {current!r}]) == 0
assert main(["diff", {baseline!r}, {current!r}]) == 0
assert main(["check", {baseline!r}, "--require-source", "wetland-guide:excerpt-1"]) == 0
assert main(["check", {current!r}, "--forbid-source", "bus-schedule:excerpt-1"]) == 1
assert "openai" not in sys.modules and "rudriq.auto" not in sys.modules
""")
    assert "wetland-guide:excerpt-1 (reached prompt) -> bus-schedule:excerpt-1 (reached prompt)" in stdout
    assert not home.exists()


def test_langchain_policy_regression_is_detected_by_offline_ci_gate(tmp_path):
    pytest.importorskip("langchain_core")
    examples = Path(__file__).resolve().parents[1] / "examples"
    example = str(examples / "langchain_rag.py")
    catalog = str(examples / "fixtures" / "returns_source_ids.json")
    baseline = str(tmp_path / "langchain-good.rq")
    current = str(tmp_path / "langchain-bad.rq")
    home = tmp_path / "no-database"
    stdout = _run(home, f"""
import os
import runpy
import duckdb
from rudriq.cli import main
os.environ["LANGSMITH_TRACING"] = "true"
def refuse_database(*args, **kwargs):
    raise AssertionError("LangChain recording attempted to connect to DuckDB")
duckdb.connect = refuse_database
app = runpy.run_path({example!r})["main"]
assert app(["--output", {baseline!r}]) == 0
assert app(["--include-archived", "--output", {current!r}]) == 0
assert main(["diff", {baseline!r}, {current!r}]) == 0
gate = ["--require-source", "returns:current", "--forbid-source", "returns:archived",
        "--source-catalog", {catalog!r}]
assert main(["check", {baseline!r}, *gate]) == 0
assert main(["check", {current!r}, *gate]) == 1
""")
    assert "Return window: 30 days." in stdout
    assert "Return window: 14 days." in stdout
    assert "returns:current (reached prompt) -> returns:archived (reached prompt)" in stdout
    assert "standard return window for an online purchase" not in Path(current).read_text(encoding="utf-8")
    assert not home.exists()
