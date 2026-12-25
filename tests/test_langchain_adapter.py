"""Verify metadata-only attribution through real LangChain callback dispatch."""

from __future__ import annotations

import asyncio
import json

import pytest

from rudriq.analyzer.trace_diff import check_sources, compare_traces, unresolved_prompt_sources
from rudriq.cli import main
from rudriq.core.schema import NodeKind
from rudriq.core.span_attributes import RUDRIQ_PROMPT_VERIFICATION
from rudriq.recording import read_recording, write_recording

pytest.importorskip("langchain_core", reason="requires the langchain extra")
from langchain_core.documents import Document  # noqa: E402
from langchain_core.retrievers import BaseRetriever  # noqa: E402
from langsmith import tracing_context  # noqa: E402

from rudriq.adapters.langchain import LangChainRecorder  # noqa: E402


class FixtureRetriever(BaseRetriever):
    documents: list[Document]

    def _get_relevant_documents(self, query: str) -> list[Document]:
        if query == "error":
            raise RuntimeError("private-error details")
        return self.documents


@pytest.fixture(autouse=True)
def local_only():
    with tracing_context(enabled=False):
        yield


def test_sync_callback_stores_result_ranks_and_links_only_selected_documents(tmp_path):
    recorder = LangChainRecorder()
    retriever = FixtureRetriever(documents=[
        Document(id="returned-only", page_content="private-first document"),
        Document(id="internal-id", page_content="private-second document",
                 metadata={"rudriq.source_id": "selected", "other": "private-field"}),
    ])
    returned = retriever.invoke("private-question", config={"callbacks": [recorder], "run_name": "search"})
    # Copies keep the app's chunk identity through metadata, not Python id().
    prompt_id = recorder.record_prompt(
        [returned[1].model_copy()], prompt_text="Final context:\nprivate-second\tdocument",
    )
    path = recorder.write(tmp_path / "request.rq")
    assert json.loads(path.read_bytes())["schema_version"] == "rudriq.recording/2"
    graph = read_recording(path)
    assert [n.metadata["rudriq.step_key"] for n in graph.nodes if n.kind == NodeKind.RETRIEVAL] == [
        "search/rank-1", "search/rank-2",
    ]
    assert [n.metadata["rudriq.source_id"] for n in graph.get_lineage_parents(prompt_id)] == ["selected"]
    assert check_sources(graph, require={"selected"}, forbid={"returned-only"})["passed"]
    assert check_sources(graph, require={"returned-only"}, forbid=set(), scope="retrieval")["passed"]
    assert b"private-" not in path.read_bytes()
    assert b"internal-id" not in path.read_bytes()


def test_async_callback_keeps_concurrent_requests_separate():
    async def run(source_id):
        recorder = LangChainRecorder()
        retriever = FixtureRetriever(documents=[Document(id=source_id, page_content="sample")])
        docs = await retriever.ainvoke("query", config={"callbacks": [recorder]})
        recorder.record_prompt(docs, prompt_text=docs[0].page_content)
        return recorder.snapshot()

    async def parallel_requests():
        return await asyncio.gather(run("alpha"), run("beta"))

    alpha, beta = asyncio.run(parallel_requests())
    assert alpha.run_id != beta.run_id
    assert check_sources(alpha, require={"alpha"}, forbid=set())["passed"]
    assert check_sources(beta, require={"beta"}, forbid=set())["passed"]


def test_hybrid_reranking_and_repeated_chunk_do_not_make_coverage_incomplete(tmp_path):
    recorder = LangChainRecorder()
    repeated = Document(
        id="original-store-id", page_content="The current policy allows thirty days.",
        metadata={"rudriq.source_id": "keep"},
    )
    discarded = Document(id="discard", page_content="December memo about gift receipts.")
    for name in ("lexical", "semantic", "second-fetch"):
        copy = repeated.model_copy(update={"id": f"store-id-{name}"})
        retriever = FixtureRetriever(documents=[discarded, copy])
        retriever.invoke("query", config={"callbacks": [recorder], "run_name": name})
    reranked = repeated.model_copy(update={"metadata": {**repeated.metadata, "score": 0.9}})
    node_id = recorder.record_prompt(
        [reranked, repeated], prompt_text=["Use the policy.", repeated.page_content],
    )
    graph = read_recording(recorder.write(tmp_path / "verified.rq"))
    assert check_sources(graph, require={"keep"}, forbid={"discard"})["passed"]
    assert len(graph.get_lineage_parents(node_id)) == 3
    assert unresolved_prompt_sources(graph) == 0


def test_declared_subset_cannot_hide_archived_text_in_final_prompt(tmp_path, capsys):
    current = Document(id="returns:current", page_content="private-current text about thirty days.")
    archived = Document(id="returns:archived", page_content="private-archived text about fourteen days.")
    retriever = FixtureRetriever(documents=[current, archived])
    recorder = LangChainRecorder()
    retriever.invoke("private-question", config={"callbacks": [recorder]})
    good = recorder.record_prompt([current], prompt_text=current.page_content)
    baseline = recorder.snapshot()
    bad = recorder.record_prompt(
        [current], prompt_text=f"{current.page_content}\n{archived.page_content}",
        step_key="answer-2",
    )
    path = recorder.write(tmp_path / "hidden.rq")
    graph = read_recording(path)
    assert len(graph.get_lineage_parents(good)) == 1
    assert len(graph.get_lineage_parents(bad)) == 2
    assert b"private-" not in path.read_bytes()
    assert "private-" not in json.dumps(recorder.snapshot().to_dict())
    assert main(["check", str(path), "--forbid-source", "returns:archived", "--format", "json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["observed_forbidden_sources"] == ["returns:archived"]
    assert any("undeclared" in message for message in result["coverage_errors"])
    assert any("undeclared" in message for message in compare_traces(baseline, graph)["warnings"])


def test_unobserved_declared_or_mismatched_text_makes_coverage_incomplete(tmp_path):
    recorder = LangChainRecorder()
    retrieved = Document(id="a", page_content="Observed revision.")
    other = Document(id="b", page_content="Another source.")
    FixtureRetriever(documents=[retrieved, other]).invoke("query", config={"callbacks": [recorder]})
    replacement = retrieved.model_copy(update={"page_content": "Changed revision."})
    recorder.record_prompt([replacement, other], prompt_text="Changed revision.\nAnother source.")
    graph = read_recording(recorder.write(tmp_path / "partial.rq"))
    assert unresolved_prompt_sources(graph) == 1
    result = check_sources(graph, require={"b"}, forbid={"a"})
    assert result["sources"] == ["b"]
    assert not result["passed"]
    assert result["coverage_errors"] == ["1 prompt source(s) could not be linked."]


def test_cannot_tell_identical_text_with_different_source_ids_apart():
    recorder = LangChainRecorder()
    original = Document(id="original", page_content="An identical excerpt under a different ID.")
    copy = original.model_copy(update={"id": "copy"})
    FixtureRetriever(documents=[original, copy]).invoke("query", config={"callbacks": [recorder]})
    prompt = recorder.record_prompt([original, copy], prompt_text=original.page_content)
    graph = recorder.snapshot()
    assert not graph.get_lineage_parents(prompt)
    assert unresolved_prompt_sources(graph) == 2
    assert not check_sources(graph, require={"original"}, forbid=set())["passed"]


def test_matches_exact_revision_even_if_retriever_returns_same_id_twice():
    recorder = LangChainRecorder()
    current = Document(id="shared", page_content="Return window: 114 days.")
    old = current.model_copy(update={"page_content": "14 days"})
    FixtureRetriever(documents=[current, old]).invoke("query", config={"callbacks": [recorder]})
    prompt = recorder.record_prompt([current], prompt_text=current.page_content)
    graph = recorder.snapshot()
    parents = graph.get_lineage_parents(prompt)
    assert [parent.metadata["rudriq.step_key"] for parent in parents] == ["FixtureRetriever/rank-1"]
    assert check_sources(graph, require={"shared"}, forbid=set())["passed"]


def test_does_not_invent_full_match_across_chat_messages():
    recorder = LangChainRecorder()
    doc = Document(id="source", page_content="Submissions close on Friday.")
    FixtureRetriever(documents=[doc]).invoke("query", config={"callbacks": [recorder]})
    prompt = recorder.record_prompt([doc], prompt_text=["Submissions close", "on Friday."])
    graph = recorder.snapshot()
    assert not graph.get_lineage_parents(prompt)
    assert unresolved_prompt_sources(graph) == 1


def test_legacy_recording_replays_but_cannot_pass_prompt_check(tmp_path, capsys):
    recorder = LangChainRecorder()
    doc = Document(id="source", page_content="An observed source.")
    FixtureRetriever(documents=[doc]).invoke("query", config={"callbacks": [recorder]})
    assert recorder.record_prompt([doc])  # Existing callers without final text still run.
    prompt = recorder.record_prompt([doc], prompt_text=doc.page_content)
    graph = recorder.snapshot()
    graph.get_node(prompt).metadata.pop(RUDRIQ_PROMPT_VERIFICATION)
    legacy = write_recording(graph, tmp_path / "legacy.rq")
    assert json.loads(legacy.read_bytes())["schema_version"] == "rudriq.recording/1"
    assert main(["replay", str(legacy)]) == 0
    assert "no final-text verification" in capsys.readouterr().out
    assert main(["check", str(legacy), "--require-source", "source"]) == 2
    assert check_sources(graph, require={"source"}, forbid=set(), scope="retrieval")["passed"]


def test_unlabelled_retrieval_result_is_not_silently_excluded():
    recorder = LangChainRecorder()
    retriever = FixtureRetriever(documents=[Document(page_content="sample")])
    returned = retriever.invoke("query", config={"callbacks": [recorder]})
    recorder.record_prompt(returned, prompt_text="sample")
    graph = recorder.snapshot()
    assert unresolved_prompt_sources(graph) == 1
    assert not check_sources(graph, require=set(), forbid={"archived"}, scope="retrieval")["passed"]
    assert not check_sources(graph, require=set(), forbid={"archived"})["passed"]


def test_failed_retrieval_does_not_invent_results_or_retain_errors(tmp_path):
    recorder = LangChainRecorder()
    retriever = FixtureRetriever(documents=[])
    with pytest.raises(RuntimeError, match="private-error"):
        retriever.invoke("error", config={"callbacks": [recorder]})
    assert not recorder.snapshot().nodes
    assert b"private-error" not in recorder.write(tmp_path / "failed.rq").read_bytes()
