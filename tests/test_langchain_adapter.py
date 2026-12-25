"""Verify metadata-only attribution through real LangChain callback dispatch."""

from __future__ import annotations

import asyncio

import pytest

from rudriq.analyzer.trace_diff import check_sources, unresolved_prompt_sources
from rudriq.core.schema import NodeKind
from rudriq.recording import read_recording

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
    prompt_id = recorder.record_prompt([returned[1].model_copy()])
    path = recorder.write(tmp_path / "request.rq")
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
        recorder.record_prompt(docs)
        return recorder.snapshot()

    async def parallel_requests():
        return await asyncio.gather(run("alpha"), run("beta"))

    alpha, beta = asyncio.run(parallel_requests())
    assert alpha.run_id != beta.run_id
    assert check_sources(alpha, require={"alpha"}, forbid={"beta"})["passed"]
    assert check_sources(beta, require={"beta"}, forbid={"alpha"})["passed"]


def test_ambiguous_or_unobserved_inputs_make_prompt_coverage_incomplete(tmp_path):
    recorder = LangChainRecorder()
    duplicate = Document(id="duplicated", page_content="sample")
    unique = Document(id="unique", page_content="sample")
    docs = FixtureRetriever(documents=[duplicate, duplicate.model_copy(), unique])
    docs.invoke("query", config={"callbacks": [recorder]})
    recorder.record_prompt([duplicate, unique, Document(id="unobserved", page_content="sample")])
    graph = read_recording(recorder.write(tmp_path / "partial.rq"))
    assert unresolved_prompt_sources(graph) == 2
    result = check_sources(graph, require={"unique"}, forbid={"some-other-source"})
    assert result["sources"] == ["unique"]
    assert not result["passed"]
    assert result["coverage_errors"] == ["2 prompt source(s) could not be linked."]


def test_unlabelled_retrieval_result_is_not_silently_excluded():
    recorder = LangChainRecorder()
    retriever = FixtureRetriever(documents=[Document(page_content="sample")])
    returned = retriever.invoke("query", config={"callbacks": [recorder]})
    recorder.record_prompt(returned)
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
