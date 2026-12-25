"""Verify RudriQ against LangChain's external Retrieval Agent template."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langsmith import tracing_context

from rudriq.adapters.langchain import LangChainRecorder

_QUESTION = "How many days do I have to return an online purchase?"
_DOCUMENTS = (
    Document(id="policy:current", page_content="Unused items can be returned within 30 days.",
             metadata={"archived": False}),
    Document(id="policy:archived", page_content="Unused items could be returned within 14 days.",
             metadata={"archived": True}),
)


class FixtureEmbeddings(Embeddings):
    """Make the archived document rank first unless the filter is applied."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.3] if "30 days" in text else [1.0, 0.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def _answer(prompt: PromptValue) -> AIMessage:
    system = prompt.to_messages()[0].content
    windows = re.findall(r"(\d+) days", str(system))
    if len(windows) != 1:
        raise RuntimeError("The upstream response prompt did not contain exactly one policy.")
    return AIMessage(content=f"Return window: {windows[0]} days.")


async def run_pilot(app_src: Path, output_dir: Path) -> None:
    """Invoke the upstream graph twice with local services and a prompt hook."""
    sys.path.insert(0, str(app_src))
    try:
        app = importlib.import_module("retrieval_graph.graph")
    finally:
        sys.path.pop(0)
    if not Path(app.__file__).resolve().is_relative_to(app_src):
        raise RuntimeError("Loaded a different retrieval_graph package than --app-dir.")
    store = InMemoryVectorStore(embedding=FixtureEmbeddings())
    store.add_documents(list(_DOCUMENTS))
    format_docs = app.format_docs
    output_dir.mkdir(parents=True, exist_ok=True)

    async def record(*, include_archived: bool, filename: str) -> None:
        recorder = LangChainRecorder()
        selected: list[Document] = []
        search_options: dict = {"k": 1}
        if not include_archived:
            search_options["filter"] = lambda doc: not doc.metadata["archived"]

        @contextmanager
        def make_retriever(_: RunnableConfig) -> Iterator[VectorStoreRetriever]:
            yield store.as_retriever(search_kwargs=search_options)

        def recorded_format_docs(docs: list[Document]) -> str:
            selected[:] = docs
            return format_docs(docs)

        def recorded_answer(prompt: PromptValue) -> AIMessage:
            parts: list[str] = []
            for message in prompt.to_messages():
                if not isinstance(message.content, str):
                    raise TypeError("The offline pilot expects text-only messages.")
                parts.append(message.content)
            recorder.record_prompt(selected, prompt_text=parts, step_key="answer-context")
            return _answer(prompt)

        # Preserve the upstream query, retrieve and respond nodes, including
        # their actual LangGraph state passing and response prompt template.
        with (
            patch.object(app.retrieval, "make_retriever", make_retriever),
            patch.object(app, "load_chat_model", return_value=RunnableLambda(recorded_answer)),
            patch.object(app, "format_docs", recorded_format_docs),
            tracing_context(enabled=False),
        ):
            result = await app.graph.ainvoke(
                {"messages": [("user", _QUESTION)]},
                config={"callbacks": [recorder], "configurable": {"user_id": "local-pilot"}},
            )
        print(f"{filename}: {result['messages'][-1].content}")
        recorder.write(output_dir / filename)

    await record(include_archived=False, filename="good.rq")
    await record(include_archived=True, filename="bad.rq")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, required=True, help="Upstream template checkout.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder for the two .rq files.")
    args = parser.parse_args(argv)
    app_src = args.app_dir.resolve() / "src"
    if not (app_src / "retrieval_graph" / "graph.py").is_file():
        parser.error("--app-dir must point to a LangChain Retrieval Agent template checkout")
    started = perf_counter()
    asyncio.run(run_pilot(app_src, args.output_dir))
    print(f"Recorded two requests in {perf_counter() - started:.2f}s (after Python imports).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
