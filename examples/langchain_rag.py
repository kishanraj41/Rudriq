"""Local LangChain policy lookup with a reproducible archived-document regression."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langsmith import tracing_context

from rudriq.adapters.langchain import LangChainRecorder

_DEFAULT_CORPUS = Path(__file__).with_name("fixtures") / "returns_policies.json"
_DEFAULT_QUERY = "What is the standard return window for an online purchase?"
_PROMPT = PromptTemplate.from_template(
    "Answer using only this policy excerpt:\n{context}\n\nQuestion: {question}"
)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class PolicyRetriever(BaseRetriever):
    """Rank the on-disk corpus using lexical overlap after a status filter."""

    documents: list[Document]
    include_archived: bool = False

    def _get_relevant_documents(self, query: str) -> list[Document]:
        terms = _terms(query)
        candidates = [
            (len(terms & _terms(doc.page_content)), doc)
            for doc in self.documents
            if self.include_archived or not doc.metadata["archived"]
        ]
        return [
            doc for score, doc in sorted(candidates, key=lambda pair: (-pair[0], pair[1].id or ""))[:2]
            if score
        ]


def _answer(prompt: str) -> str:
    """Offline stand-in for generation; derive the answer from actual prompt context."""
    context = prompt.split("\n\nQuestion:", 1)[0]
    days = re.search(r"\b(\d+) days\b", context)
    return f"Return window: {days[1]} days." if days else "No return window was found."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=_DEFAULT_CORPUS)
    parser.add_argument("--question", default=_DEFAULT_QUERY)
    parser.add_argument("--include-archived", action="store_true", help="Reproduce the missing filter.")
    parser.add_argument("--output", type=Path, required=True, metavar="FILE.rq")
    args = parser.parse_args(argv)

    policies = json.loads(args.corpus.read_text(encoding="utf-8"))
    docs = [
        Document(id=row["id"], page_content=row["text"], metadata={"archived": row["archived"]})
        for row in policies
    ]
    retriever = PolicyRetriever(documents=docs, include_archived=args.include_archived)
    recorder = LangChainRecorder()

    def assemble(inputs: dict) -> str:
        selected = inputs["documents"][:1]
        context = "\n".join(doc.page_content for doc in selected)
        prompt = _PROMPT.format(context=context, question=inputs["question"])
        recorder.record_prompt(selected, prompt_text=prompt)
        return prompt

    chain = RunnableParallel(
        question=RunnablePassthrough(),
        documents=retriever.with_config(run_name="policy-search"),
    ) | RunnableLambda(assemble) | RunnableLambda(_answer)
    # Keep this example offline even if the user's environment enables LangSmith.
    with tracing_context(enabled=False):
        answer = chain.invoke(args.question, config={"callbacks": [recorder]})
    print(answer)
    print(f"Recorded retrieval and prompt inputs in {recorder.write(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
