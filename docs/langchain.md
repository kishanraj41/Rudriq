# Add RudriQ to LangChain

The [bundled policy example](../examples/langchain_rag.py) uses a real LangChain
retriever, a prompt template, a local corpus, and an offline answer stub.
Removing the active-policy filter changes the answer from 30 days to 14 days.
Run these commands from a RudriQ checkout:

```bash
python -m pip install -e ".[langchain]"
python examples/langchain_rag.py --output langchain-good.rq
python examples/langchain_rag.py --include-archived --output langchain-bad.rq
rudriq diff langchain-good.rq langchain-bad.rq
rudriq check langchain-good.rq --require-source returns:current --forbid-source returns:archived
```

In your app, use one recorder per request:

```python
from rudriq.adapters.langchain import LangChainRecorder

recorder = LangChainRecorder()
results = retriever.invoke(
    question,
    config={"callbacks": [recorder], "run_name": "policy-search"},
)
selected = results[:1]  # Use your application's filtering or reranking here.
prompt = template.format(
    question=question,
    context="\n".join(doc.page_content for doc in selected),
)
recorder.record_prompt(selected)
recorder.write("request.rq")
```

Set a stable, safe chunk ID in `Document.id` or `Document.metadata["rudriq.source_id"]`.
Pass only the documents that actually reached the prompt. The recorder doesn't
inspect prompt text or infer usage from retrieval alone. Missing or ambiguous
source IDs leave coverage incomplete, so the prompt check cannot silently pass.
The adapter records identifiers and timings, not document text, queries,
prompts, or completions. It doesn't control other callbacks or telemetry
exporters. The bundled example explicitly disables LangSmith.

## Try it in an external LangGraph app

The [Retrieval Agent template](https://github.com/langchain-ai/retrieval-agent-template/tree/bf0b20c0bcb74044303e90522a7162f67a3a0a0b)
pilot runs the upstream graph's query, retrieval, and response nodes. The
[harness](../examples/retrieval_agent_pilot.py) wraps the existing document
formatter and substitutes local embeddings, a real LangChain in-memory vector
store, and a stubbed model. The upstream app requires Python 3.11+.

```bash
gh repo clone langchain-ai/retrieval-agent-template ../retrieval-agent-pilot
git -C ../retrieval-agent-pilot switch --detach bf0b20c0bcb74044303e90522a7162f67a3a0a0b
python -m pip install -e ".[langchain]" "langchain==1.7.1" "langgraph==1.3.6" numpy
python examples/retrieval_agent_pilot.py --app-dir ../retrieval-agent-pilot --output-dir pilot-recordings
rudriq diff pilot-recordings/good.rq pilot-recordings/bad.rq
rudriq check pilot-recordings/good.rq --require-source policy:current --forbid-source policy:archived
rudriq check pilot-recordings/bad.rq --require-source policy:current --forbid-source policy:archived
```

The last command should exit `1`: dropping the archive filter lets
`policy:archived` reach the prompt and changes the stubbed answer from 30 days
to 14. This tests the integration inside a third-party app, not live provider
behavior.
