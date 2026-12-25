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
rudriq check langchain-good.rq --source-catalog examples/fixtures/returns_source_ids.json --require-source returns:current --forbid-source returns:archived
rudriq check langchain-bad.rq --source-catalog examples/fixtures/returns_source_ids.json --require-source returns:current --forbid-source returns:archived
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
recorder.record_prompt(selected, prompt_text=prompt)
recorder.write("request.rq")
```

Set a stable, safe chunk ID in `Document.id` or `Document.metadata["rudriq.source_id"]`.
Prefer the metadata field when your store auto-generates IDs. Pass both the
selected documents and the exact text sent to the model after final formatting.
For chats, pass the text of each message separately as `prompt_text=[...]`.

The recorder looks for whole retrieved chunks in that text after whitespace
normalization. A chunk that appears without being declared, a declared chunk
it can't find and identify, or the same text under conflicting IDs makes
coverage incomplete. Repeated copies with the same stable ID and text are
valid; the trace retains their retrieval operations. The check cannot verify
content from unobserved retrievers, excerpts or paraphrases that no longer
match the original chunks, or changes made after this hook. Record every model
prompt you want checked.

Chunk text is held only in the recorder's request-local memory. Snapshots and
`.rq` files contain IDs, timings, links, and counts, not query, prompt, document,
or completion text. The adapter does not control other callbacks or exporters.
The bundled example disables LangSmith explicitly.

Without a catalog, a forbidden ID must be observed in the recording even if it
never reached the prompt. When the application filters the ID out before
retrieval, pass `--source-catalog` with a JSON array from your corpus's stable ID
inventory. The catalog also catches returned IDs outside that inventory.
List-only calls and older LangChain recordings still replay, but prompt-scope
checks require a fresh recording with final text.

## Try it in an external LangGraph app

The [Retrieval Agent template](https://github.com/langchain-ai/retrieval-agent-template/tree/bf0b20c0bcb74044303e90522a7162f67a3a0a0b)
pilot runs the upstream graph's query, retrieval, and response nodes. The
[harness](../examples/retrieval_agent_pilot.py) tracks selected documents at
the formatter and verifies them against the final messages at the model
boundary. It substitutes local embeddings, a real LangChain in-memory vector
store, and a stubbed model. The upstream app requires Python 3.11+.

```bash
gh repo clone langchain-ai/retrieval-agent-template ../retrieval-agent-pilot
git -C ../retrieval-agent-pilot switch --detach bf0b20c0bcb74044303e90522a7162f67a3a0a0b
python -m pip install -e ".[langchain]" "langchain==1.7.1" "langgraph==1.3.6" numpy
python examples/retrieval_agent_pilot.py --app-dir ../retrieval-agent-pilot --output-dir pilot-recordings
rudriq diff pilot-recordings/good.rq pilot-recordings/bad.rq
rudriq check pilot-recordings/good.rq --source-catalog examples/fixtures/pilot_source_ids.json --require-source policy:current --forbid-source policy:archived
rudriq check pilot-recordings/bad.rq --source-catalog examples/fixtures/pilot_source_ids.json --require-source policy:current --forbid-source policy:archived
```

The last command should exit `1`: dropping the archive filter lets
`policy:archived` reach the prompt and changes the stubbed answer from 30 days
to 14. This tests the integration inside a third-party app, not live provider
behavior.
