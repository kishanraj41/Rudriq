# RudriQ

> **Trace a bad LLM answer back to the data steps that may explain it.**

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange.svg)](https://github.com/kishanraj41/rudriq)
[![Paper](https://img.shields.io/badge/paper-SSRN-blue.svg)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7222278)

When an LLM application gives a wrong or drifting answer, the cause is often upstream of the model call: a filter dropped the right documents, a merge duplicated rows, or retrieval returned stale text. RudriQ joins two traces that are usually kept apart:

- data operations (pandas and scikit-learn, recorded by [AutoLineage](https://github.com/kishanraj41/autolineage))
- LLM calls (OpenAI, through [OpenLLMetry](https://github.com/traceloop/openllmetry) and OpenTelemetry)

It links them into one graph and ranks the upstream operations most likely to explain a change. Everything runs locally: traces go to a DuckDB file on your machine, and the core makes no outbound network calls.

**Status: research prototype.** It works on the bundled examples and in its test suite. Nobody outside the author has run it in production yet. Expect the API to change.

## Install

RudriQ is not on PyPI yet. Install it from GitHub:

```bash
pip install "rudriq[lineage,llm] @ git+https://github.com/kishanraj41/rudriq"
```

| Extra | What it adds |
|---|---|
| `lineage` | AutoLineage (>= 0.7.1) |
| `llm` | OpenLLMetry and the OpenAI SDK |
| `langchain` | Metadata-only retrieval and prompt-source capture for LangChain Core 1.x |
| `evaluate` | Optional: the evaluators |
| `pdf` | Optional: PDF export |

## Quickstart

From a checkout, try the offline demo first:

```bash
pip install -e ".[lineage,llm]"
rudriq demo
```

The demo deliberately selects an archived refund policy. A mocked OpenAI
response quotes $15 instead of $0. RudriQ records the pandas operations,
embedding and chat calls in DuckDB, then ranks the filter and CSV read
from the stored trace. The last two lines are commands to inspect that run.
No real API keys or model calls are involved.

For your own app, import `rudriq.auto` before making calls. The example below
uses **live** OpenAI and requires `OPENAI_API_KEY` and a `docs.csv` with `lang`
and `text` columns. RudriQ itself needs no telemetry key.

```python
import rudriq.auto  # wires AutoLineage, OpenLLMetry and the linker

run_id = rudriq.auto.get_processor().run_id

# Your existing code runs unchanged.
import pandas as pd
from openai import OpenAI

docs = pd.read_csv("docs.csv")
docs = docs[docs["lang"] == "en"]
OpenAI().embeddings.create(model="text-embedding-3-small", input=docs["text"].tolist())

from rudriq.export.audit import export_audit_markdown
print(export_audit_markdown(run_id))
```

From the command line:

```bash
rudriq audit --run-id <id> --format markdown --output report.md
rudriq diagnose --run-id <id> --target <node-id>   # ranked upstream suspects
```

Or use the same ranking from Python with a node ID from the audit report:

```python
from rudriq import diagnose

result = diagnose(run_id=run_id, target_node_id=node_id, top=3)
print(result["root_causes"], result["notes"])
```

Pass `baseline_run_id` to compare against a known-good run. Without one,
ranking uses graph distance and link confidence. An audit with no recorded
LLM calls shows a warning; it cannot distinguish missing instrumentation
from a data-only run.

## Share and replay a trace offline

```bash
rudriq demo --output refund.rq
rudriq replay refund.rq
```

For an existing run, use `rudriq record --run-id <id> --output incident.rq`.
Send just the `.rq` file. The recipient needs RudriQ, but not the original
database, application, provider SDK, or API keys. `replay` shows the recorded
operations and links in time order; it does not re-execute the program.

Use the target node ID printed by replay to rank upstream suspects:

```bash
rudriq replay incident.rq --target <node-id>
rudriq replay incident.rq --target <node-id> --baseline good.rq --format json
```

The versioned JSON recording includes timings, node IDs, operation names,
model identifiers, token counts, data shapes and lineage links. It omits
prompt and response previews, arbitrary metadata, source paths, and content
hashes even if the original run stored them. Review operation and model
names before sharing: your application can put sensitive labels there.
Writing to an existing `.rq` path replaces the previous recording.

The format is provider-neutral. RudriQ's automatic model capture still
targets the OpenAI SDK; applications that emit their own OpenTelemetry
GenAI spans can use the same recorder via `RudriQSpanProcessor`.

## GraphRAG recommendation demo

Two authors share the name Alex Rivera. The broken graph connects a river
restoration article to the historian instead of the ecologist, so the retriever
selects an oral-history excerpt. Run both versions and compare the paths:

```bash
rudriq demo graph-rag --output wrong-author.rq
rudriq demo graph-rag --fixed --output correct-author.rq
rudriq replay wrong-author.rq --target recommendation
rudriq replay correct-author.rq --target recommendation
```

In the broken trace, `authored-by:alex-history` leads to
`chunk:oral-histories:excerpt-1`, which feeds `prompt` and then `recommendation`.
The fixed trace shows the ecologist and the wetland guide instead. The example
records links explicitly where retrieval and prompt assembly happen. It runs
with the core install alone: an in-memory graph, a mocked model, and no
database, API keys, or network calls. The `.rq` files keep IDs and links but
omit article and prompt text.

## Catch retrieval regressions in CI

Compare the author-graph recordings from above:

```bash
rudriq diff correct-author.rq wrong-author.rq
```

Or try vector RAG with an in-memory corpus. The broken run ranks by raw dot
product, so a large but irrelevant transit vector beats the wetland guide.
Both runs retrieve two chunks; only rank 1 goes into the prompt.

```bash
rudriq demo vector-rag --fixed --output good.rq
rudriq demo vector-rag --output bad.rq
rudriq diff good.rq bad.rq
rudriq check good.rq --require-source wetland-guide:excerpt-1 --forbid-source bus-schedule:excerpt-1
```

`diff` ignores timestamps and run/span IDs. It matches unique operation
signatures and reports ambiguous matches rather than guessing. For repeated
operations, set stable `rudriq.step_key` labels. Set `rudriq.source_id` on
source-bearing nodes and record direct or lineage links to prompt assembly.
Only use identifiers you are comfortable sharing in a `.rq` file.

`check` evaluates exact source IDs on recorded paths into any prompt by default.
A retrieved-but-unused chunk only counts with `--scope retrieval`. It exits
`0` on pass, `1` on a
failed assertion, and `2` on invalid input or insufficient recorded coverage.
These checks do not infer missing instrumentation or evaluate model quality.
Both commands support `--format json`.

## Add RudriQ to a LangChain app

The runnable policy app uses a real LangChain retriever and prompt template
with a local corpus and an offline answer stub. Removing the active-policy
filter makes the answer switch from 30 days to 14 days:

```bash
pip install -e ".[langchain]"
python examples/langchain_rag.py --output langchain-good.rq
python examples/langchain_rag.py --include-archived --output langchain-bad.rq
rudriq diff langchain-good.rq langchain-bad.rq
rudriq check langchain-good.rq --require-source returns:current --forbid-source returns:archived
```

In your app, use one recorder per request:

```python
from rudriq.adapters.langchain import LangChainRecorder

recorder = LangChainRecorder()
results = retriever.invoke(question, config={"callbacks": [recorder], "run_name": "policy-search"})
selected = results[:1]  # Apply your own reranking or filtering first.
prompt = template.format(question=question, context="\n".join(d.page_content for d in selected))
recorder.record_prompt(selected)
recorder.write("request.rq")
```

Provide a stable, safe ID per chunk in `Document.id` or `Document.metadata["rudriq.source_id"]`.
Pass only the chunks actually used in the prompt. The recorder does not inspect
prompt text or infer usage from retrieval alone. Missing or ambiguous IDs
leave prompt coverage incomplete, so `rudriq check` cannot silently pass. The
adapter retains identifiers and timings, not document text, queries, prompts,
or completions. It does not configure or disable the host app's other callbacks
or telemetry exporters. The bundled example explicitly disables LangSmith.

### Try it in an external LangGraph app

The [Retrieval Agent template](https://github.com/langchain-ai/retrieval-agent-template/tree/bf0b20c0bcb74044303e90522a7162f67a3a0a0b)
pilot runs the upstream graph's query, retrieval, and response nodes as-is.
The harness wraps the existing document formatter and substitutes local
embeddings, a real LangChain in-memory vector store, and a stubbed model.
Python 3.11+ is required for this upstream app.

```bash
gh repo clone langchain-ai/retrieval-agent-template ../retrieval-agent-pilot
git -C ../retrieval-agent-pilot switch --detach bf0b20c0bcb74044303e90522a7162f67a3a0a0b
pip install -e ".[langchain]" "langchain==1.7.1" "langgraph==1.3.6" numpy
python examples/retrieval_agent_pilot.py --app-dir ../retrieval-agent-pilot --output-dir pilot-recordings
rudriq diff pilot-recordings/good.rq pilot-recordings/bad.rq
rudriq check pilot-recordings/good.rq --require-source policy:current --forbid-source policy:archived
rudriq check pilot-recordings/bad.rq --require-source policy:current --forbid-source policy:archived
```

The last command should exit `1`: dropping the archive filter lets
`policy:archived` reach the prompt and changes the stubbed answer from 30
days to 14. This tests the integration inside a third-party app, not live
provider behavior.

## How the link is made

The linker tries three strategies in order and keeps the first one that matches:

| Strategy | Confidence | Mechanism |
|---|---|---|
| Object identity | 1.0 | The object passed to the LLM call is the same Python object AutoLineage recorded as an operation's output |
| Content hash | 0.8 | A SHA-256 hash of the input matches a recorded output |
| Retrieval-aware substring | 0.7 / 0.5 | Tracked text appears inside the prompt |

On the realistic example, 23 of 43 LLM calls are linked. The other 20 are query embeddings built from fresh strings with no upstream data, and they are left unlinked on purpose. The method and its measured accuracy are in the [RudriQ linker paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7222278) (SSRN preprint, not peer reviewed).

Root-cause ranking (`rudriq diagnose`) scores each upstream operation on three things:

- how far it deviates from a baseline run
- how close it sits in the lineage graph
- how confident the links on the path are

The output is a ranked list of suspects, not a causal proof.

## Data handling

RudriQ creates a local OpenTelemetry provider without exporters if none is
configured. If your application has its own SDK provider, configure it
**before** importing `rudriq.auto`. Its exporters and sampling still apply.
Do not attach a second RudriQ processor. A separate instrumentor or explicit
`TRACELOOP_TRACE_CONTENT` setting can change what your own exporters receive.

**Default: metadata only.** RudriQ stores shapes, timings, model names, token counts and lineage links. It does not store prompt, response or document text.

**Opt-in content capture.** The evaluators (groundedness, retrieval relevance) need text. To enable them, set `RUDRIQ_CAPTURE_CONTENT=true`. With capture on:

- RudriQ stores truncated previews: 500 characters by default, set with `RUDRIQ_PREVIEW_CHARS` (50–10000).
- Previews go only to the local DuckDB file (`~/.rudriq/traces.duckdb`).
- The flag is read at process start. Turning it off later does not redact runs already captured.

If your data contains PII or PHI, keep capture off or use synthetic data. Review the stored previews before you share an export.

## Examples

All examples run offline. The OpenAI HTTP layer is mocked, so you need no API key.

```bash
git clone https://github.com/kishanraj41/rudriq.git && cd rudriq
pip install -e ".[dev,llm,lineage]"
pytest tests/
jupyter notebook examples/rag_with_lineage.ipynb        # 1 read, 1 filter, 1 LLM call
jupyter notebook examples/realistic_rag_pipeline.ipynb  # 5 CSVs, ~200 operations, 43 LLM calls
jupyter notebook examples/drift_demo.ipynb              # baseline vs. a perturbed run
```

## Next

These are plans, not promises:

- `rudriq mcp`: a read-only MCP server, so an assistant can ask why a run changed.
- A PyPI release.

Anything beyond that waits for what early users ask for. See [BACKLOG.md](BACKLOG.md).

## License and author

MIT. Built by [Kishan Raj VG](https://github.com/kishanraj41) in Austin, TX, who also wrote the [AutoLineage preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6683825).
