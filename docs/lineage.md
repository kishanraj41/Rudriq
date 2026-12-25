# Python data lineage and audit reports

The optional automatic integration connects Python data operations recorded by
[AutoLineage](https://github.com/kishanraj41/autolineage) with OpenAI SDK spans
recorded by [OpenLLMetry](https://github.com/traceloop/openllmetry).
Applications that emit their own OpenTelemetry GenAI spans can use the recorder
via `RudriQSpanProcessor`. The recording format is provider-neutral; automatic
model SDK instrumentation currently targets OpenAI 1.x.

## Try the refund policy demo

From a checkout, install the extras and run the offline demo:

```bash
python -m pip install -e ".[lineage,llm]"
rudriq demo --output refund.rq
rudriq replay refund.rq
```

The demo selects an archived refund policy. A mocked OpenAI response quotes
$15 instead of $0. RudriQ records the pandas operations, embedding and chat
calls, then ranks upstream operations from the stored trace. No real API key
or model call is involved.

For your own application, import `rudriq.auto` before making calls. This
example uses live OpenAI and needs `OPENAI_API_KEY` and a `docs.csv` with `lang`
and `text` columns:

```python
import rudriq.auto
import pandas as pd
from openai import OpenAI

run_id = rudriq.auto.get_processor().run_id
print(run_id)

docs = pd.read_csv("docs.csv")
docs = docs[docs["lang"] == "en"]
OpenAI().embeddings.create(model="text-embedding-3-small", input=docs["text"].tolist())
```

Use the printed run ID for audit and diagnosis:

```bash
rudriq audit --run-id <id> --format markdown --output report.md
rudriq diagnose --run-id <id> --target <node-id>
```

The optional `pdf` extra enables PDF audit export; the `evaluate` extra
provides dependencies for semantic evaluators. See the [examples directory](../examples/)
for data lineage, drift, and retrieval notebooks and scripts.

## What makes a link

The linker tries Python object identity, a matching content hash, and
retrieval-aware substring matching in that order. Diagnosis ranks upstream
suspects by deviation from a baseline, lineage distance, and link confidence.
The output is a ranked list of suspects, not a causal proof. An audit warning
about missing LLM calls doesn't distinguish missing instrumentation from a
data-only run. See the [linker preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7222278)
for the method and sample results.

## Data handling

RudriQ creates a local OpenTelemetry provider without exporters if none is
configured. If your app has its own SDK provider, configure it before importing
`rudriq.auto`. Its sampling and exporters still apply. Do not attach a second
RudriQ processor. A separate instrumentor or an explicit
`TRACELOOP_TRACE_CONTENT` setting can change what your exporters receive.

RudriQ stores metadata by default: shapes, timings, model names, token counts,
and lineage links. Optional semantic evaluators need text. To enable truncated
content previews, set `RUDRIQ_CAPTURE_CONTENT=true` before process startup.
The default limit is 500 characters; `RUDRIQ_PREVIEW_CHARS` accepts 50–10000.
Previews are stored in the local DuckDB file (`~/.rudriq/traces.duckdb` by default).
Turning capture off does not redact runs already captured. Keep capture off for
sensitive data and review stored details before sharing an export.
