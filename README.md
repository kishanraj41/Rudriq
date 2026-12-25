<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/rudriq-logo-dark.svg">
    <img alt="RudriQ" src="docs/images/rudriq-logo-light.svg" width="360" height="100">
  </picture>
</h1>

<p align="center"><strong>Trace which sources reached your prompt.</strong><br>
Compare runs and catch retrieval regressions in CI.</p>

<p align="center">
  <a href="https://github.com/kishanraj41/Rudriq/actions/workflows/ci.yml"><img src="https://github.com/kishanraj41/Rudriq/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/kishanraj41/Rudriq/releases/tag/v0.2.0a2"><img src="https://img.shields.io/badge/release-v0.2.0a2-orange" alt="Release: v0.2.0a2"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

RudriQ is a local Python CLI and library for debugging retrieval-augmented generation (RAG). Record source IDs and lineage in portable `.rq` files, compare a broken run with a baseline, and check which sources are allowed to reach your prompt.

![RudriQ compares two offline retrieval runs and fails a check when a bus schedule reaches the prompt](docs/images/retrieval-demo.gif)

## Quickstart

Install the alpha wheel from GitHub Releases in a Python 3.10+ virtual environment. RudriQ is not on PyPI.

```bash
python -m pip install "https://github.com/kishanraj41/Rudriq/releases/download/v0.2.0a2/rudriq-0.2.0a2-py3-none-any.whl"
```

Run the demo with no API key, model calls, or database service:

```bash
rudriq demo vector-rag --fixed --output good.rq
rudriq demo vector-rag --output bad.rq
rudriq diff good.rq bad.rq
rudriq check good.rq --require-source wetland-guide:excerpt-1
rudriq check bad.rq --forbid-source bus-schedule:excerpt-1
```

The broken retriever puts a bus schedule ahead of a wetland guide. `diff` shows which source actually reached the prompt, not just what the retriever returned. The first check passes; the second exits `1`.

![Terminal capture showing the source diff and the passing and failing CI checks](docs/images/retrieval-checks.png)

## Inspect a run offline

```bash
rudriq replay bad.rq --target recommendation
```

Replay displays the recorded steps and ranks upstream suspects. It does not rerun your application or model, and the ranking is not proof of cause. You can send the recording to someone who doesn't have the original app or database. Review operation names and source IDs before sharing.

![Terminal capture of offline replay showing the operations, recorded links, and ranked suspects](docs/images/offline-replay.png)

## Add RudriQ to your app

The LangChain adapter checks selected chunks against the final prompt text in memory. Give each chunk a stable ID (`Document.id` or `Document.metadata["rudriq.source_id"]`). Install the `langchain` extra from the same wheel:

```bash
python -m pip install "rudriq[langchain] @ https://github.com/kishanraj41/Rudriq/releases/download/v0.2.0a2/rudriq-0.2.0a2-py3-none-any.whl"
```

```python
from rudriq.adapters.langchain import LangChainRecorder

recorder = LangChainRecorder()
results = retriever.invoke(question, config={"callbacks": [recorder]})
selected = results[:1]  # Use the same selection your prompt builder uses.
prompt = template.format(question=question, context="\n".join(doc.page_content for doc in selected))
recorder.record_prompt(selected, prompt_text=prompt)
recorder.write("request.rq")
```

Run `rudriq check` against a fresh recording in CI. It uses stable source IDs, not model judgments, and flags incomplete coverage. Use a corpus ID catalog for forbidden sources that may not be retrieved on a passing run. See the [LangChain guide](docs/langchain.md) for a runnable app and a third-party LangGraph example.

## Documentation

- [Recordings and CI checks](docs/recordings.md): the GraphRAG demo, replay, and exit codes.
- [LangChain integration](docs/langchain.md): retrieval callbacks, prompt coverage, and the LangGraph pilot.
- [Python data lineage and audits](docs/lineage.md): optional AutoLineage and OpenAI instrumentation, content capture, and audit exports.
- [Pilot notebook](examples/design_partner_demo.ipynb) · [Examples](examples/) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Research preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7222278)

RudriQ is in alpha. The recording format is provider-neutral; automatic model instrumentation currently targets the OpenAI 1.x SDK. The LangChain adapter compares text in memory without writing prompts or document bodies to the trace. It does not record responses.

Built by [Kishan Raj VG](https://github.com/kishanraj41) · [MIT license](LICENSE)
