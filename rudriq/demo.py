"""An offline refund incident using the real SDK, instrumentation and storage."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rudriq.analyzer.diagnose import diagnose
from rudriq.core.schema import EdgeKind, NodeKind
from rudriq.recording import write_recording
from rudriq.storage import get_default_storage


def run_demo(*, recording_path: str | Path | None = None) -> str:
    """Record one synthetic failure and report only links found in local storage."""
    import httpx
    import pandas as pd
    from openai import OpenAI

    import rudriq.auto

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            return httpx.Response(200, json={
                "object": "list",
                "model": body["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1] * 8}],
                "usage": {"prompt_tokens": 12, "total_tokens": 12},
            })
        if request.url.path != "/v1/chat/completions":
            raise AssertionError(f"Unexpected demo endpoint: {request.url.path}")
        # Answer according to the selected policy, without contacting a model.
        fee = "$15" if "$15" in body["messages"][0]["content"] else "$0"
        return httpx.Response(200, json={
            "id": "chatcmpl-offline",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"The refund fee is {fee}."},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
        })

    run_id = rudriq.auto.get_processor().run_id
    storage = get_default_storage()
    if storage.load_run(run_id) is not None:
        raise RuntimeError("The active run already has data. Run 'rudriq demo' in a fresh process.")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "refund_policies.csv"
        source.write_text(
            "status,text\n"
            "current,Customers returning unused goods pay a refund fee of $0.\n"
            "archived,Customers returning unused goods pay a refund fee of $15.\n",
            encoding="utf-8",
        )
        policies = pd.read_csv(source)
        # Intentional bug: the filter selects the retired policy.
        selected = policies[policies["status"] == "archived"]
        documents = selected["text"].tolist()

    with OpenAI(
        api_key="offline",
        base_url="https://demo.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        client.embeddings.create(model="text-embedding-3-small", input=documents)
        answer = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"Policy: {documents[0]}\nWhat is the fee?"}],
        ).choices[0].message.content

    graph = storage.load_run(run_id)
    required = {NodeKind.LLM_CHAT, NodeKind.LLM_EMBEDDING}
    if graph is None or not required.issubset({n.kind for n in graph.nodes}):
        raise RuntimeError("Incomplete model capture. Check the llm extra and OpenAI instrumentation.")
    target = next(n.node_id for n in graph.nodes if n.kind == NodeKind.LLM_CHAT)
    linked = {e.child_id for e in graph.edges if e.kind == EdgeKind.LINEAGE_LINK}
    result = diagnose(run_id=run_id, target_node_id=target)
    if target not in linked or not result["root_causes"]:
        raise RuntimeError("No upstream data linked to the answer. Check the lineage extra.")

    commands = [
        f"rudriq diagnose --run-id {run_id} --target {target}",
        f"rudriq audit --run-id {run_id} --format markdown",
    ]
    if recording_path is not None:
        output = write_recording(graph, recording_path)
        commands.append(f'Portable recording: {output} (open with rudriq replay "{output}")')

    return "\n".join([
        "Offline demo: refund policy (synthetic data, mocked OpenAI responses)",
        f"Run ID: {run_id}",
        f"Expected fee: $0. Recorded answer: {answer}",
        "Injected bug: the filter selected the archived policy instead of the current one.",
        "Upstream suspects from the stored chat trace (not causal proof):",
        *(f"  {c['library']}.{c['operation']} - {c['chain_distance']} hop(s) upstream"
          for c in result["root_causes"]),
        "",
        *commands,
    ])
