# Recordings and retrieval checks

RudriQ's `.rq` files are versioned JSON recordings. They let someone inspect a
run without the original application, database, model SDK, or API credentials.
Replay reads what was recorded; it does not rerun Python, tools, or the model.

## Compare known-good and broken runs

```bash
rudriq demo vector-rag --fixed --output good.rq
rudriq demo vector-rag --output bad.rq
rudriq diff good.rq bad.rq
rudriq replay bad.rq --target recommendation --baseline good.rq
```

In the vector demo, both runs retrieve two chunks, but only rank 1 reaches the
prompt. Raw dot product mistakenly ranks a bus schedule above the wetland guide.
The fixed run ranks by cosine similarity.

The graph demo is also offline. Two authors called Alex Rivera are incorrectly
merged in the broken retrieval path, so an oral-history excerpt replaces the
wetland guide:

```bash
rudriq demo graph-rag --fixed --output right-author.rq
rudriq demo graph-rag --output wrong-author.rq
rudriq diff right-author.rq wrong-author.rq
rudriq replay wrong-author.rq --target recommendation
```

`diff` ignores timestamps and run/span IDs. It matches unique operation
signatures and reports ambiguous matches rather than guessing. When constructing
recordings, add a stable `rudriq.step_key` for repeated operations and a stable
`rudriq.source_id` on source-bearing nodes. Record the direct or lineage links
from the selected sources to prompt assembly.

## Run exact-source assertions in CI

```bash
rudriq check good.rq --require-source wetland-guide:excerpt-1
rudriq check bad.rq --forbid-source bus-schedule:excerpt-1
```

Generate a recording from the app under test and run `check` against that
recording. Rechecking an unchanged recording cannot detect changes in your app.

- `0`: assertions passed.
- `1`: an assertion failed.
- `2`: invalid input or insufficient recorded coverage.

Without `--source-catalog`, a forbidden ID must be observed in the run (including
retrieved-but-unused chunks). If a correct retriever filters a forbidden source
out entirely, supply a JSON array of canonical chunk IDs from the corpus. For
the vector demo, save this as `source-ids.json`:

```json
["wetland-guide:excerpt-1", "restoration-notes:excerpt-2", "bus-schedule:excerpt-1"]
```

```bash
rudriq check good.rq --source-catalog source-ids.json --forbid-source bus-schedule:excerpt-1
```

With a catalog, unknown forbidden IDs and observed retrieval IDs outside the
catalog exit `2`. Generate the catalog from the corpus, not the current run or
the list of forbidden rules.

`check` uses source IDs on recorded paths into prompts by default. Use
`--scope retrieval` to test what retrieval returned, including unused results.
Checks do not infer missing instrumentation or evaluate model quality.
Both `diff` and `check` support `--format json`.

Older `.rq` files remain readable. LangChain recordings with final-text
verification use recording schema 2; use a reader that supports schema 2 for
those files. Older LangChain recordings lack this evidence and cannot pass a
prompt-scope check. Built-in graph and vector demos still use explicit graph
links and schema 1.

## Export a stored run

```bash
rudriq record --run-id <id> --output incident.rq
rudriq replay incident.rq
rudriq replay incident.rq --target <node-id> --baseline good.rq --format json
```

The recorder omits prompt and response previews, arbitrary metadata, source
paths, and content hashes even if the original run stored them. Recordings
contain operation names and may include model names and user-defined step or
source IDs. Review those identifiers before sharing. Writing to an existing
`.rq` path replaces it.
