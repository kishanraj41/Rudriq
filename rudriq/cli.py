"""
RudriQ command-line interface.

    rudriq demo [refund|graph-rag|vector-rag] [--output FILE.rq]
    rudriq record --run-id ID --output FILE.rq
    rudriq replay FILE.rq [--target NODE_ID] [--baseline FILE.rq]
    rudriq diff BASELINE.rq CURRENT.rq
    rudriq check FILE.rq [--require-source ID] [--forbid-source ID] [--source-catalog FILE.json]
    rudriq diagnose --run-id ID --target NODE_ID [--baseline-run-id ID]
    rudriq audit    --run-id ID [--format FORMAT] [--output FILE]
    rudriq evaluate --run-id ID [--metrics LIST] [--format FORMAT]
    rudriq version
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rudriq import __version__
from rudriq.analyzer.diagnose import diagnose, diagnose_graph
from rudriq.analyzer.trace_diff import check_sources, compare_traces, prompt_verification_warnings
from rudriq.core.schema import NodeKind
from rudriq.export.audit import export_audit_json, export_audit_markdown
from rudriq.recording import read_recording, write_recording


def _cmd_demo(args: argparse.Namespace) -> int:
    try:
        if args.scenario == "graph-rag":
            from rudriq.graph_demo import run_graph_demo

            print(run_graph_demo(recording_path=args.output, fixed=args.fixed))
        elif args.scenario == "vector-rag":
            from rudriq.vector_demo import run_vector_demo

            print(run_vector_demo(recording_path=args.output, fixed=args.fixed))
        else:
            if args.fixed:
                raise ValueError("--fixed is only supported for the graph-rag and vector-rag demos")
            from rudriq.demo import run_demo

            print(run_demo(recording_path=args.output))
    except ImportError as exc:
        print(f"error: {exc}. Install the llm and lineage extras.", file=sys.stderr)
        return 1
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    """Keep the CLI JSON list compatible with earlier stored-run diagnoses."""
    try:
        result = diagnose(
            target_metric=args.target if args.run_id is None else None,
            baseline_path=args.baseline,
            run_id=args.run_id,
            target_node_id=args.target if args.run_id is not None else None,
            baseline_run_id=args.baseline_run_id,
            top=args.top,
        )
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.run_id is None:
        print(json.dumps(result, indent=2, default=str))
        return 0

    candidates = result["root_causes"]
    for warning in result["notes"][1:]:
        print(f"warning: {warning}", file=sys.stderr)
    if args.format == "json":
        print(json.dumps(candidates, indent=2, sort_keys=True, default=str))
        return 0

    _print_suspects(args.target, result)
    return 0


def _print_suspects(target: str, result: dict) -> None:
    candidates = result["root_causes"]
    if not candidates:
        print(f"No upstream operations found for {target}.")
        return
    print(f"Top {len(candidates)} root-cause suspects for {target}:")
    print(f"({result['notes'][0]})\n")
    for i, c in enumerate(candidates, 1):
        print(f"{i}. {c['library']}.{c['operation']}  (node {c['node_id']})")
        print(f"   score {c['score']:.3f}  | {c['chain_distance']} hop(s) upstream")
        for k, v in sorted(c["evidence"].items()):
            print(f"     - {k}: {v}")
        print()


def _cmd_record(args: argparse.Namespace) -> int:
    from rudriq.storage import get_default_storage

    try:
        graph = get_default_storage().load_run(args.run_id)
        if graph is None:
            raise LookupError(f"no run found with id {args.run_id}")
        output = write_recording(graph, args.output)
    except (LookupError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Recorded {len(graph.nodes)} operations and {len(graph.edges)} links to {output}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    try:
        if args.baseline is not None and args.target is None:
            raise ValueError("--baseline requires --target NODE_ID")
        if args.top < 1:
            raise ValueError("--top must be positive")
        graph = read_recording(args.recording)
        baseline = read_recording(args.baseline) if args.baseline is not None else None
        diagnosis = (
            diagnose_graph(graph, args.target, baseline=baseline, top=args.top)
            if args.target is not None else None
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    warnings = []
    kinds = {node.kind for node in graph.nodes}
    if not kinds.intersection({NodeKind.LLM_CHAT, NodeKind.LLM_EMBEDDING, NodeKind.LLM_COMPLETION}):
        warnings.append("No LLM calls were recorded.")
    known_ids = {node.node_id for node in graph.nodes}
    missing = {nid for e in graph.edges for nid in (e.parent_id, e.child_id) if nid not in known_ids}
    if missing:
        warnings.append(f"{len(missing)} linked operation(s) are missing from the recording.")
    warnings.extend(prompt_verification_warnings(graph))

    if args.format == "json":
        print(json.dumps({"trace": graph.to_dict(), "diagnosis": diagnosis, "warnings": warnings}))
        return 0

    print(f"Offline trace replay: {graph.run_id} (no application or model calls executed)")
    print(f"{len(graph.nodes)} operations, {len(graph.edges)} links")
    for warning in warnings:
        print(f"Warning: {warning}")
    parents: dict[str, list[str]] = {}
    for e in graph.edges:
        parents.setdefault(e.child_id, []).append(f"{e.parent_id} ({e.kind.value})")
    for node in sorted(graph.nodes, key=lambda n: (n.started_at, n.node_id)):
        print(f"  {node.started_at.isoformat()} {node.library}.{node.operation} [{node.node_id}]")
        if node.node_id in parents:
            print(f"    from {', '.join(parents[node.node_id])}")
    if diagnosis is not None:
        print()
        _print_suspects(args.target, diagnosis)
    return 0


def _step_label(step: dict) -> str:
    label = f"{step['library']}.{step['operation']}"
    return f"{label} [{step['step_key']}]" if "step_key" in step else label


def _source_label(evidence: dict) -> str:
    source = evidence.get("source_id", "no source ID")
    if "reached_prompt" in evidence:
        reach = {True: "reached prompt", False: "not linked to prompt", None: "prompt reach unknown"}
        return f"{source} ({reach[evidence['reached_prompt']]})"
    return source


def _cmd_diff(args: argparse.Namespace) -> int:
    try:
        result = compare_traces(read_recording(args.baseline), read_recording(args.current))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(result, indent=2))
        return 0

    for step in result["changed_steps"]:
        print(f"Changed {_step_label(step['step'])}: "
              f"{_source_label(step['before'])} -> {_source_label(step['after'])}")
    for key, verb in (("removed_steps", "Removed"), ("added_steps", "Added")):
        for step in result[key]:
            print(f"{verb} {_step_label(step['step'])}: {_source_label(step)}")
    for key, verb in (("removed_links", "Removed"), ("added_links", "Added")):
        for link in result[key]:
            print(f"{verb} {link['kind']} link: {_step_label(link['from'])} "
                  f"-> {_step_label(link['to'])} ({link['count']})")
    if not any(result.values()):
        print("No changes in recorded sources, prompt reach, or graph structure.")
    for step in result["ambiguous_steps"]:
        print(f"Could not match {_step_label(step['step'])} reliably "
              f"({step['before_count']} before, {step['after_count']} after).")
    for warning in result["warnings"]:
        print(f"Warning: {warning}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        catalog = None
        if args.source_catalog is not None:
            ids = json.loads(args.source_catalog.read_text(encoding="utf-8"))
            if not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
                raise ValueError("source catalog must be a JSON array of stable source ID strings")
            catalog = set(ids)
        result = check_sources(
            read_recording(args.recording), require=set(args.require_source), forbid=set(args.forbid_source),
            scope=args.scope, source_catalog=catalog,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(result, indent=2))
    else:
        scope = "recorded prompts" if args.scope == "prompt" else "recorded retrieval results"
        for error in result["coverage_errors"]:
            print(f"Insufficient coverage: {error}", file=sys.stderr)
        if result["uncatalogued_retrieval_sources"]:
            ids = ", ".join(result["uncatalogued_retrieval_sources"])
            print(f"Retrieval IDs missing from catalog: {ids}", file=sys.stderr)
        for source in result["missing_required_sources"]:
            print(f"Required source missing from {scope}: {source}")
        for source in result["observed_forbidden_sources"]:
            print(f"Forbidden source found in {scope}: {source}")
        if result["passed"]:
            print(f"Source checks passed for {scope}.")
    if result["coverage_errors"]:
        return 2
    return 0 if result["passed"] else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    # Resolve --include-evals + --include-rca knobs before calling into
    # the exporter so the same parsed values feed both JSON and Markdown
    # paths.
    eval_metrics: list[str] | None = None
    baseline_graph = None
    include_evals = getattr(args, "include_evals", False)
    include_rca = getattr(args, "include_rca", False)
    rca_target = getattr(args, "rca_target", None)

    if include_evals:
        raw_metrics = getattr(args, "eval_metrics", None)
        if raw_metrics:
            eval_metrics = [
                m.strip() for m in raw_metrics.split(",") if m.strip()
            ]

    # The baseline run-id is shared by --include-evals (drift) and
    # --include-rca (structural deviation). Load once if either flag
    # is set, reuse for both.
    if include_evals or include_rca:
        baseline_run_id = getattr(args, "baseline_run_id", None)
        if baseline_run_id:
            from rudriq.storage import get_default_storage
            baseline_graph = get_default_storage().load_run(baseline_run_id)
            if baseline_graph is None:
                print(
                    f"warning: baseline run {baseline_run_id} not found; "
                    f"drift / RCA structural deviation will fall back.",
                    file=sys.stderr,
                )

    try:
        if args.format == "json":
            content = export_audit_json(
                args.run_id,
                include_evals=include_evals,
                eval_metrics=eval_metrics,
                baseline_graph=baseline_graph,
                include_rca=include_rca,
                rca_target=rca_target,
            )
        elif args.format == "markdown":
            content = export_audit_markdown(
                args.run_id,
                include_evals=include_evals,
                eval_metrics=eval_metrics,
                baseline_graph=baseline_graph,
                include_rca=include_rca,
                rca_target=rca_target,
            )
        elif args.format == "pdf":
            # PDF goes straight to disk — fpdf2's output() is binary, not
            # serializable to a stdout string, and a compliance officer
            # always wants a file anyway.
            if not args.output:
                print(
                    "error: --format pdf requires --output FILE.",
                    file=sys.stderr,
                )
                return 2
            try:
                from rudriq.export.pdf import export_audit_pdf
            except ImportError as exc:
                print(f"error: PDF export not available: {exc}", file=sys.stderr)
                return 2
            try:
                export_audit_pdf(
                    args.run_id, args.output,
                    include_evals=include_evals,
                    eval_metrics=eval_metrics,
                    baseline_graph=baseline_graph,
                    include_rca=include_rca,
                    rca_target=rca_target,
                )
            except RuntimeError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            print(f"PDF audit report written to {args.output}", file=sys.stderr)
            return 0
        else:
            print(f"error: unknown format '{args.format}'", file=sys.stderr)
            return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Audit report written to {args.output}", file=sys.stderr)
    else:
        print(content)
    return 0


_EVALUATOR_REGISTRY = {
    "retrieval_relevance": "rudriq.evaluate.retrieval_relevance:RetrievalRelevanceEvaluator",
    "groundedness": "rudriq.evaluate.groundedness:GroundednessEvaluator",
    "coherence": "rudriq.evaluate.coherence:CoherenceEvaluator",
    "consistency": "rudriq.evaluate.consistency:ConsistencyEvaluator",
    # ``drift`` is special-cased in _cmd_evaluate because it takes a
    # constructor argument (baseline graph); not listed here.
}


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from rudriq.evaluate.base import run_evaluators
    from rudriq.storage import get_default_storage

    requested = [m.strip() for m in args.metrics.split(",") if m.strip()]

    # ``drift`` isn't in _EVALUATOR_REGISTRY because it takes a baseline
    # graph in its constructor. It's accepted here as a known special.
    known = set(_EVALUATOR_REGISTRY) | {"drift"}
    unknown = [m for m in requested if m not in known]
    if unknown:
        print(
            f"error: unknown metric(s): {', '.join(unknown)}. "
            f"Available: {', '.join(sorted(known))}",
            file=sys.stderr,
        )
        return 2

    storage = get_default_storage()
    graph = storage.load_run(args.run_id)
    if graph is None:
        print(f"error: no run found with id {args.run_id}", file=sys.stderr)
        return 1

    evaluators = []
    for m in requested:
        if m == "drift":
            # Drift is the only evaluator that takes a constructor arg —
            # it needs a baseline graph injected. If no baseline run-id
            # was given (or the baseline doesn't load), the evaluator
            # itself emits SKIPPED.
            from rudriq.evaluate.drift import DriftEvaluator

            baseline = None
            if args.baseline_run_id:
                baseline = storage.load_run(args.baseline_run_id)
                if baseline is None:
                    print(
                        f"warning: baseline run {args.baseline_run_id} not "
                        f"found; drift will SKIP.",
                        file=sys.stderr,
                    )
            evaluators.append(DriftEvaluator(baseline_graph=baseline))
        else:
            module_path, _, cls_name = _EVALUATOR_REGISTRY[m].partition(":")
            import importlib
            module = importlib.import_module(module_path)
            evaluators.append(getattr(module, cls_name)())

    results = run_evaluators(graph, evaluators)

    if args.format == "json":
        print(json.dumps([r.to_dict() for r in results], indent=2, default=str))
    else:
        for r in results:
            score_str = f"{r.score:.2f}" if r.score is not None else "N/A"
            print(f"[{r.status.value.upper()}] {r.metric} = {score_str}")
            print(f"  {r.explanation}")
            if r.node_id:
                print(f"  (node: {r.node_id})")
            print()
    return 0


def _cmd_version(_: argparse.Namespace) -> int:
    print(f"rudriq {__version__}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rudriq",
        description="Connect LLM behavior to its upstream data lineage.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run a synthetic offline incident demo.")
    p_demo.add_argument(
        "scenario", nargs="?", choices=["refund", "graph-rag", "vector-rag"], default="refund",
        help="Choose the refund incident (default), GraphRAG, or vector RAG.",
    )
    p_demo.add_argument("--output", metavar="FILE.rq", help="Also write a portable recording.")
    p_demo.add_argument("--fixed", action="store_true", help="Use the corrected retrieval behavior.")
    p_demo.set_defaults(func=_cmd_demo)

    p_record = sub.add_parser("record", help="Export a stored run to a portable .rq file.")
    p_record.add_argument("--run-id", required=True, help="Run to read from the local trace store.")
    p_record.add_argument("--output", required=True, metavar="FILE.rq")
    p_record.set_defaults(func=_cmd_record)

    p_replay = sub.add_parser("replay", help="Inspect a .rq trace offline without rerunning the app.")
    p_replay.add_argument("recording", metavar="FILE.rq")
    p_replay.add_argument("--target", metavar="NODE_ID", help="Rank upstream suspects for a node.")
    p_replay.add_argument("--baseline", metavar="FILE.rq", help="Compare against a second recording.")
    p_replay.add_argument("--top", type=int, default=5, help="Maximum number of suspects to show.")
    p_replay.add_argument("--format", choices=["text", "json"], default="text")
    p_replay.set_defaults(func=_cmd_replay)

    p_diff = sub.add_parser("diff", help="Compare sources and lineage in two offline recordings.")
    p_diff.add_argument("baseline", metavar="BASELINE.rq")
    p_diff.add_argument("current", metavar="CURRENT.rq")
    p_diff.add_argument("--format", choices=["text", "json"], default="text")
    p_diff.set_defaults(func=_cmd_diff)

    p_check = sub.add_parser("check", help="Assert sources in recorded prompts or retrieval results.")
    p_check.add_argument("recording", metavar="FILE.rq")
    p_check.add_argument("--require-source", action="append", default=[], metavar="ID")
    p_check.add_argument("--forbid-source", action="append", default=[], metavar="ID")
    p_check.add_argument(
        "--source-catalog", type=Path, metavar="FILE.json",
        help="JSON array of stable corpus IDs; validates rules for sources absent from this run.",
    )
    p_check.add_argument("--scope", choices=["prompt", "retrieval"], default="prompt")
    p_check.add_argument("--format", choices=["text", "json"], default="text")
    p_check.set_defaults(func=_cmd_check)

    p_diag = sub.add_parser(
        "diagnose",
        help=(
            "Cross-domain root-cause analysis. With --run-id + --target NODE, "
            "ranks upstream operations by deviation. "
            "Without --run-id, returns the legacy structural summary."
        ),
    )
    # Legacy stub args (kept for backward compatibility with v0.0.1 callers).
    p_diag.add_argument(
        "--target",
        help=(
            "When --run-id is given: the target node_id to diagnose (a "
            "failing LLM call). Without --run-id: legacy 'target metric' "
            "for the v0.0.1 structural-summary stub."
        ),
    )
    p_diag.add_argument(
        "--baseline",
        help="Legacy: path to baseline fingerprint (v0.0.1 stub).",
    )
    # New deviation-weighted RCA args (Day 17 Thread C).
    p_diag.add_argument(
        "--run-id", default=None,
        help="Run ID containing the target node (enables deviation-weighted RCA).",
    )
    p_diag.add_argument(
        "--baseline-run-id", default=None,
        help=(
            "Baseline run for structural-deviation scoring. Without it, "
            "ranking falls back to proximity-weighted link confidence."
        ),
    )
    p_diag.add_argument(
        "--top", type=int, default=5,
        help="Cap on the number of suspects to return (default: 5).",
    )
    p_diag.add_argument(
        "--format", choices=["text", "json"], default="text",
        help="Output format for the new RCA path (default: text).",
    )
    p_diag.set_defaults(func=_cmd_diagnose)

    p_audit = sub.add_parser("audit", help="Generate audit report from unified trace")
    p_audit.add_argument(
        "--run-id", required=True,
        help="Run ID to export (use rudriq.storage.get_default_storage().list_runs() to find one)",
    )
    p_audit.add_argument(
        "--format", default="markdown", choices=["json", "markdown", "pdf"],
        help="Output format (default: markdown)",
    )
    p_audit.add_argument(
        "--output",
        help="Write to file instead of stdout",
    )
    p_audit.add_argument(
        "--include-evals", action="store_true",
        help=(
            "Run quality evaluators and embed results in the audit "
            "report. Default metrics: retrieval_relevance, groundedness, "
            "coherence, consistency. Requires fastembed for real scores "
            "(install rudriq[evaluate]); evaluators DEGRADE gracefully "
            "if missing."
        ),
    )
    p_audit.add_argument(
        "--eval-metrics", default=None,
        help=(
            "Comma-separated metrics for --include-evals. Pass 'drift' "
            "together with --baseline-run-id to include cross-run drift."
        ),
    )
    p_audit.add_argument(
        "--baseline-run-id", default=None,
        help=(
            "Baseline run for drift (if 'drift' is in --eval-metrics) AND "
            "for RCA structural-deviation scoring (if --include-rca). "
            "Ignored when neither is in play."
        ),
    )
    p_audit.add_argument(
        "--include-rca", action="store_true",
        help=(
            "Embed deviation-weighted root-cause analysis into the audit "
            "report. By default auto-targets the LLM call with the lowest "
            "groundedness score so the user need not know node_ids. "
            "Heuristic suspect ranking, NOT a causal proof."
        ),
    )
    p_audit.add_argument(
        "--rca-target", default=None,
        help=(
            "Specific node_id to diagnose for --include-rca. Default: "
            "auto-select the worst LLM call by groundedness."
        ),
    )
    p_audit.set_defaults(func=_cmd_audit)

    p_eval = sub.add_parser(
        "evaluate", help="Run quality evaluators against a trace",
    )
    p_eval.add_argument(
        "--run-id", required=True,
        help="Run ID to evaluate (see rudriq.storage.get_default_storage().list_runs())",
    )
    p_eval.add_argument(
        "--metrics", default="retrieval_relevance,groundedness",
        help=(
            "Comma-separated list of metrics to run. Available: "
            + ", ".join(sorted(set(_EVALUATOR_REGISTRY) | {"drift"}))
        ),
    )
    p_eval.add_argument(
        "--baseline-run-id", default=None,
        help=(
            "Baseline run to compare against (required for the 'drift' "
            "metric; ignored by others)."
        ),
    )
    p_eval.add_argument(
        "--format", default="text", choices=["text", "json"],
        help="Output format (default: text)",
    )
    p_eval.set_defaults(func=_cmd_evaluate)

    p_ver = sub.add_parser("version", help="Print version")
    p_ver.set_defaults(func=_cmd_version)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
