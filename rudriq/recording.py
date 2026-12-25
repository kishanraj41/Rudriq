"""Portable RudriQ trace recordings. Reading a recording never executes a run."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from enum import Enum
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar

from rudriq.core.schema import EdgeKind, LinkMethod, NodeKind, TraceEdge, TraceGraph, TraceNode
from rudriq.core.span_attributes import (
    FULL_TEXT_VERIFICATION,
    RUDRIQ_PROMPT_VERIFICATION,
    RUDRIQ_UNDECLARED_SOURCE_COUNT,
    RUDRIQ_UNRESOLVED_SOURCE_COUNT,
)

_LEGACY_RECORDING_VERSION = "rudriq.recording/1"
RECORDING_VERSION = "rudriq.recording/2"
MAX_RECORDING_BYTES = 32 * 1024 * 1024
_EnumT = TypeVar("_EnumT", bound=Enum)

_NUMERIC_METADATA = (
    "rows", "row_count", "column_count", "rows_in", "rows_out",
    "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "gen_ai.usage.prompt_tokens",
    "gen_ai.usage.completion_tokens", "gen_ai.usage.total_tokens", "llm.usage.total_tokens",
    RUDRIQ_UNRESOLVED_SOURCE_COUNT,
)
_IDENTIFIER_METADATA = (
    "gen_ai.provider.name", "gen_ai.system", "gen_ai.request.model", "gen_ai.response.model",
    "llm.request.model", "gen_ai.operation.name",
    "rudriq.step_key", "rudriq.source_id",
)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= 2**53 and isfinite(value)


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 512 and value.isprintable()


def _portable_metadata(metadata: dict[str, Any], *, prompt_verification: bool) -> dict[str, Any]:
    result = {key: metadata[key] for key in _NUMERIC_METADATA if _number(metadata.get(key))}
    result.update({
        key: metadata[key] for key in _IDENTIFIER_METADATA if _identifier(metadata.get(key))
    })
    if prompt_verification and metadata.get(RUDRIQ_PROMPT_VERIFICATION) == FULL_TEXT_VERIFICATION:
        result[RUDRIQ_PROMPT_VERIFICATION] = FULL_TEXT_VERIFICATION
        undeclared = metadata.get(RUDRIQ_UNDECLARED_SOURCE_COUNT)
        if type(undeclared) is int and 0 < undeclared <= 2**53:
            result[RUDRIQ_UNDECLARED_SOURCE_COUNT] = undeclared
    shape = metadata.get("autolineage.shape")
    if _number(shape):
        result["autolineage.shape"] = shape
    elif isinstance(shape, (list, tuple)) and 1 <= len(shape) <= 2 and all(map(_number, shape)):
        result["autolineage.shape"] = list(shape)
    columns = metadata.get("autolineage.columns")
    if isinstance(columns, (list, tuple)):
        result["autolineage.columns"] = len(columns)
    elif _number(columns):
        result["autolineage.columns"] = columns
    return result


def _fields(value: Any, keys: str, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"Invalid {label} fields")
    return value


def _text(value: Any, label: str) -> str:
    if not _identifier(value):
        raise ValueError(f"Invalid {label}: expected a printable identifier")
    return value


def _timestamp(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Invalid recording timestamp")
    # Python 3.10's fromisoformat does not support a trailing Z.
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Recording timestamps must include an offset")
    return result.astimezone(timezone.utc)


def _enum(enum_type: type[_EnumT], value: Any) -> _EnumT:
    try:
        return enum_type(value)
    except (ValueError, TypeError):
        raise ValueError(f"Unknown {enum_type.__name__} in recording") from None


def _decode(payload: Any) -> TraceGraph:
    if not isinstance(payload, dict) or payload.get("schema_version") not in (
        _LEGACY_RECORDING_VERSION, RECORDING_VERSION,
    ):
        raise ValueError("Unsupported RudriQ recording version")
    doc = _fields(payload, "schema_version run_id created_at nodes edges", "recording")
    verified = doc["schema_version"] == RECORDING_VERSION
    if not isinstance(doc["nodes"], list) or not isinstance(doc["edges"], list):
        raise ValueError("Recording nodes and edges must be arrays")
    graph = TraceGraph(run_id=_text(doc["run_id"], "run ID"), created_at=_timestamp(doc["created_at"]))
    node_ids: set[str] = set()
    for raw in doc["nodes"]:
        item = _fields(raw, "node_id kind library operation started_at ended_at metadata", "node")
        node_id = _text(item["node_id"], "node ID")
        if node_id in node_ids:
            raise ValueError("Duplicate recording node ID")
        node_ids.add(node_id)
        metadata = item["metadata"]
        kind = _enum(NodeKind, item["kind"])
        if not isinstance(metadata, dict) or _portable_metadata(
            metadata, prompt_verification=verified and kind == NodeKind.PROMPT_ASSEMBLY,
        ) != metadata:
            raise ValueError("Invalid or unsupported recording node metadata")
        graph.add_node(TraceNode(
            node_id=node_id,
            kind=kind,
            library=_text(item["library"], "library"),
            operation=_text(item["operation"], "operation"),
            started_at=_timestamp(item["started_at"]),
            ended_at=_timestamp(item["ended_at"]) if item["ended_at"] is not None else None,
            metadata=metadata,
        ))
    for raw in doc["edges"]:
        item = _fields(raw, "parent_id child_id kind confidence link_method", "edge")
        confidence = item["confidence"]
        if not _number(confidence) or confidence > 1:
            raise ValueError("Recording edge confidence must be a number from 0 to 1")
        # Older runs may refer to upstream nodes not present in the local DB.
        # Keep these links and report their missing endpoints during replay.
        graph.add_edge(TraceEdge(
            parent_id=_text(item["parent_id"], "parent ID"),
            child_id=_text(item["child_id"], "child ID"),
            kind=_enum(EdgeKind, item["kind"]),
            confidence=confidence,
            link_method=_enum(LinkMethod, item["link_method"]),
        ))
    return graph


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field in recording")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("Non-finite number in recording")


def read_recording(path: str | Path) -> TraceGraph:
    """Read a versioned metadata-only recording without a DB or provider SDK."""
    with Path(path).open("rb") as source:
        raw = source.read(MAX_RECORDING_BYTES + 1)
    if len(raw) > MAX_RECORDING_BYTES:
        raise ValueError("Recording exceeds the 32 MiB size limit")
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys,
                             parse_constant=_invalid_constant)
        return _decode(payload)
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid recording JSON or timestamp") from exc


def write_recording(graph: TraceGraph, path: str | Path) -> Path:
    """Atomically write a portable trace, excluding content and arbitrary metadata."""
    output = Path(path)
    if output.suffix.lower() != ".rq":
        raise ValueError("Recording output must use the .rq extension")
    verified = any(
        node.kind == NodeKind.PROMPT_ASSEMBLY
        and node.metadata.get(RUDRIQ_PROMPT_VERIFICATION) == FULL_TEXT_VERIFICATION
        for node in graph.nodes
    )
    payload = {
        "schema_version": RECORDING_VERSION if verified else _LEGACY_RECORDING_VERSION,
        "run_id": graph.run_id,
        "created_at": graph.created_at.isoformat(),
        "nodes": [{
            "node_id": n.node_id, "kind": n.kind.value, "library": n.library,
            "operation": n.operation, "started_at": n.started_at.isoformat(),
            "ended_at": n.ended_at.isoformat() if n.ended_at is not None else None,
            "metadata": _portable_metadata(
                n.metadata, prompt_verification=verified and n.kind == NodeKind.PROMPT_ASSEMBLY,
            ),
        } for n in graph.nodes],
        "edges": [{
            "parent_id": e.parent_id, "child_id": e.child_id, "kind": e.kind.value,
            "confidence": e.confidence, "link_method": e.link_method.value,
        } for e in graph.edges],
    }
    _decode(payload)
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(encoded) > MAX_RECORDING_BYTES:
        raise ValueError("Recording exceeds the 32 MiB size limit")

    temp = None
    try:
        with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(encoded)
        os.replace(temp, output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return output
