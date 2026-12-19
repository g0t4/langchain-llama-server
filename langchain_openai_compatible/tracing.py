"""Opt-in local tracing. Model evidence stays separate from application events."""

import json
import os
import time
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, AIMessageChunk, message_chunk_to_message

from .completion import AccumulatedCompletion, InterruptedCompletion
from .stats import calculate_stats


def model_trace_fields(
    source: AccumulatedCompletion | InterruptedCompletion | AIMessage, *, include_completion: bool = True,
) -> dict:
    """Serialize one model round. Use include_completion=False for metrics-only sinks."""
    # Full rounds retain explicit nulls for replay. Compact metrics omit missing values.
    fields = {"stats": calculate_stats(source).model_dump(mode="json", exclude_none=not include_completion)}
    if not include_completion:
        return fields
    if isinstance(source, AIMessage):
        # LangGraph emits a merged chunk at model end. Keep raw events exactly once.
        message = message_chunk_to_message(source) if isinstance(source, AIMessageChunk) else source
        metadata = dict(message.response_metadata)
        events = metadata.pop("raw_chunks", [])
        source = AccumulatedCompletion(
            message=message.model_copy(update={"response_metadata": metadata}), raw_chunks=events,
        )
    fields["completion"] = source.model_dump(mode="json")
    return fields


class JsonlTrace:
    """One private, immediately readable local event log per agent run."""

    def __init__(self, directory: Path, trace_id: str | None = None):
        self.trace_id = trace_id or uuid4().hex[:12]
        if Path(self.trace_id).name != self.trace_id:
            raise ValueError("trace_id must be a filename component")
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = directory / f"{time.time():.6f}-{self.trace_id}.json"
        self.event("trace_started")

    def event(self, event_type: str, **fields) -> None:
        self._write({**fields, "type": event_type, "timestamp": time.time(), "trace_id": self.trace_id})

    def _write(self, event: dict) -> None:
        line = json.dumps(event, default=str, ensure_ascii=False) + "\n"
        with os.fdopen(os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600),
                       "w", encoding="utf-8") as stream:
            stream.write(line)
