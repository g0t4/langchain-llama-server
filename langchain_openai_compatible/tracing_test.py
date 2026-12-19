import json

from langchain_core.messages import AIMessage, AIMessageChunk

from . import AccumulatedCompletion, InterruptedCompletion, JsonlTrace, model_trace_fields


def test_merged_events_preserved_once_without_mutating_graph():
    events = [{"usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}]
    output = AIMessageChunk(content=" private", response_metadata={"raw_chunks": events})
    record = model_trace_fields(output)
    completion = AccumulatedCompletion.model_validate(record["completion"])
    assert completion.raw_chunks == output.response_metadata["raw_chunks"] == events
    assert "raw_chunks" not in completion.message.response_metadata
    assert completion.message.content == " private"
    assert completion.stats.total_tokens == record["stats"]["total_tokens"] == 15
    assert record["stats"] == completion.stats.model_dump(mode="json")
    assert model_trace_fields(output, include_completion=False) == {
        "stats": completion.stats.model_dump(mode="json", exclude_none=True)
    }


def test_invoke_and_interruption_are_readable_immediately(tmp_path):
    trace = JsonlTrace(tmp_path)
    answer = AIMessage(content="answer", response_metadata={"raw_response": {"backend": "custom"}})
    trace.event("model_round", **model_trace_fields(answer))
    partial = InterruptedCompletion(outcome="cancelled", raw_chunks=[{"delta": "x"}], client_timing=None)
    trace.event("model_round", **model_trace_fields(partial))
    start, first, second = map(json.loads, trace.path.read_text().splitlines())
    assert start["trace_id"] == first["trace_id"] == second["trace_id"] == trace.trace_id
    assert first["completion"]["message"]["response_metadata"] == answer.response_metadata
    assert second["completion"] == partial.model_dump(mode="json")
    assert trace.path.stat().st_mode & 0o077 == 0
