import asyncio

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from langchain_openai_compatible import (
    AccumulatedCompletion, ChunkEvent, acapture_completion, calculate_stats, capture_completion,
)


def deltas():
    yield AIMessageChunk(content="one", response_metadata={"raw_chunks": [
        {"backend": "muse-inference", "choices": [{"delta": {"content": "one"}}]},
    ]})
    yield AIMessageChunk(content=" two", response_metadata={"finish_reason": "stop"})
    yield AIMessageChunk(content="", response_metadata={"raw_chunks": [
        {"usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        {"timings": {"prompt_n": 3, "cache_n": 7, "predicted_n": 2, "prompt_ms": 20,
                     "predicted_ms": 10, "predicted_per_second": 200}},
    ]})


def test_event_iteration_keeps_progress_separate_from_late_stats():
    with capture_completion(deltas()) as stream:
        events = stream.events()
        first = next(events)
        assert isinstance(first, ChunkEvent)
        assert first.chunk.text == stream.preview().text == "one"
        first.raw_chunks[0].clear()
        stream.preview().content = "edited"
        assert next(events).raw_chunks == []
        assert stream.preview().text == "one two"
        with pytest.raises(RuntimeError):
            _ = stream.stats
        late, result = events
        assert len(late.raw_chunks) == 2
        assert result is stream.get_final_completion()
    assert result.raw_chunks[0]["backend"] == "muse-inference"
    assert result.message.text == "one two"
    assert stream.stats == result.stats == calculate_stats(result.message)
    assert result.stats.backend == "muse-inference"
    assert result.stats.input.prefill_ms == 20
    assert result.stats.input.uncached_tokens == 3
    assert result.stats.output.decode_ms == 10
    assert result.stats.total_tokens == 12
    assert "stats" not in result.model_dump()
    assert AccumulatedCompletion.model_validate_json(result.model_dump_json()).stats == result.stats


def test_async_events_and_early_exit():
    async def chunks():
        for chunk in deltas():
            yield chunk

    async def run():
        async with acapture_completion(chunks()) as stream:
            *progress, result = [event async for event in stream.events()]
        assert len(progress) == 3
        assert result.stats.output.tokens_per_second == 200
        async with acapture_completion(chunks()) as stream:
            async for event in stream.events():
                assert isinstance(event, ChunkEvent)
                break
        assert stream.get_trace().outcome == "cancelled"
        assert stream.stats.backend == "muse-inference"
        assert stream.stats.total_tokens is None

    asyncio.run(run())


def test_native_langchain_usage_deltas_without_raw_events():
    chunks = [
        AIMessageChunk(content="hello", usage_metadata={
            "input_tokens": 7, "output_tokens": 0, "total_tokens": 7,
            "input_token_details": {"cache_read": 5},
        }),
        AIMessageChunk(content="!", usage_metadata={
            "input_tokens": 0, "output_tokens": 3, "total_tokens": 3,
            "output_token_details": {"reasoning": 0},
        }),
    ]
    with capture_completion(iter(chunks)) as stream:
        list(stream)
    assert stream.raw_chunks == []
    assert stream.stats.input.uncached_tokens == 2
    assert stream.stats.output.non_reasoning_tokens == 3
    assert stream.stats.total_tokens == 10
    with capture_completion(iter(chunks)) as partial:
        next(partial)
    assert partial.stats.total_tokens == 7


def test_direct_metadata_reports_and_vllm_generation_interval():
    with capture_completion(iter([
        AIMessageChunk(content="ok", response_metadata={"usage": {"completion_tokens": 2}}),
        AIMessageChunk(content="", response_metadata={"usage": {"prompt_tokens": 20, "completion_tokens": 11,
                                                               "prompt_tokens_details": {"cached_tokens": 10}}}),
        AIMessageChunk(content="", response_metadata={"metrics": {"generation_time_ms": 100,
            "time_to_first_token_ms": 50, "tokens_per_second": 73}}),
    ])) as stream:
        list(stream)
    stats = stream.stats
    assert stats.backend == "vllm"
    assert stats.input.tokens_per_second is None
    assert stats.input.estimated_tokens_per_second == 200
    assert stats.output.tokens_per_second == 100
    assert stats.output.overall_tokens_per_second == 73
    assert stats.total_tokens == 31


def test_sglang_without_usage_and_plain_message_fallback():
    message = AIMessage(content="", response_metadata={"timings": {"choices": [{
        "prompt_tokens": 1000, "cached_tokens": 800, "completion_tokens": 101, "reasoning_tokens": 20,
        "e2e_latency": 0.9, "first_token_latency": 0.4, "queue_time": 0.01,
    }]}})
    stats = calculate_stats(message)
    assert stats.input.estimated_tokens_per_second == 500
    assert stats.output.decode_ms == 500
    assert stats.output.tokens_per_second == 200
    assert stats.output.non_reasoning_tokens == 81
    assert stats.queue_ms == 10
    with capture_completion(iter([message])) as stream:
        list(stream)
    assert stream.stats == stats


def test_split_choices_do_not_gain_per_choice_stats_after_assembly():
    chunks = [AIMessageChunk(content="", response_metadata={"raw_chunks": [event]}) for event in [
        {"choices": [{"index": 0}]}, {"choices": [{"index": 1}]},
        {"usage": {"completion_tokens": 4}, "timings": {"predicted_per_second": 100}},
    ]]
    with capture_completion(iter(chunks)) as stream:
        list(stream)
    assert stream.stats.output.tokens == 4
    assert stream.stats.output.tokens_per_second is None
    assert calculate_stats(stream.get_final_completion().message) == stream.stats
