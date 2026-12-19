"""Calculate display statistics from preserved backend reports."""

from math import isfinite

from langchain_core.messages import AIMessage
from pydantic import BaseModel

from .completion import AccumulatedCompletion, InterruptedCompletion
from .reports import collect_reports, infer_backend, multiple_choices


class InputStats(BaseModel):
    tokens: int | None = None
    cached_tokens: int | None = None
    uncached_tokens: int | None = None
    prefill_ms: float | None = None
    estimated_tokens_per_second: float | None = None
    tokens_per_second: float | None = None


class DraftStats(BaseModel):
    drafted_tokens: int | None = None
    accepted_tokens: int | None = None
    acceptance_rate: float | None = None
    mean_accept_length: float | None = None


class OutputStats(BaseModel):
    tokens: int | None = None
    reasoning_tokens: int | None = None
    non_reasoning_tokens: int | None = None
    tokens_per_second: float | None = None
    draft: DraftStats | None = None
    decode_ms: float | None = None
    mean_itl_ms: float | None = None
    overall_tokens_per_second: float | None = None


class CompletionStats(BaseModel):
    input: InputStats
    output: OutputStats
    time_to_first_token_ms: float | None = None
    queue_ms: float | None = None
    backend: str | None = None
    total_tokens: int | None = None


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _number(fields, key):
    value = fields.get(key)
    if type(value) in (float, int) and isfinite(value) and value >= 0:
        return value
    return None


def _count(fields, key):
    value = fields.get(key)
    return value if type(value) is int and value >= 0 else None


def _ratio(numerator, denominator):
    if numerator is not None and denominator is not None and denominator > 0:
        return numerator / denominator
    return None


def acceptance_rate(drafted, accepted):
    """Fraction accepted, preserving the distinction between unknown and zero."""
    if accepted is not None and drafted is not None and 0 <= accepted <= drafted:
        return _ratio(accepted, drafted)
    return None


def uncached_tokens(total, cached):
    if total is not None and cached is not None and 0 <= cached <= total:
        return total - cached
    return None


def aggregate_token_rate(counts, durations_ms, *, exclude_first=False):
    """Pool measured intervals. Decode after TTFT excludes one token per turn."""
    intervals = 0
    elapsed = 0
    for count, duration in zip(counts, durations_ms, strict=True):
        if count is None or duration is None or duration < 0:
            return None
        intervals += max(0, count - int(exclude_first))
        elapsed += duration
    return _ratio(intervals * 1000, elapsed) if intervals else None


def _draft(fields, drafted_key, accepted_key, rate_key=None, length_key=None):
    drafted = _count(fields, drafted_key)
    accepted = _count(fields, accepted_key)
    rate = _number(fields, rate_key)
    if rate is None:
        rate = acceptance_rate(drafted, accepted)
    length = _number(fields, length_key)
    if any(v is not None for v in (drafted, accepted, rate, length)):
        return DraftStats(drafted_tokens=drafted, accepted_tokens=accepted,
                          acceptance_rate=rate, mean_accept_length=length)
    return None


def _first(*values):
    return next((v for v in values if v is not None), None)


def _ms(fields, key):
    seconds = _number(fields, key)
    return seconds * 1000 if seconds is not None else None


def _sglang(timings, extension, inp: InputStats, out: OutputStats):
    choices = timings.get("choices")
    choice = _object(choices[0]) if isinstance(choices, list) and len(choices) == 1 else {}
    if inp.tokens is None:
        inp.tokens = _count(choice, "prompt_tokens")
    if inp.cached_tokens is None:
        inp.cached_tokens = _count(choice, "cached_tokens")
    if out.tokens is None:
        out.tokens = _count(choice, "completion_tokens")
    if out.reasoning_tokens is None:
        out.reasoning_tokens = _count(choice, "reasoning_tokens")
    out.tokens_per_second = _number(choice, "decode_throughput") or None
    out.mean_itl_ms = _ratio(1000, out.tokens_per_second)
    forward = _number(choice, "forward_entry_time")
    prefilled = _number(choice, "prefill_finished_time")
    if forward is not None and prefilled is not None and prefilled >= forward:
        inp.prefill_ms = (prefilled - forward) * 1000
    ttft_ms = _ms(choice, "first_token_latency")
    queue_ms = _ms(choice, "queue_time")
    elapsed = _ms(choice, "e2e_latency")
    if elapsed is not None and ttft_ms is not None and elapsed >= ttft_ms:
        out.decode_ms = elapsed - ttft_ms
    if elapsed and out.tokens is not None:
        out.overall_tokens_per_second = out.tokens * 1000 / elapsed
    spec = {**choice, **_object(extension.get("spec_tokens_details"))}
    out.draft = _draft(spec, "spec_num_proposed_drafts", "spec_num_correct_drafts",
                       "spec_accept_rate", "spec_accept_length")
    return ttft_ms, queue_ms


def _vllm(metrics, out: OutputStats):
    ttft_ms = _number(metrics, "time_to_first_token_ms")
    queue_ms = _number(metrics, "queue_time_ms")
    out.decode_ms = _number(metrics, "generation_time_ms")
    out.mean_itl_ms = _number(metrics, "mean_itl_ms")
    out.overall_tokens_per_second = _number(metrics, "tokens_per_second")
    out.tokens_per_second = _ratio(1000, out.mean_itl_ms)
    out.draft = _draft(_object(metrics.get("speculative_decoding")), "num_draft_tokens",
                       "num_accepted_draft_tokens", "draft_acceptance_rate", "mean_acceptance_length")
    return ttft_ms, queue_ms


def _flat_timings(timings, inp: InputStats, out: OutputStats):
    if inp.cached_tokens is None:
        inp.cached_tokens = _count(timings, "cache_n")
    inp.prefill_ms = _number(timings, "prompt_ms")
    out.decode_ms = _number(timings, "predicted_ms")
    inp.uncached_tokens = _count(timings, "prompt_n")
    if inp.tokens is None and inp.uncached_tokens is not None and inp.cached_tokens is not None:
        inp.tokens = inp.uncached_tokens + inp.cached_tokens
    if out.tokens is None:
        out.tokens = _count(timings, "predicted_n")
    inp.tokens_per_second = _number(timings, "prompt_per_second")
    out.tokens_per_second = _number(timings, "predicted_per_second")
    out.draft = _draft(timings, "draft_n", "draft_n_accepted")


def calculate_stats(source: AccumulatedCompletion | InterruptedCompletion | AIMessage) -> CompletionStats:
    """Read the latest report of each kind. All calculations are request-local."""
    if isinstance(source, InterruptedCompletion):
        metadata = source.reports
        events = source.raw_chunks
        backend = source.backend
        native = source.usage_metadata or {}
    else:
        message = source.message if isinstance(source, AccumulatedCompletion) else source
        metadata = message.response_metadata
        events = source.raw_chunks if isinstance(source, AccumulatedCompletion) else metadata.get("raw_chunks", [])
        backend = metadata.get("backend")
        native = message.usage_metadata or {}
    return _calculate(metadata, events, backend, native)


def calculate_report_stats(report: dict) -> CompletionStats:
    """Accept projected usage, metrics, timings and sglext without a LangChain message."""
    return _calculate(report, [], report.get("backend"), {})


def _calculate(metadata, events, backend, native):
    payload = _object(metadata.get("raw_response"))
    reports = collect_reports([metadata, payload, *events])
    backend = backend or next((e["backend"] for e in events if e.get("backend")), None)
    backend = backend or infer_backend({**payload, **reports}, metadata)
    multi = (metadata.get("multiple_choices") or multiple_choices(metadata) or multiple_choices(payload)
             or any(multiple_choices(e) for e in events)
             or multiple_choices(reports.get("timings", {})))

    usage = reports.get("usage") or _object(metadata.get("token_usage"))
    prompt = _object(usage.get("prompt_tokens_details") or usage.get("input_token_details"))
    completion = _object(usage.get("completion_tokens_details") or usage.get("output_token_details"))
    inp = InputStats(
        tokens=_first(_count(usage, "prompt_tokens"), _count(usage, "input_tokens"), _count(native, "input_tokens")),
        cached_tokens=_first(_count(prompt, "cached_tokens"), _count(prompt, "cache_read"),
                             _count(_object(native.get("input_token_details")), "cache_read")),
    )
    out = OutputStats(
        tokens=_first(_count(usage, "completion_tokens"), _count(usage, "output_tokens"), _count(native, "output_tokens")),
        reasoning_tokens=_first(_count(completion, "reasoning_tokens"), _count(completion, "reasoning"),
                                _count(usage, "reasoning_tokens"),
                                _count(_object(native.get("output_token_details")), "reasoning")),
    )

    # Usage is request-wide. Never combine it with a single choice's diagnostics.
    if multi:
        reports = {}
    timings = reports.get("timings", {})
    metrics = reports.get("metrics", {})
    ttft_ms = queue_ms = None
    if "choices" in timings or "sglext" in reports:
        ttft_ms, queue_ms = _sglang(timings, reports.get("sglext", {}), inp, out)
    elif metrics:
        ttft_ms, queue_ms = _vllm(metrics, out)
    elif timings:
        _flat_timings(timings, inp, out)

    if inp.uncached_tokens is None:
        inp.uncached_tokens = uncached_tokens(inp.tokens, inp.cached_tokens)
    if inp.uncached_tokens and inp.prefill_ms and inp.tokens_per_second is None:
        inp.tokens_per_second = inp.uncached_tokens * 1000 / inp.prefill_ms
    # TTFT includes scheduling and first-token work. Keep this estimate separate.
    if inp.uncached_tokens and ttft_ms:
        inp.estimated_tokens_per_second = aggregate_token_rate([inp.uncached_tokens], [ttft_ms])
    # SGLang and vLLM generation time spans N-1 inter-token intervals.
    if ((metrics or "choices" in timings) and out.tokens_per_second is None
            and out.decode_ms and out.tokens is not None and out.tokens > 1):
        out.tokens_per_second = aggregate_token_rate([out.tokens], [out.decode_ms], exclude_first=True)
    if out.reasoning_tokens is not None and out.tokens is not None and out.reasoning_tokens <= out.tokens:
        out.non_reasoning_tokens = out.tokens - out.reasoning_tokens
    total = _first(_count(usage, "total_tokens"), _count(native, "total_tokens"))
    if total is None and inp.tokens is not None and out.tokens is not None:
        total = inp.tokens + out.tokens
    return CompletionStats(input=inp, output=out, time_to_first_token_ms=ttft_ms,
                           queue_ms=queue_ms, backend=backend, total_tokens=total)
