"""Collect per-request diagnostics independently of LangChain chunk merging."""

import re


REPORT_KEYS = ("usage", "metrics", "timings", "sglext")


def collect_reports(events):
    """Each report is a snapshot. Different reports may arrive in different events."""
    return {key: event[key] for event in events for key in REPORT_KEYS
            if isinstance(event.get(key), dict)}


def multiple_choices(event):
    choices = event.get("choices")
    return isinstance(choices, list) and (
        len(choices) > 1 or any(isinstance(c, dict) and c.get("index", 0) != 0 for c in choices)
    )


def infer_backend(payload: dict, generation_info: dict | None = None) -> str | None:
    headers = (generation_info or {}).get("headers") or {}
    declared = headers.get("x-inference-backend", "").strip().lower()
    if declared:
        return declared
    backend = payload.get("backend")
    if isinstance(backend, str) and backend.strip():
        return backend.strip().lower()
    if headers.get("server", "").lower() == "llama.cpp":
        return "llama-server"

    fingerprint = payload.get("system_fingerprint") or ""
    if fingerprint.startswith("vllm-"):
        return "vllm"
    if re.fullmatch(r"b[0-9]+-[0-9a-f]+", fingerprint):
        return "llama-server"

    timings = payload.get("timings")
    if payload.get("sglext") is not None or (
        isinstance(timings, dict) and "choices" in timings
    ):
        return "sglang"
    if isinstance(timings, dict):
        return "llama-server"
    if isinstance(payload.get("usage"), dict) and isinstance(payload.get("metrics"), dict):
        return "vllm"
    if any("matched_stop" in choice for choice in payload.get("choices") or []):
        return "sglang"
    return None
