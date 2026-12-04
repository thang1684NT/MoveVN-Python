"""Bounded provider diagnostics for internal logs and authenticated model tests."""
from __future__ import annotations

import json
import re
from urllib.parse import quote, quote_plus

import httpx


def safe_provider_message(value: str, *, api_key: str, input_text: str = "", limit: int = 600) -> str:
    redactions = {api_key, quote(api_key, safe=""), quote_plus(api_key)}
    if input_text:
        redactions.update({input_text, json.dumps(input_text, ensure_ascii=False)[1:-1],
                           json.dumps(input_text, ensure_ascii=True)[1:-1]})
    for secret in sorted(filter(None, redactions), key=len, reverse=True):
        value = value.replace(secret, "[REDACTED]")
    value = re.sub(r"AIza[\w-]{20,}", "[REDACTED]", value)
    value = re.sub(r"(?i)\bBearer\s+[^\s\"'<>;,]+", "Bearer [REDACTED]", value)
    value = re.sub(
        r"(?i)([\"']?(?:x-goog-api-key|x-api-key|api[_-]?key|access_token|key)[\"']?\s*[:=]\s*[\"']?)[^\s\"'&<>,;}\]]+",
        r"\1[REDACTED]", value,
    )
    value = " ".join(value.split())
    return value if len(value) <= limit else value[:limit] + "..."


def gemini_embedding_diagnostic(response: httpx.Response, *, api_key: str, input_text: str) -> dict:
    diagnostic = {"http_status": response.status_code, "google_status": None, "google_reasons": [],
                  "google_message": "Gemini returned an error without a message."}
    if len(response.content) > 16384:
        diagnostic["google_message"] = "Gemini error response omitted because it is too large."
        return diagnostic
    try:
        payload = response.json()
    except (ValueError, RecursionError):
        diagnostic["google_message"] = "Gemini returned a non-JSON error response."
        return diagnostic
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return diagnostic

    def machine_code(value):
        if (isinstance(value, str) and re.fullmatch(r"[A-Z][A-Z_0-9]{0,63}", value)
                and safe_provider_message(value, api_key=api_key, input_text=input_text) == value):
            return value
        return None

    diagnostic["google_status"] = machine_code(error.get("status"))
    if isinstance(error.get("message"), str) and error["message"].strip():
        diagnostic["google_message"] = safe_provider_message(
            error["message"], api_key=api_key, input_text=input_text)
    details = error.get("details")
    if isinstance(details, list):
        diagnostic["google_reasons"] = sorted({
            reason for detail in details if isinstance(detail, dict)
            if (reason := machine_code(detail.get("reason")))
        })[:4]
    return diagnostic


def embedding_failure_message(code: str, diagnostic: dict | None) -> str:
    if not diagnostic:
        return code
    status = f" HTTP {diagnostic['http_status']}" if diagnostic.get("http_status") else ""
    google_status = f" ({diagnostic['google_status']})" if diagnostic.get("google_status") else ""
    return f"{code}: Gemini{status}{google_status}: {diagnostic['google_message']}"
