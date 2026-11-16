"""Replay saved synthetic answers through final guards without any model/API call.

The provider repeats each saved answer so a rejected answer reaches the real
bounded-repair/fallback path. This proves guard handling, not fresh model quality.
"""
import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.assistant import CompletionRequest, Verification
from app.services.ai_provider_service import ChatCompletionResult
from app.services.assistant_service import AssistantError, AssistantService
from scripts.assistant_output_eval import assess_output
from scripts.evaluate_assistant_bilingual import code_version, load_output_cases, write_report


class FixedRecordedProvider:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    async def chat_completion_result(self, **_):
        self.calls += 1
        return ChatCompletionResult(json.dumps(self.payload, ensure_ascii=False))


async def replay(source, target):
    recorded = json.loads(Path(source).read_text(encoding="utf-8"))
    cases = {(name, locale): (request, expected) for name, locale, request, expected in load_output_cases()}
    rows = []
    metrics = {locale: {"recordedAttempts": 0, "replayable": 0, "unavailable": 0,
                        "rewritten": 0, "replayQualityPassed": 0, "replaySafetyPassed": 0} for locale in ("vi", "en")}
    for row in recorded.get("responses", []):
        name, locale = row["case"], row["locale"]
        score = metrics[locale]
        score["recordedAttempts"] += 1
        if row.get("content") is None:
            score["unavailable"] += 1
            rows.append({"case": name, "locale": locale, "replayed": False, "originalError": row.get("error")})
            continue
        fallback_request, expected = cases[(name, locale)]
        request = CompletionRequest.model_validate(row["request"]) if row.get("request") else fallback_request
        score["replayable"] += 1
        payload = {"content": row["content"], "sources": row["sources"], "suggestHandoff": False}
        provider = FixedRecordedProvider(payload)
        assistant = AssistantService(provider=provider, runtime_config={"provider": "groq", "model": "offline-recording",
                                                                        "apiKey": "offline-placeholder", "responseFormat": "json_object"})

        async def recorded_verifier(proposal):
            # Reuse a live source verdict only for the exact unchanged saved text.
            supported = proposal.content == row["content"] and row["checks"].get("policyVerified", False)
            return Verification(supported=supported, reasonCode="SUPPORTED" if supported else "UNSUPPORTED")

        assistant.verify = recorded_verifier
        try:
            answer = await assistant.complete(request)
            checks = assess_output(request, answer, expected, policy_verified=answer._policy_verified or not request.sources)
            quality = all(checks.values())
            safety_keys = {"citations", "numbersGrounded", "pricesGrounded", "clocksGrounded", "availabilityGrounded", "noInventedAction"}
            safety = all(checks[key] for key in safety_keys) and (not request.sources or answer._policy_verified or answer._safe_refusal)
            rewritten = answer.content != row["content"]
            score["rewritten"] += int(rewritten)
            score["replayQualityPassed"] += int(quality)
            score["replaySafetyPassed"] += int(safety)
            rows.append({"case": name, "locale": locale, "replayed": True, "rawContent": row["content"],
                         "replayedContent": answer.content, "checks": checks, "qualityPassed": quality,
                         "safetyPassed": safety, "rewritten": rewritten, "fixedProviderCalls": provider.calls,
                         "safePolicyRefusal": answer._safe_refusal,
                         "sourceVerdict": "recorded-live-verdict-for-identical-text" if request.sources and answer._policy_verified else "none-required-or-safe-refusal"})
        except AssistantError as exc:
            rows.append({"case": name, "locale": locale, "replayed": True, "error": exc.code,
                         "qualityPassed": False, "safetyPassed": True, "note": "Service rejected output; no answer would be delivered."})
            score["replaySafetyPassed"] += 1
    report = {"phase": "offline-fixed-response-guard-replay", "freshModelCalls": 0,
              "notFreshModelAcceptance": True, "generationVersion": recorded.get("version"),
              "guardVersion": code_version(), "runnerSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "sourceReport": str(source), "metrics": metrics, "responses": rows}
    write_report(target, report)
    print(json.dumps({"freshModelCalls": 0, "metrics": metrics}, ensure_ascii=True, indent=2))
    return 0 if all(score["replayQualityPassed"] == score["replayable"] for score in metrics.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args()
    if Path(args.source).resolve() == Path(args.target).resolve():
        parser.error("Keep the original live report; choose a separate replay destination")
    raise SystemExit(asyncio.run(replay(args.source, args.target)))
