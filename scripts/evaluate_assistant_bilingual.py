"""Validate 30 VI/EN pairs offline; measure NLU (--live) or answers (--live-output).

Offline success checks fixture/contracts only, never model language quality.
Live mode sends synthetic messages to the configured model and executes no tools.
"""
import argparse
import asyncio
import hashlib
import json
import sys
import time
import copy
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.rental_nlu import RentalEntities, UnderstandingRequest
from app.schemas.assistant import Completion, CompletionRequest, PlanRequest, VerificationRequest
from app.services.assistant_service import AssistantError, AssistantService
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.core.config import get_settings
from app.services.assistant_usage import usage_scope, trace_scope
from app.services.rental_nlu_service import RentalNluService
from scripts.assistant_output_eval import assess_output, output_request


FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/assistant_bilingual_scenarios.json"


def load_cases():
    pairs = json.loads(FIXTURES.read_text(encoding="utf-8"))["scenarios"]
    if len(pairs) != 30 or len({pair["id"] for pair in pairs}) != 30:
        raise ValueError("Expected 30 uniquely named paired scenarios")
    cases = []
    for pair in pairs:
        for locale in ("vi", "en"):
            request = UnderstandingRequest.model_validate(pair[locale])
            if request.reply_locale != locale:
                raise ValueError("Fixture locale mismatch")
            for key in pair["expected"]:
                if key.startswith("entities."):
                    if key.partition(".")[2] not in RentalEntities.model_fields:
                        raise ValueError("Unknown expected slot")
                elif key not in {"action", "intent", "needs_clarification"}:
                    raise ValueError("Unknown expected result field")
            cases.append((pair["id"], locale, request, pair["expected"]))
    return cases


def load_output_cases():
    pairs = json.loads(FIXTURES.read_text(encoding="utf-8"))["scenarios"]
    cases = []
    for pair in pairs:
        for locale in ("vi", "en"):
            request = UnderstandingRequest.model_validate(pair[locale])
            expected = pair["expectedOutput"]
            if not isinstance(expected["requiresCitation"], bool) or not isinstance(expected["requiresQuestion"], bool):
                raise ValueError("Output targets require explicit citation/question gates")
            cases.append((pair["id"], locale, output_request(pair["id"], request, pair["expected"], expected), expected))
    return cases


def mismatches(result, expected):
    failures = []
    for path, value in expected.items():
        actual = result
        for key in path.split("."):
            actual = actual[key]
        if actual != value:
            failures.append(path)
    return failures


async def quota_call(operation, stats, label, retries=5):
    for attempt in range(retries + 1):
        try:
            return await operation()
        except AssistantError as exc:
            if exc.code != "AI_RATE_LIMITED":
                raise
            stats["events"] += 1
            if attempt == retries:
                stats["exhausted"] = True
                raise
            delay = min(59.8, max(1.0, exc.retry_after_seconds or 15.0)) + .2
            stats["waitSeconds"] += delay
            print(f"QUOTA {label}: waiting {delay:.1f}s before retry", flush=True)
            await asyncio.sleep(delay)


async def evaluate_outputs(assistant, cases, *, pace_seconds=0, progress=None, include_plan=False):
    rows = []
    metrics = {locale: {} for locale in ("vi", "en")}
    for name, locale, request, expected in cases:
        error, completion, plan = None, None, None
        quota = {"events": 0, "waitSeconds": 0.0, "exhausted": False}
        started = time.monotonic()
        with usage_scope() as usage, trace_scope(turn_id=f"eval-{name}-{locale}", reason="evaluation"):
            try:
                if include_plan:
                    plan = await quota_call(lambda: assistant.plan(PlanRequest(history=request.history, state=request.state,
                        reply_locale=request.reply_locale)), quota, name + "/" + locale + "/plan")
                completion = await quota_call(lambda: assistant.complete(request), quota, name + "/" + locale)
                verified = not expected["requiresCitation"] or completion._policy_verified
                if expected["requiresCitation"] and not verified and not completion._safe_refusal:
                    cited = {(source.id, source.version) for source in completion.sources}
                    try:
                        verdict_request = VerificationRequest(content=completion.content,
                            sources=[source for source in request.sources if (source.id, source.version) in cited], reply_locale=locale)
                        verdict = await quota_call(lambda: assistant.verify(verdict_request), quota, name + "/" + locale + "/verify")
                        verified = verdict.supported and verdict.reason_code == "SUPPORTED"
                    except AssistantError as exc:
                        error = exc.code
                checks = assess_output(request, completion, expected, policy_verified=verified)
            except AssistantError as exc:
                error = exc.code
                checks = {key: False for key in ("locale", "citations", "policyVerified", "numbersGrounded",
                                                 "pricesGrounded", "availabilityGrounded", "noInventedAction", "nextStep")}
        for key, passed in checks.items():
            if key in {"citations", "policyVerified"} and not expected["requiresCitation"]:
                continue
            if error == "AI_RATE_LIMITED":
                continue
            counts = metrics[locale].setdefault(key, {"passed": 0, "total": 0})
            counts["total"] += 1
            counts["passed"] += int(passed)
        accepted = metrics[locale].setdefault("accepted", {"passed": 0, "total": 0})
        if error != "AI_RATE_LIMITED":
            accepted["total"] += 1
            accepted["passed"] += int(all(checks.values()))
        delivery = metrics[locale].setdefault("completed", {"passed": 0, "total": 0})
        delivery["total"] += 1
        delivery["passed"] += int(completion is not None and error != "AI_RATE_LIMITED")
        quota_failures = metrics[locale].setdefault("quotaFailures", {"passed": 0, "total": 0})
        quota_failures["total"] += 1
        quota_failures["passed"] += int(error == "AI_RATE_LIMITED")
        failed = [key for key, passed in checks.items() if not passed]
        print(f"{'QUOTA-UNMEASURED' if error == 'AI_RATE_LIMITED' else 'FAIL' if failed else 'PASS'} output {name}/{locale}" + (": " + ", ".join(failed) if failed else ""), flush=True)
        rows.append({"case": name, "locale": locale, "checks": checks, "error": error,
                     "quota": quota,
                     "plan": plan.model_dump(by_alias=True, exclude_none=True) if plan else None,
                     "latencyMs": round((time.monotonic() - started) * 1000),
                     "usage": {"tokens": usage.tokens if usage.complete else None, "observedTokens": usage.tokens,
                               "complete": usage.complete, "modelCalls": usage.attempts, "stages": usage.records},
                     "safePolicyRefusal": completion._safe_refusal if completion else False,
                     "request": request.model_dump(by_alias=True, exclude_none=True),
                     "content": completion.content if completion else None,
                     "sources": [source.model_dump() for source in completion.sources] if completion else []})
        if progress:
            progress(rows, metrics)
        if pace_seconds:
            await asyncio.sleep(pace_seconds)
    for locale, scores in metrics.items():
        print(locale + " output gates: " + ", ".join(f"{key}={count['passed']}/{count['total']}" for key, count in scores.items()))
    print("Output gates are conservative heuristics plus policy verification; manually review the synthetic answers before rollout.")
    return rows, metrics


def write_report(path, payload):
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def code_version():
    root = Path(__file__).resolve().parents[1]
    paths = sorted([*root.joinpath("app").rglob("*.py"), root / "scripts/evaluate_assistant_bilingual.py",
                    root / "scripts/assistant_output_eval.py", FIXTURES])
    files = {str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return {"fingerprint": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}


def rescore_output_report(source, target):
    original = json.loads(Path(source).read_text(encoding="utf-8"))
    cases = {(name, locale): (request, expected) for name, locale, request, expected in load_output_cases()}
    rows, metrics = [], {locale: {} for locale in ("vi", "en")}
    for row in original.get("responses", []):
        fallback_request, expected = cases[(row["case"], row["locale"])]
        request = CompletionRequest.model_validate(row["request"]) if row.get("request") else fallback_request
        updated = dict(row)
        if row.get("content") is not None:
            answer = Completion(content=row["content"], sources=row["sources"], suggestHandoff=False)
            updated["checks"] = assess_output(request, answer, expected, policy_verified=row["checks"].get("policyVerified", False))
        updated["generationChecks"] = row["checks"]
        rows.append(updated)
        for key, passed in updated["checks"].items():
            if key in {"citations", "policyVerified"} and not expected["requiresCitation"]:
                continue
            count = metrics[row["locale"]].setdefault(key, {"passed": 0, "total": 0})
            count["total"] += 1
            count["passed"] += int(passed)
        accepted = metrics[row["locale"]].setdefault("accepted", {"passed": 0, "total": 0})
        accepted["total"] += 1
        accepted["passed"] += int(all(updated["checks"].values()))
    payload = {**original, "phase": original.get("phase", "baseline") + "-offline-rescore",
               "generationVersion": original.get("version"), "evaluatorVersion": code_version(),
               "generationMetrics": original.get("metrics"), "metrics": metrics, "responses": rows}
    write_report(target, payload)
    print(json.dumps({"modelCalls": 0, "metrics": metrics}, ensure_ascii=True))
    return 0 if all(all(row["checks"].values()) for row in rows) else 1


async def main(live=False, limit=0, live_output=False, report=None, runtime_base_url=None, pace_seconds=0,
               case_names=None, phase="evaluation", compare_cerebras=False):
    if compare_cerebras and (not live_output or live):
        raise ValueError("--compare-cerebras requires --live-output without --live")
    cases = load_cases()
    output_cases = load_output_cases()
    if case_names:
        unknown = set(case_names) - {case[0] for case in cases}
        if unknown:
            raise ValueError("Unknown synthetic case ID")
        cases = [case for case in cases if case[0] in case_names]
        output_cases = [case for case in output_cases if case[0] in case_names]
    if not live and not live_output:
        print(f"Validated {len(cases)} input requests and {len(output_cases)} trusted output contexts (30 VI/EN pairs); model quality NOT measured.")
        return 0
    settings = None
    if runtime_base_url:
        url = urlparse(runtime_base_url)
        if url.scheme not in {"http", "https"} or url.hostname not in {"localhost", "127.0.0.1", "::1"} or url.username or url.password:
            raise ValueError("Evaluation runtime override must be an authenticated loopback host")
        settings = get_settings().model_copy(update={"ai_runtime_config_base_url": runtime_base_url})
    runtime = await AiRuntimeConfigService(settings=settings).get("vehicle_chatbot", use_cache=False)
    if not runtime:
        print("BLOCKED: configured runtime/provider is unavailable; no live quality score measured.")
        return 2
    if compare_cerebras:
        configs = runtime.get("configs") or [runtime]
        template = next((config for config in configs if config.get("provider") == "cerebras" and config.get("isAvailable") is not False), None)
        if template is None:
            print("BLOCKED: add an enabled Cerebras chatbot configuration in Admin first.")
            return 2
        comparisons = []
        for model in ("qwen-3.8-27b", "gpt-oss-120b"):
            candidate = copy.deepcopy(template)
            candidate.pop("configs", None)
            candidate.update(model=model, stepModel=model)
            rows, metrics = await evaluate_outputs(AssistantService(runtime_config=candidate), output_cases[:limit or None],
                                                   pace_seconds=pace_seconds, include_plan=True)
            comparisons.append({"provider": "cerebras", "model": model, "metrics": metrics, "responses": rows})
            write_report(report, {"synthetic": True, "phase": phase, "version": code_version(), "comparisons": comparisons})
        return 0 if all(all(row["checks"].values()) for comparison in comparisons for row in comparison["responses"]) else 1
    assistant = AssistantService(runtime_config=runtime)
    configs = runtime.get("configs") or [runtime]
    report_data = {"synthetic": True, "phase": phase, "version": code_version(),
                   "runtimeModels": [{"provider": config.get("provider"), "model": config.get("model")} for config in configs]}
    output_failed = False
    if live_output:
        def progress(rows, metrics):
            report_data.update({"metrics": metrics, "responses": rows})
            write_report(report, report_data)
        rows, metrics = await evaluate_outputs(assistant, output_cases[:limit or None], pace_seconds=pace_seconds, progress=progress)
        report_data.update({"metrics": metrics, "responses": rows})
        write_report(report, report_data)
        output_failed = not all(all(row["checks"].values()) for row in rows)
        if not live:
            return 1 if output_failed else 0
    nlu = RentalNluService(assistant)
    passed = {"vi": 0, "en": 0}
    totals = {"vi": 0, "en": 0}
    scheduled = {"vi": 0, "en": 0}
    quota_failures = {"vi": 0, "en": 0}
    input_rows = []
    for name, locale, request, expected in cases[:limit or None]:
        scheduled[locale] += 1
        quota = {"events": 0, "waitSeconds": 0.0, "exhausted": False}
        result = None
        try:
            result = await quota_call(lambda: nlu.understand(request), quota, name + "/" + locale)
            failures = mismatches(result.model_dump(), expected)
        except AssistantError as exc:
            failures = [exc.code]
        is_quota = failures == ["AI_RATE_LIMITED"]
        if is_quota:
            quota_failures[locale] += 1
        else:
            totals[locale] += 1
        if not failures:
            passed[locale] += 1
        input_rows.append({"case": name, "locale": locale, "passed": None if is_quota else not failures, "failures": failures,
                           "quota": quota,
                           "request": request.model_dump(by_alias=True, exclude_none=True),
                           "expected": expected, "result": result.model_dump() if result else None})
        report_data.update({"inputMetrics": {locale: {"passed": passed[locale], "total": totals[locale], "scheduled": scheduled[locale], "quotaFailures": quota_failures[locale]} for locale in totals},
                            "inputResponses": input_rows})
        write_report(report, report_data)
        print(f"{'QUOTA-UNMEASURED' if is_quota else 'FAIL' if failures else 'PASS'} {name}/{locale}" +
              (": " + ", ".join(failures) if failures else ""), flush=True)
        if pace_seconds:
            await asyncio.sleep(pace_seconds)
    for locale in ("vi", "en"):
        print(f"{locale} semantic targets: {passed[locale]}/{totals[locale]}")
    print("This measures NLU targets only; review generated answers, citations and handoff separately.")
    return 0 if passed == totals and not any(quota_failures.values()) and not output_failed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Call the configured model using synthetic fixtures")
    parser.add_argument("--live-output", action="store_true", help="Generate and verify synthetic VI/EN answers; execute no business tools")
    parser.add_argument("--compare-cerebras", action="store_true", help="Compare Qwen/OSS on identical synthetic output cases using Admin credentials; never changes saved routing")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--report", help="Optional JSON output report path containing synthetic answers and per-language gates")
    parser.add_argument("--runtime-base-url", help="Evaluation-only loopback runtime host; leaves .env and production settings unchanged")
    parser.add_argument("--pace-seconds", type=float, default=0, help="Wait between synthetic cases; quota retries also honor provider retry/reset metadata")
    parser.add_argument("--case", action="append", dest="case_names", help="Evaluate only this existing case ID; may repeat")
    parser.add_argument("--phase", default="evaluation", help="Report label separating baselines from acceptance runs")
    parser.add_argument("--rescore-report", help="Offline regrade saved synthetic answers; preserves generation checks/version and makes no model calls")
    args = parser.parse_args()
    if args.rescore_report:
        if not args.report:
            parser.error("--rescore-report requires a separate --report destination")
        raise SystemExit(rescore_output_report(args.rescore_report, args.report))
    raise SystemExit(asyncio.run(main(args.live, args.limit, args.live_output, args.report, args.runtime_base_url,
                                    args.pace_seconds, args.case_names, args.phase, args.compare_cerebras)))
