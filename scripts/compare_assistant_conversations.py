"""Read-only live comparison on fixed conversation/source snapshots.

Credentials travel to isolated workers via stdin, never reports or command lines.
This measures Python chat planning/completion/verification, not browser/DB search latency.
Use --input with [{name, history, state, sourceTitles, planOnly?}] and a baseline checkout.
Review full answers against CMS; keyword checks alone do not establish answer quality.
"""
import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


async def worker(args):
    sys.path.insert(0, str(Path(args.code_root).resolve()))
    from app.core.ai_resources import ai_resources
    from app.schemas.assistant import CompletionRequest, PlanRequest, Source
    from app.services.assistant_service import AssistantService
    from app.services.assistant_usage import trace_scope, usage_scope
    try:
        from app.services.assistant_usage import call_budget_scope
    except ImportError:
        from contextlib import nullcontext
        call_budget_scope = lambda limit: nullcontext()
    from app.services.ai_task_executor import AssistantError
    from app.services.ai_provider_service import AiProviderService
    from app.schemas.assistant import Verification

    payload = json.loads(sys.stdin.read())
    pacing = {"last": 0.0, "wait": 0.0}
    async def pace():
        wait = max(0, args.pace - (time.monotonic() - pacing["last"]))
        await asyncio.sleep(wait)
        pacing["wait"] += wait
        pacing["last"] = time.monotonic()

    class PacedAssistant(AssistantService):
        async def _generate(self, prompt, context, result_type, **kwargs):
            if result_type is not Verification:
                await pace()
            return await super()._generate(prompt, context, result_type, **kwargs)

        async def verify(self, request):
            await pace()  # outside the verifier's real request timeout
            return await super().verify(request)

    class RecordedProvider(AiProviderService):
        def __init__(self):
            self.outputs = []

        async def chat_completion_result(self, *args, **kwargs):
            result = await super().chat_completion_result(*args, **kwargs)
            self.outputs.append({"content": result.content, "error": result.error_code})
            return result

    rows = []
    destination = Path(args.report)
    async with ai_resources():
        for case in payload["cases"]:
            started, old_wait = time.monotonic(), pacing["wait"]
            provider = RecordedProvider()
            assistant = PacedAssistant(provider=provider, runtime_config=copy.deepcopy(payload["runtime"]))
            sources = [Source.model_validate(source) for source in payload["sources"]
                       if source["title"] in case["sourceTitles"]]
            request = PlanRequest(history=case["history"][-21:], state=case.get("state"))
            result, plan, error = None, None, None
            with trace_scope(turn_id="comparison-" + case["name"], reason=args.phase), usage_scope() as usage, call_budget_scope(6):
                try:
                    plan = await assistant.plan(request)
                    if not case.get("planOnly"):
                        if plan.tools:
                            raise AssistantError("EVALUATION_UNEXPECTED_TOOL")
                        if plan.intent == "GENERAL_ADVICE":
                            sources = []
                        result = await assistant.complete(CompletionRequest(history=request.history, sources=sources,
                            tool_results=[], state={**(case.get("state") or {}), "lastIntent": plan.intent}))
                except AssistantError as exc:
                    error = exc.code
            row = {"case": case["name"], "question": request.history[-1].content,
                "historyHash": hashlib.sha256(json.dumps(case["history"], ensure_ascii=False).encode()).hexdigest(),
                "plan": plan.model_dump(by_alias=True) if plan else None,
                "answer": result.model_dump(by_alias=True) if result else None,
                "safeRefusal": result._safe_refusal if result else None,
                "sourceExcerpt": getattr(result, "_source_excerpt", False) if result else None,
                "verified": result._policy_verified if result else None,
                "error": error, "chatModelCalls": usage.attempts, "chatTokens": usage.tokens,
                "usageComplete": usage.complete, "calls": usage.records, "outputs": provider.outputs,
                "serviceMsExcludingPacing": round((time.monotonic() - started - (pacing["wait"] - old_wait)) * 1000),
                "sourceSnapshots": [{"id": s.id, "version": s.version, "hash": s.content_hash} for s in sources]}
            rows.append(row)
            destination.write_text(json.dumps({"phase": args.phase, "snapshot": payload["snapshot"],
                "measurementScope": "Python chat stages; excludes embedding, backend rendering and real catalog tools",
                "responses": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({k: row[k] for k in ("case", "error", "safeRefusal", "chatModelCalls", "chatTokens")}), flush=True)
            if sum(r["chatTokens"] for r in rows) > 60000:
                print("Stopped at comparison token limit", flush=True)
                break


async def capture(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import asyncpg
    from app.core.ai_resources import ai_resources
    from app.services.ai_runtime_config_service import AiRuntimeConfigService
    from app.services.vehicle_ai_utils import get_db_dsn
    cases = json.loads(Path(args.input).read_text(encoding="utf-8"))
    async with ai_resources():
        runtime = await AiRuntimeConfigService().get("vehicle_chatbot", use_cache=False)
    configs = (runtime or {}).get("configs") or [runtime]
    profile = next((c for c in configs if c and c.get("provider") == "cerebras"
                    and c.get("model") == "gpt-oss-120b" and c.get("isAvailable") is not False), None)
    if profile is None:
        raise RuntimeError("Enabled Cerebras gpt-oss-120b profile required")
    dsn, error = get_db_dsn()
    if error:
        raise RuntimeError("CMS snapshot unavailable")
    connection = await asyncpg.connect(dsn, timeout=5)
    try:
        pages = await connection.fetch('''SELECT id,version,title,slug,content,content_type,policy_key,policy_scope,
            effective_from_utc,effective_to_utc,supersedes_page_id FROM "CmsPages"
            WHERE is_active AND status='PUBLISHED' AND policy_scope='public'
            AND (effective_from_utc IS NULL OR effective_from_utc <= now())
            AND (effective_to_utc IS NULL OR effective_to_utc > now())''')
    finally:
        await connection.close()
    sources = []
    titles = {title for case in cases for title in case["sourceTitles"]}
    for page in pages:
        if page["title"] not in titles:
            continue
        # Complete policy text is shared by both versions. Refuse an oversized
        # page instead of silently losing a condition/exception to truncation.
        if len(page["content"]) > 4000:
            raise RuntimeError("CMS excerpt exceeds comparison limit: " + page["title"])
        source = {key: page[key] for key in ("id", "version", "title", "slug")}
        source.update(excerpt=page["content"], contentType=page["content_type"], policyKey=page["policy_key"],
            policyScope=page["policy_scope"], contentHash=hashlib.sha256(page["content"].encode()).hexdigest().upper())
        for key, name in (("effective_from_utc", "effectiveFromUtc"), ("effective_to_utc", "effectiveToUtc")):
            if page[key]:
                source[name] = page[key].isoformat()
        if page["supersedes_page_id"] is not None:
            source["supersedesPageId"] = page["supersedes_page_id"]
        sources.append(source)
    missing = titles - {s["title"] for s in sources}
    if missing:
        raise RuntimeError("Missing current CMS titles: " + ", ".join(sorted(missing)))
    return {"runtime": profile, "sources": sources, "cases": cases,
        "snapshot": {"provider": profile["provider"], "model": profile["model"],
            "configId": profile.get("taskConfigId"), "sourceHash": hashlib.sha256(
                json.dumps(sources, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}}


def main(args):
    if args.code_root:
        asyncio.run(worker(args))
        return
    payload = asyncio.run(capture(args))
    output = Path(args.report)
    output.mkdir(parents=True, exist_ok=True)
    phases = [("current", str(Path(__file__).resolve().parents[1]))] if args.current_only else [
        ("baseline", args.baseline_root), ("current", str(Path(__file__).resolve().parents[1]))]
    for phase, root in phases:
        process = subprocess.Popen([sys.executable, "-X", "utf8", __file__, "--code-root", root,
            "--phase", phase, "--report", str(output / (phase + ".json")), "--pace", str(args.pace)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        process.stdin.write(json.dumps(payload, ensure_ascii=False))
        process.stdin.close()
        for line in process.stdout:
            print(phase + " " + line.rstrip(), flush=True)
        if process.wait() != 0:
            raise RuntimeError("Comparison worker failed: " + phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root")
    parser.add_argument("--current-only", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--report", required=True)
    parser.add_argument("--pace", type=float, default=12)
    parser.add_argument("--code-root", help=argparse.SUPPRESS)
    parser.add_argument("--phase", help=argparse.SUPPRESS)
    main(parser.parse_args())
