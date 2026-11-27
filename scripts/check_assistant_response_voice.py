"""Review real model prose with synthetic trusted evidence; no tools or database writes.

The acceptance gates check factual constraints, not subjective style. Read the
printed synthetic answers to review tone. Runtime credentials stay in memory.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.assistant_service import AssistantService
from scripts.evaluate_assistant_bilingual import load_output_cases
from scripts.assistant_output_eval import assess_output


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-stdin", action="store_true")
    parser.add_argument("--case", help="Only run a named case")
    args = parser.parse_args()
    runtime = json.load(sys.stdin) if args.runtime_stdin else None
    selected = {("browse_model", "vi"), ("browse_model", "en"), ("tomorrow_partial", "vi"),
                ("ambiguous_date_edit", "vi"), ("foreign_licence", "vi")}
    failed = 0
    for name, locale, request, expected in load_output_cases():
        if (name, locale) not in selected or args.case and args.case != name:
            continue
        try:
            answer = await asyncio.wait_for(AssistantService(runtime_config=runtime).complete(request), 40)
            checks = assess_output(request, answer, expected, policy_verified=answer._policy_verified or not expected["requiresCitation"])
            failed += int(not all(checks.values()))
            print(json.dumps({"case": name, "locale": locale, "checks": checks, "content": answer.content}, ensure_ascii=True), flush=True)
        except Exception as exc:
            failed += 1
            print(json.dumps({"case": name, "locale": locale, "status": "FAIL", "type": type(exc).__name__, "code": getattr(exc, "code", None)}), flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
