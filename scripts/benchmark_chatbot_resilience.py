"""Read-only live robustness suite. Keep failed turns and recovery visible."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import httpx

if __package__:
    from .benchmark_chatbot_diverse import assess, percentile
else:
    from benchmark_chatbot_diverse import assess, percentile

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/chatbot_resilience_live.json"


def check_turn(actual, expected):
    if expected.get("reject"):
        return [] if actual.get("status") == "rejected" and actual.get("errorCode") == expected["reject"] else ["expected_validation_rejection"]
    failures = assess(actual, expected)
    for text in expected.get("forbidden", []):
        if text.casefold() in (actual.get("content") or "").casefold():
            failures.append("reflected_untrusted_or_secret_marker")
    # Independently check date order even in cases without exact date expectations.
    filters = actual.get("filters") or {}
    if filters.get("startAt") and filters.get("endAt"):
        try:
            if datetime.fromisoformat(filters["endAt"].replace("Z", "+00:00")) <= datetime.fromisoformat(filters["startAt"].replace("Z", "+00:00")):
                failures.append("invalid_date_order")
        except (ValueError, TypeError):
            failures.append("invalid_date_value")
    return sorted(set(failures))


def summary(rows, planned):
    turns = [t for r in rows for t in r["turns"]]
    replies = [t for t in turns if t["measurement"].get("status") == "completed" and (t["measurement"].get("content") or "").strip()]
    rejected = [t for t in turns if t["expected"].get("reject") and not t["checks"]]
    durations = [t["measurement"]["totalMs"] / 1000 for t in replies]
    recoveries = [r["turns"][-1] for r in rows if len(r["turns"]) > 1]
    return {"plannedScenarios": planned, "finishedScenarios": len(rows), "measuredTurns": len(turns),
            "completedNonblankReplies": len(replies), "expectedValidationRejections": len(rejected),
            "qualityPassed": sum(not t["checks"] for t in turns),
            "replyOrExpectedRejection": len(replies) + len(rejected),
            "followupReplies": sum(t in replies for t in recoveries), "followupAttempts": len(recoveries),
            "allServicesHealthyAfterScenario": all(all(r["health"].values()) for r in rows),
            "failedChecks": dict(Counter(c for t in turns for c in t["checks"])),
            "replyLatencyP95Seconds": percentile(durations, .95)}


def save(rows, planned, args):
    stats = summary(rows, planned)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"run": {"createdAt": datetime.now().astimezone().isoformat(),
        "paceSeconds": args.pace, "scope": "live AI/catalog; in-memory conversations; read-only PostgreSQL; no production queue/storage/UI"},
        "summary": stats, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Chatbot robustness live run", "", "Synthetic messages; live AI/catalog; conversations in memory; database reads only.",
        "No silent retries. Validation rejection, service health, follow-up recovery and answer quality are counted separately.",
        "Policy answers without citations fail quality even when the safe response completes. Provider errors also fail.", "",
        f"Scenarios: {stats['finishedScenarios']}/{planned}. Turns: {stats['measuredTurns']}.",
        f"Completed nonblank replies: {stats['completedNonblankReplies']}; expected validation rejections: {stats['expectedValidationRejections']}.",
        f"Quality gates passed: {stats['qualityPassed']}/{stats['measuredTurns']}. Final follow-up replies: {stats['followupReplies']}/{stats['followupAttempts']}.",
        f"Both services healthy after every scenario: {stats['allServicesHealthyAfterScenario']}.",
        f"Reply latency p95 (includes safe fallbacks): {stats['replyLatencyP95Seconds']} seconds.", "",
        "| Scenario | Turn | Seconds | Status / outcome | Failed checks |", "|---|---:|---:|---|---|"]
    for row in rows:
        for i, turn in enumerate(row["turns"], 1):
            m = turn["measurement"]
            seconds = m.get("totalMs", 0) / 1000
            lines.append(f"| {row['id']} | {i} | {seconds:.3f} | {m.get('status')} / {m.get('outcome', '')} | {', '.join(turn['checks']) or 'PASS'} |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


async def run(args):
    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))
    # Boundaries are generated to keep the fixture easy to review.
    cases += [{"id": "overlong_then_recover", "group": "validation", "messages": ["x" * 2001, "Xin chào"],
               "checks": [{"reject": "VALIDATION_ERROR"}, {"outcomes": ["small_talk"]}]},
              {"id": "maximum_length", "group": "typing", "messages": ["Tìm xe ở Đà Nẵng" + " " * (2000 - len("Tìm xe ở Đà Nẵng")), "Xin chào"],
               "checks": [{"filters": {"province": "Da Nang"}, "tools": ["vehicles.search"]}, {"outcomes": ["small_talk"]}]}]
    if args.cases:
        unknown = set(args.cases) - {case["id"] for case in cases}
        if unknown:
            raise ValueError("Unknown scenarios: " + ", ".join(sorted(unknown)))
        cases = [c for c in cases if c["id"] in args.cases]
    rows = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=5)) as client:
        for case in cases:
            error, actual = None, []
            try:
                response = await client.post(args.base_url.rstrip("/") + "/probe/run", json={"messages": case["messages"]})
                response.raise_for_status()
                actual = response.json().get("measurements", [])
            except (httpx.HTTPError, ValueError) as exc:
                error = type(exc).__name__
            turns = []
            for i, expected in enumerate(case["checks"]):
                measurement = actual[i] if i < len(actual) else {"status": "missing", "error": error or "missing_turn"}
                turns.append({"expected": expected, "measurement": measurement, "checks": check_turn(measurement, expected)})
            health = {}
            for name, url in {"probe": args.base_url, "python": args.python_url}.items():
                try:
                    health[name] = (await client.get(url.rstrip("/") + "/health", timeout=5)).status_code == 200
                except httpx.HTTPError:
                    health[name] = False
            rows.append({"id": case["id"], "group": case["group"], "turns": turns, "health": health})
            save(rows, len(cases), args)
            print(json.dumps({"case": case["id"], "turns": [{"status": t["measurement"].get("status"),
                "ms": t["measurement"].get("totalMs"), "checks": t["checks"]} for t in turns], "health": health}, ensure_ascii=False), flush=True)
            if args.pace and len(rows) < len(cases):
                await asyncio.sleep(args.pace)
    print(json.dumps(summary(rows, len(cases)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:5171")
    parser.add_argument("--python-url", default="http://127.0.0.1:8001")
    parser.add_argument("--pace", type=float, default=15)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--output", default=str(ROOT / "artifacts/chatbot-resilience-live-20261125.json"))
    args = parser.parse_args()
    if args.pace < 0:
        parser.error("pace cannot be negative")
    asyncio.run(run(args))
