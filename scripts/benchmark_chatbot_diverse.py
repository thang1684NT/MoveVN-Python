"""Read-only live dialogue benchmark with explicit quality gates and failure accounting.

Start AssistantLatencyProbe and Python first. All customer text is synthetic.
No benchmark attempt retries silently: failures and missing turns stay in the denominator.
"""
import argparse
import asyncio
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

import httpx

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/chatbot_diverse_live.json"


def same_value(key, actual, expected):
    if key in ("startAt", "endAt") and isinstance(actual, str):
        try:
            return datetime.fromisoformat(actual.replace("Z", "+00:00")) == datetime.fromisoformat(expected)
        except (ValueError, TypeError):
            return False
    return actual == expected


def assess(measurement, expected):
    failures = []
    if measurement.get("status") != "completed":
        failures.append("failed:" + str(measurement.get("errorCode") or measurement.get("error") or "unknown"))
    content = (measurement.get("content") or "").strip()
    if not content:
        failures.append("blank_reply")
    outcome = measurement.get("outcome")
    if outcome == "partial" or content.startswith(("Mình chưa tra cứu xong", "I haven't finished")):
        failures.append("unfinished_reply")
    filters = measurement.get("filters") or {}
    for key, value in expected.get("filters", {}).items():
        if not same_value(key, filters.get(key), value):
            failures.append("filter:" + key)
    for key in expected.get("absent", []):
        if filters.get(key) is not None:
            failures.append("invented_or_uncleared:" + key)
    if expected.get("locale") and measurement.get("replyLocale") != expected["locale"]:
        failures.append("reply_locale")
    if expected.get("outcomes") and outcome not in expected["outcomes"]:
        failures.append("unexpected_outcome")
    if expected.get("sources") and not measurement.get("sources"):
        failures.append("policy_not_sourced")
    if expected.get("question") and "?" not in content:
        failures.append("missing_question")
    results = measurement.get("toolResults") or []
    names = {tool.get("name") for tool in results}
    for name in expected.get("tools", []):
        if name not in names:
            failures.append("missing_tool:" + name)
    for tool in results:
        data = tool.get("data") or {}
        if data.get("lookupStatus") == "unavailable":
            failures.append("lookup_unavailable:" + str(tool.get("name")))
        if tool.get("name") == "vehicles.search":
            # Check immutable hard constraints on the actual cards as well as state.
            for card in data.get("items", []):
                if filters.get("seatsMin") and (card.get("seatCount") or 0) < filters["seatsMin"]:
                    failures.append("card_below_minimum_seats")
                if card.get("vehicleType") != "Car":
                    failures.append("wrong_vehicle_domain")
    return sorted(set(failures))


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def summarize(rows):
    turns = [turn for row in rows for turn in row["turns"]]
    accepted = [turn for turn in turns if not turn["checks"]]
    # Social replies are a separate class; including them would flatter search latency.
    substantive = [turn["measurement"]["totalMs"] / 1000 for row in rows if row["group"] != "social"
                   for turn in row["turns"] if not turn["checks"]]
    failures = Counter(check for turn in turns for check in turn["checks"])
    stages = defaultdict(list)
    for turn in turns:
        for stage in turn["measurement"].get("httpStages", []):
            if stage["path"].startswith(("/assistant/", "/ai/")):
                stages[stage["path"]].append(stage["ms"] / 1000)
    return {"plannedTurns": len(turns), "qualityPassed": len(accepted),
            "qualityAndSpeedPassed": sum(not turn["checks"] and turn["withinTarget"] for turn in turns),
            "failedChecks": dict(failures), "acceptedNonSocialSamples": len(substantive),
            "medianSeconds": statistics.median(substantive) if substantive else None,
            "p95Seconds": percentile(substantive, .95),
            "stages": {key: {"samples": len(values), "medianSeconds": statistics.median(values),
                             "p95Seconds": percentile(values, .95)} for key, values in stages.items()}}


def save(rows, output, args):
    summary = summarize(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"run": {"repeat": args.repeat, "targetSeconds": args.target,
        "paceSeconds": args.pace, "createdAt": datetime.now().astimezone().isoformat(),
        "scope": "live AI/catalog; in-memory conversation; excludes production queue, Mongo/Redis, phone network/rendering"},
        "summary": summary, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Diverse live chatbot benchmark", "", "Synthetic dialogue, live configured AI and catalog; conversation writes stay in memory.",
        "Excludes production queue, Mongo/Redis and device-to-screen time. No model/config changes in the database.",
        "Automatic gates check observable contracts, not independent human semantic accuracy. Partial replies, errors and missing turns fail.",
        "", f"Quality gates: {summary['qualityPassed']}/{summary['plannedTurns']} turns. Quality + ≤{args.target:g}s: {summary['qualityAndSpeedPassed']}/{summary['plannedTurns']}.",
        f"Accepted non-social latency: n={summary['acceptedNonSocialSamples']}, median={summary['medianSeconds']}, nearest-rank p95={summary['p95Seconds']} seconds.",
        "Small samples and provider quota/network variation limit comparisons. Failed/clarification/empty-result cases remain visible below.",
        "", "| Scenario | Run | Turn | Seconds | Outcome | Gate failures |", "|---|---:|---:|---:|---|---|"]
    for row in rows:
        for number, turn in enumerate(row["turns"], 1):
            measurement = turn["measurement"]
            duration = measurement.get("totalMs")
            seconds = f"{duration / 1000:.3f}" if isinstance(duration, (int, float)) else "—"
            lines.append(f"| {row['id']} | {row['repeat']} | {number} | {seconds} | {measurement.get('outcome') or measurement.get('status')} | {', '.join(turn['checks']) or 'PASS'} |")
    lines += ["", "| HTTP stage (all results, including errors) | Samples | Median s | p95 s |", "|---|---:|---:|---:|"]
    for stage, stats in summary["stages"].items():
        lines.append(f"| {stage} | {stats['samples']} | {stats['medianSeconds']:.3f} | {stats['p95Seconds']:.3f} |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


async def run(args):
    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))
    if args.cases:
        unknown = set(args.cases) - {case["id"] for case in cases}
        if unknown:
            raise ValueError("Unknown scenarios: " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case["id"] in args.cases]
    rows = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(100, connect=5)) as client:
        for repeat in range(1, args.repeat + 1):
            for case in cases:
                data, request_error = {}, None
                try:
                    response = await client.post(args.base_url.rstrip("/") + "/probe/run", json={"messages": case["messages"]})
                    response.raise_for_status()
                    data = response.json()
                except (httpx.HTTPError, ValueError) as error:
                    request_error = type(error).__name__
                actual = data.get("measurements", [])
                turns = []
                for number, expectation in enumerate(case["checks"]):
                    measurement = actual[number] if number < len(actual) else {"status": "missing", "error": request_error or "missing_turn"}
                    checks = assess(measurement, expectation)
                    if request_error:
                        checks.append("request:" + request_error)
                    turns.append({"measurement": measurement, "checks": checks,
                                  "withinTarget": isinstance(measurement.get("totalMs"), (int, float)) and measurement["totalMs"] <= args.target * 1000})
                rows.append({"id": case["id"], "group": case["group"], "repeat": repeat, "turns": turns})
                save(rows, Path(args.output), args)
                print(json.dumps({"case": case["id"], "repeat": repeat, "turns": [{"ms": turn["measurement"].get("totalMs"), "checks": turn["checks"]} for turn in turns]}, ensure_ascii=False), flush=True)
                if args.pace:
                    await asyncio.sleep(args.pace)
    print(json.dumps(summarize(rows), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--pace", type=float, default=4)
    parser.add_argument("--target", type=float, default=8)
    parser.add_argument("--base-url", default="http://127.0.0.1:5171")
    parser.add_argument("--output", default=str(ROOT / "artifacts/chatbot-diverse-live.json"))
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    if args.repeat < 1 or args.pace < 0 or args.target <= 0:
        parser.error("repeat/target must be positive and pace cannot be negative")
    asyncio.run(run(args))
