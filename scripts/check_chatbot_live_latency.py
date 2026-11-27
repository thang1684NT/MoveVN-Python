"""Measure the C# live-AI probe; never confuse failed replies with successful latency.

Start tools/AssistantLatencyProbe and the Python API first. Conversation writes
stay in memory; AI runtime config, catalog and provider calls are live.
"""
import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time
from collections import Counter, defaultdict

import httpx

SCENARIOS = {
    "greeting": ["Xin chào"],
    "browse": ["Tìm xe ô tô"],
    "location": ["Tìm xe ô tô ở Đà Nẵng"],
    "constraints": ["Tìm xe 7 chỗ số tự động ở Đà Nẵng, ngân sách tối đa 1 triệu mỗi ngày"],
    "preference": ["Tôi muốn xe rộng rãi, thoải mái cho gia đình và nhiều hành lý"],
    "followup": ["Tìm xe ô tô ở Đà Nẵng", "Chỉ lấy xe 7 chỗ, giữ nguyên khu vực"],
    "dates": ["Tìm xe ở Đà Nẵng từ 08:00 ngày 10/12/2026 đến 08:00 ngày 12/12/2026"],
    "policy": ["Thuê xe cần giấy tờ gì?"],
    "dates_iso": ["Tìm xe ở Đà Nẵng, nhận lúc 08:00 ngày 2026-12-18 và trả lúc 08:00 ngày 2026-12-20"],
    "english": ["Find an automatic car with at least 7 seats in Da Nang"],
    "mixed": ["Tìm xe ô tô ở Đà Nẵng và cho tôi biết thuê xe cần giấy tờ gì?"],
}


def classification(measurement):
    if measurement["status"] != "completed":
        return "failed"
    if measurement.get("outcome") == "partial":
        return "partial"
    if (measurement.get("content") or "").startswith("Mình chưa tra cứu xong"):
        return "fallback"
    return "completed"


def check_quality(scenario, turn, measurement):
    """Validate observable contracts, never infer model quality from a 200 status."""
    errors = []
    if classification(measurement) != "completed":
        errors.append(classification(measurement))
    if not (measurement.get("content") or "").strip():
        errors.append("blank_reply")
    filters = measurement.get("filters") or {}
    expected = {}
    if scenario in ("location", "constraints", "followup", "dates_iso", "english", "mixed"):
        expected["province"] = "Da Nang"
    if scenario == "constraints":
        expected.update(seatsMin=7, transmission="Automatic", dailyPriceTo=1000000)
    if scenario == "followup" and turn == 2:
        expected["seatsMin"] = 7
    if scenario == "english":
        expected.update(seatsMin=7, transmission="Automatic")
        if measurement.get("replyLocale") != "en":
            errors.append("wrong_reply_locale")
    for key, value in expected.items():
        if filters.get(key) != value:
            errors.append("filter_not_retained:" + key)
    if scenario == "preference" and filters.get("seatsMin") is not None:
        errors.append("invented_seat_count")
    if scenario == "dates_iso":
        if not all(filters.get(key) for key in ("startAt", "endAt")):
            errors.append("explicit_dates_not_retained")
        elif not (str(filters["startAt"]).startswith("2026-12-18T01:00") and str(filters["endAt"]).startswith("2026-12-20T01:00")):
            errors.append("wrong_dates_or_timezone")
    if scenario == "dates" and measurement.get("outcome") == "answered" and not all(filters.get(key) for key in ("startAt", "endAt")):
        errors.append("missing_dates_without_clarification")
    if scenario in ("mixed", "policy") and measurement.get("outcome") == "answered":
        if not measurement.get("sources"):
            errors.append("policy_answer_not_sourced")
    return errors


def write_summary(rows, output):
    grouped = defaultdict(list)
    for row in rows:
        for turn, measurement in enumerate(row.get("measurements", []), 1):
            grouped[row["scenario"] + (f"/turn{turn}" if len(SCENARIOS[row["scenario"]]) > 1 else "")].append(measurement)
    lines = ["# Chatbot live latency", "",
        "Actual AssistantProcessor + NLU + search + final validation, with live configured AI and catalog.",
        "Conversation storage is in memory. Excludes production worker queue, conversation Mongo/Redis, client network and rendering.",
        "totalMs is per-turn processing; httpSeconds additionally includes scenario setup. Small samples, sequential runs; provider quotas vary.", "",
        "| Scenario | Seconds per run | Completed | Partial | Unfinished fallback | Failed |", "|---|---|---:|---:|---:|---:|"]
    all_measurements = []
    for name, measurements in grouped.items():
        counts = Counter(classification(m) for m in measurements)
        times = ", ".join(f"{m['totalMs']/1000:.3f}" for m in measurements)
        lines.append(f"| {name} | {times} | {counts['completed']} | {counts['partial']} | {counts['fallback']} | {counts['failed']} |")
        all_measurements.extend(measurements)
    lines += ["", "Completed is a transport/business status, not an independent accuracy score. Read replies, reasons and filters in the JSON.", ""]
    checked = [m for m in all_measurements if "qualityChecks" in m]
    eligible = [m for m in checked if not m["qualityChecks"]]
    target = [m for m in eligible if m.get("withinTarget")]
    if checked:
        lines += [f"Observable quality checks passed: {len(eligible)}/{len(checked)}. Quality checks and timing target both passed: {len(target)}/{len(checked)}.", ""]
    stages = defaultdict(list)
    for measurement in all_measurements:
        for stage in measurement.get("httpStages", []):
            if stage["path"].startswith(("/assistant", "/ai/")):
                stages[stage["path"]].append(stage["ms"] / 1000)
    lines += ["| HTTP stage (includes failures/fallbacks) | Count | Median seconds | Range seconds |", "|---|---:|---:|---:|"]
    for name, values in stages.items():
        lines.append(f"| {name} | {len(values)} | {statistics.median(values):.3f} | {min(values):.3f}–{max(values):.3f} |")
    report = Path(output).with_suffix(".md")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--baseline", action="store_true", help="Keep the redundant first planner call for comparison")
    parser.add_argument("--output", default="artifacts/chatbot-live-latency.json")
    parser.add_argument("--pause-between", type=float, default=0)
    parser.add_argument("--max-seconds", type=float, default=8)
    args = parser.parse_args()
    rows = []
    async with httpx.AsyncClient(timeout=100) as client:
        for repeat in range(args.repeat):
            for scenario in args.scenarios:
                started = time.perf_counter()
                try:
                    response = await client.post("http://127.0.0.1:5171/probe/run", json={
                        "messages": SCENARIOS[scenario], "reuseUnderstanding": not args.baseline})
                    response.raise_for_status()
                    data = response.json()
                    for turn, measurement in enumerate(data.get("measurements", []), 1):
                        measurement["qualityChecks"] = check_quality(scenario, turn, measurement)
                        measurement["withinTarget"] = measurement["totalMs"] <= args.max_seconds * 1000
                    row = {"scenario": scenario, "repeat": repeat + 1,
                           "httpSeconds": round(time.perf_counter() - started, 3), **data}
                except Exception as error:
                    row = {"scenario": scenario, "repeat": repeat + 1,
                           "httpSeconds": round(time.perf_counter() - started, 3), "error": type(error).__name__}
                rows.append(row)
                console_row = {key: value for key, value in row.items() if key != "measurements"}
                if "measurements" in row:
                    console_row["measurements"] = [{key: value for key, value in measurement.items()
                        if key not in {"toolResults", "sources", "httpStages"}} for measurement in row["measurements"]]
                print(json.dumps(console_row, ensure_ascii=False), flush=True)
                path = Path(args.output)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                if args.pause_between > 0:
                    await asyncio.sleep(args.pause_between)
    timings = [m["totalMs"] / 1000 for r in rows for m in r.get("measurements", [])
               if classification(m) == "completed"
               and r["scenario"] != "greeting"]
    print(json.dumps({"completedNonPartialNonGreetingTurns": len(timings), "medianSeconds": statistics.median(timings) if timings else None,
                      "minSeconds": min(timings) if timings else None, "maxSeconds": max(timings) if timings else None}))
    write_summary(rows, args.output)


if __name__ == "__main__":
    asyncio.run(main())
