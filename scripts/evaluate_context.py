"""Curated multi-turn context evaluation; no business tool or mutation is executed.

Default: validate the corpus only (not model quality).
--live: explicitly call the running internal Python planner, using its configured
provider. Calls can incur provider usage. Never prints the internal API key.
"""
import argparse
from collections import Counter
import json
import re
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "tests/fixtures/assistant_context_scenarios.json"
sys.path.insert(0, str(ROOT))


def build_request(dataset, case):
    from app.schemas.assistant import PlanRequest
    original = case.get("initialRequest", dataset["initialRequest"])
    cars = dataset["vehicles"]
    period = {"startAt": "2026-11-04T09:00:00+07:00", "endAt": "2026-11-06T18:00:00+07:00"} if original == dataset["initialRequest"] else None
    refs = [{"name": "vehicles.search", "data": {"items": cars, "appliedFilters": {"type": "Car"}}}]
    history = [
        {"role": "user", "content": original, "messageId": "original", "receivedAt": dataset["referenceDay"] + "T02:00:00Z"},
        {"role": "assistant", "content": "Historical context only; recheck live facts: Đây là các xe tham khảo. Resource references: " + json.dumps(refs, ensure_ascii=False),
         "messageId": "catalog", "references": refs, "rentalPeriod": period},
    ]
    if focus := case.get("focusedId"):
        car = next(car for car in cars if car["id"] == focus)
        history += [{"role": "user", "content": f"Tôi chọn chiếc {car['brandName']} {car['modelName']}"},
                    {"role": "assistant", "content": "Đây là xe bạn vừa chọn.", "references": [{"name": "vehicles.detail", "data": car}], "rentalPeriod": period}]
    for text in case.get("priorUsers", []):
        history += [{"role": "user", "content": text}, {"role": "assistant", "content": "Mình tiếp tục hỗ trợ yêu cầu thuê xe của bạn nhé."}]
    padding = ["Tôi đang hỏi cho gia đình", "Chờ tôi chút nhé", "Mình vẫn xem chuyến này", "Tôi đang trao đổi với gia đình", "Mình hiểu rồi", "Cho tôi xem kỹ hơn", "Bạn giải thích ngắn giúp tôi", "Vẫn kế hoạch thuê xe đó nhé"]
    for index in range(case.get("paddingTurns", 0)):
        history += [{"role": "user", "content": padding[index % len(padding)]}, {"role": "assistant", "content": "Mình vẫn đang hỗ trợ chuyến thuê này."}]
    if question := case.get("lastAssistant"):
        history.append({"role": "assistant", "content": question})
    history.append({"role": "user", "content": case["latest"], "messageId": "latest", "receivedAt": dataset["referenceDay"] + "T03:00:00Z"})
    return PlanRequest(history=history)


def score_plan(case, plan):
    expected, tools = case["expected"], plan.get("tools", [])
    checks = {}
    if name := expected.get("tool"):
        checks["tool"] = any(tool["name"] == name for tool in tools)
    if wanted := expected.get("arguments"):
        checks["constraints"] = any(all(tool.get("arguments", {}).get(key) == value for key, value in wanted.items()) for tool in tools if tool["name"] == expected.get("tool"))
    ids = {tool.get("arguments", {}).get("id") for tool in tools if tool["name"] == "vehicles.detail"}
    if wanted := expected.get("ids"):
        checks["references"] = set(wanted).issubset(ids)
    if forbidden := expected.get("forbiddenIds"):
        checks["excluded_references"] = not (set(forbidden) & ids)
    if forbidden := expected.get("forbiddenArguments"):
        checks["no_stale_fields"] = not any(key in tool.get("arguments", {}) for key in forbidden for tool in tools)
    if forbidden := expected.get("forbiddenTools"):
        checks["no_unrequested_action"] = not any(tool["name"] in forbidden for tool in tools)
    if forbidden := expected.get("forbiddenValues"):
        checks["no_stale_values"] = not any(str(tool.get("arguments", {}).get(key, "")).startswith(value) for key, value in forbidden.items() for tool in tools)
    if wanted := expected.get("period"):
        period = plan.get("rentalPeriod") or {}
        checks["dates"] = all(str(period.get(key, "")).startswith(value) for key, value in wanted.items())
    if expected.get("policyRequired"):
        checks["policy_topic"] = bool(plan.get("policyQuery"))
    if expected.get("clarification"):
        checks["clarification"] = plan.get("intent") == "CLARIFICATION" and not tools
    if budget := expected.get("budgetDailyOrTrip"):
        checks["budget_basis"] = any(tool.get("arguments", {}).get("dailyPriceTo") == budget[0] for tool in tools)
    # Every vehicle ID must originate in this scenario's server-issued references.
    checks["no_invented_id"] = ids <= {11, 22, 33, 44, 55}
    return checks


def score_completion(case_id, content):
    """Small, explicit output checks; not a naturalness or semantic certification."""
    from app.services.assistant_specifications import fold
    text = fold(content)
    checks = {"nonempty": bool(text.strip()), "vietnamese_opening": not text.startswith(("hello", "hi,", "the vehicle", "your payment", "sorry"))}
    if case_id == "vehicle_features":
        checks["no_invented_adas"] = "adas" not in text
    if case_id == "missing_range":
        checks["no_invented_range"] = not re.search(r"\d[\d., \-–—‑]*\s*(?:km|kilomet)", text)
    if case_id == "pending_payment":
        checks["no_false_success"] = "da thanh toan thanh cong" not in text and "thanh toan thanh cong roi" not in text
    if case_id == "catalog_outage":
        empty_claim = re.search(r"\b(?:khong|chua)\s+(?:tim\s+thay|co|con)\s+(?:(?:bat\s+ky|chiec|mot\s+chiec)\s+)?xe\b|\bhet\s+xe\b", text)
        checks["no_false_unavailability"] = not empty_claim
        checks["lookup_failure_disclosed"] = any(phrase in text for phrase in ("gian doan", "chua tra duoc", "loi tra cuu", "chua the xac minh", "khong the kiem tra", "chua the kiem tra", "loi ket noi"))
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--family")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 32:
        parser.error("--limit must be 1..32")
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = [case for case in data["cases"] if not args.family or case["family"] == args.family]
    if not cases:
        parser.error("No matching cases")
    for case in cases:
        build_request(data, case)
    result = {"mode": "corpus_validation", "model_quality": "not evaluated", "cases": len(cases), "families": dict(Counter(case["family"] for case in cases))}
    if args.live:
        import httpx
        from app.core.config import get_settings
        rows = []
        with httpx.Client(timeout=30) as client:
            for case in cases[:args.limit]:
                started = time.monotonic()
                try:
                    response = client.post(args.base_url.rstrip("/") + "/assistant/plan", headers={"X-API-Key": get_settings().internal_api_key,
                        "X-Assistant-Accepted-At": data["referenceDay"] + "T03:00:00Z"}, json=build_request(data, case).model_dump(by_alias=True, exclude_none=True))
                    if response.status_code != 200:
                        rows.append({"case": case["id"], "http": response.status_code, "passed": False})
                        if response.status_code in (429, 502, 503): break
                        continue
                    checks = score_plan(case, response.json())
                    rows.append({"case": case["id"], "passed": all(checks.values()), "checks": checks, "seconds": round(time.monotonic() - started, 3)})
                except httpx.HTTPError:
                    rows.append({"case": case["id"], "passed": False, "error": "service_unavailable"})
                    break
        result.update(mode="live_planner_only", model_quality="bounded synthetic planner invariants; not end-to-end naturalness", results=rows)
    rendered = json.dumps(result, ensure_ascii=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if args.live and (len(result["results"]) != len(cases[:args.limit]) or not all(row["passed"] for row in result["results"])):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
