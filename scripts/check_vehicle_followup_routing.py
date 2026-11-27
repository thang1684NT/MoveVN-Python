"""Live planner regression: no login, server startup or conversation/database writes.

Uses synthetic dialogue with the active Admin vehicle_chatbot provider. This
checks routing, not whether returned vehicles satisfy a preference.
"""
import asyncio
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.schemas.assistant import PlanRequest
from app.services.assistant_service import AssistantService

CASES = Path(__file__).resolve().parents[1] / "tests/fixtures/vehicle_followup_routing.json"


def request_for(case):
    filters = {"type": "Car", **case["keep"]}
    initial = "tôi muốn thuê xe"
    if case["keep"]:
        initial += ". Các điều kiện đã chọn: " + json.dumps(case["keep"], ensure_ascii=False)
    references = [{"name": "vehicles.search", "data": {"items": [
        {"id": 101, "brandName": "Peugeot", "modelName": "5008"},
        {"id": 102, "brandName": "Honda", "modelName": "City"}], "appliedFilters": filters}}]
    return PlanRequest(history=[
        {"role": "user", "content": initial},
        {"role": "assistant", "content": "Mình tìm được xe để bạn tham khảo. Giá tham khảo; cần ngày nhận và trả để kiểm tra lịch trống.", "references": references},
        {"role": "user", "content": case["message"]}],
        state={"activeFilters": filters, "shownVehicles": [
            {"index": 1, "id": 101, "name": "Peugeot 5008"},
            {"index": 2, "id": 102, "name": "Honda City"}]}, replyLocale="vi")


def check_plan(case, plan):
    searches = [tool for tool in plan.tools if tool.name == "vehicles.search"]
    assert bool(searches) == case["search"], "wrong catalog routing"
    assert bool(plan.policy_query) == case["policy"], "wrong policy routing"
    if searches:
        arguments = searches[0].arguments
        assert "seatCount" not in arguments, "invented seat count from a soft preference"
        assert all(arguments.get(key) == value for key, value in case["keep"].items()), "dropped existing filter"
        assert not arguments.get("keyword"), "soft preference must go to semantic search, not a literal keyword filter"


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="Run only one named fixture")
    parser.add_argument("--runtime-stdin", action="store_true", help="Read runtime config directly from a diagnostic pipe, never save it")
    args = parser.parse_args()
    runtime = json.load(sys.stdin) if args.runtime_stdin else None
    failed = 0
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        if args.case and case["name"] != args.case:
            continue
        try:
            plan = await asyncio.wait_for(AssistantService(runtime_config=runtime).plan(request_for(case)), timeout=30)
            check_plan(case, plan)
            print(json.dumps({"case": case["name"], "status": "PASS", "tools": [t.name for t in plan.tools],
                              "policy": bool(plan.policy_query)}, ensure_ascii=True), flush=True)
        except Exception as exc:
            failed += 1
            print(json.dumps({"case": case["name"], "status": "FAIL", "error_type": type(exc).__name__,
                              "code": getattr(exc, "code", None),
                              "check": str(exc) if isinstance(exc, AssertionError) else None}), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
