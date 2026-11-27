"""Live semantic planner checks using synthetic inputs; no server or DB writes."""
import asyncio
import argparse
import json
import sys
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.schemas.assistant import PlanRequest
from app.services.assistant_service import AssistantService
from app.services.vehicle_filter_values import key

CASES = [
    ("electric_5", "gợi ý vài xe 5 chỗ chạy điện", {}, {"seatCount": "5", "fuelType": "Electric"}),
    ("shorthand", "xe 5c EV đi", {}, {"seatCount": "5", "fuelType": "Electric"}),
    ("gas_auto", "xe năm chỗ chạy xăng số tự động", {}, {"seatCount": "5", "fuelType": "Gasoline", "transmission": "Automatic"}),
    ("specific_cvt", "tìm xe 5 chỗ hộp số CVT", {}, {"seatCount": "5", "transmission": "CVT"}),
    ("body_style", "tôi muốn SUV chạy dầu", {}, {"bodyType": "SUV", "fuelType": "Diesel"}),
    ("phev", "gợi ý xe hybrid sạc điện", {}, {"fuelType": "Plug-in Hybrid"}),
    ("daily_budget", "xe dưới 700 nghìn mỗi ngày ở Đà Nẵng", {}, {"dailyPriceTo": 700000}),
    ("fuel_followup", "đổi sang xăng đi", {"type": "Car", "seatsMin": 5, "fuelType": "Electric", "dailyPriceTo": 900000, "province": "Thành phố Đà Nẵng"}, {"fuelType": "Gasoline", "seatCount": "5", "dailyPriceTo": 900000}),
    ("manual_followup", "số sàn đi, giữ ngân sách cũ", {"type": "Car", "transmission": "Automatic", "dailyPriceTo": 700000}, {"transmission": "Manual", "dailyPriceTo": 700000}),
    ("soft_preference", "êm ái hơn, đủ chỗ để hành lý nhé", {"type": "Car", "fuelType": "Electric"}, {"fuelType": "Electric"}),
    ("district", "tìm sedan tại Hải Châu, Đà Nẵng", {}, {"bodyType": "Sedan", "province": "Đà Nẵng", "district": "Hải Châu"}),
    ("dates", "tìm xe từ ngày 2026-12-03 đến 2026-12-05", {}, {"startDate": "2026-12-03", "endDate": "2026-12-05"}),
    ("sort", "gợi ý xe xăng giá rẻ nhất trước", {}, {"fuelType": "Gasoline", "sortBy": "price_asc"}),
]


def matches(field, actual, expected):
    if field in {"province", "district"}:
        return re.sub(r"^(thanh pho|tinh|quan|phuong|tp)\s+", "", key(actual or "")).replace(" ", "") == key(expected).replace(" ", "")
    if field in {"startDate", "endDate"} and actual:
        return datetime.fromisoformat(actual.replace("Z", "+00:00")).astimezone(timezone(timedelta(hours=7))).date().isoformat() == expected
    return actual == expected


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-stdin", action="store_true", help="Read config from an in-memory backend diagnostic pipe; never save it")
    parser.add_argument("--case", choices=[case[0] for case in CASES])
    args = parser.parse_args()
    runtime = json.load(sys.stdin) if args.runtime_stdin else None
    failures = 0
    for name, message, filters, expected in CASES:
        if args.case and args.case != name:
            continue
        history = []
        if filters:
            history = [
                {"role": "user", "content": "Tôi muốn tìm xe. Các điều kiện đã chọn: " + json.dumps(filters, ensure_ascii=False)},
                {"role": "assistant", "content": "Mình đã tìm được xe tham khảo theo các bộ lọc đã chọn."},
            ]
        request = PlanRequest(history=history + [{"role": "user", "content": message}],
            state={"activeFilters": filters}, replyLocale="vi")
        try:
            plan = await asyncio.wait_for(AssistantService(runtime_config=runtime).plan(request), timeout=30)
            tools = [tool for tool in plan.tools if tool.name == "vehicles.search"]
            assert tools, "missing vehicle search"
            assert plan.policy_query is None, "vehicle filters routed to policy"
            assert all(matches(field, tools[0].arguments.get(field), value) for field, value in expected.items()), "wrong or lost filter"
            if name == "soft_preference":
                assert "seatCount" not in tools[0].arguments, "invented count from a preference"
            print(json.dumps({"case": name, "status": "PASS"}), flush=True)
        except Exception as exc:
            failures += 1
            print(json.dumps({"case": name, "status": "FAIL", "type": type(exc).__name__,
                              "code": getattr(exc, "code", None),
                              "actual_filters": tools[0].arguments if isinstance(exc, AssertionError) and tools else None,
                              "check": str(exc) if isinstance(exc, AssertionError) else None}), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
