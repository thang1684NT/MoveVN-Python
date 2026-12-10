r"""Small opt-in live semantic check; sends synthetic/public transcript text, never bookings.

Run from the Python repository with the BE runtime-config service available:
    .venv\Scripts\python.exe -X utf8 scripts/evaluate_assistant_semantic_booking.py --allow-live
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.assistant import PlanRequest
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.assistant_service import AssistantError, AssistantService


CASES = [
    ("original_clock_and_slash", "Tạo lịch đặt xe 8h 6/12 tới 8h 7/12", {},
     {"pickup_date": "2026-12-06", "return_date": "2026-12-07", "pickup_time": "08:00", "return_time": "08:00"}),
    ("hour_before_return_day", "Tôi muốn nhận xe 8 giờ ngày 6/12 và trả xe 8 giờ 7/12", {},
     {"pickup_date": "2026-12-06", "return_date": "2026-12-07", "pickup_time": "08:00", "return_time": "08:00"}),
    ("month_words", "Ngày 6 tháng 12 tới ngày 7/12/2026", {"pickupTime": "08:00", "returnTime": "08:00"},
     {"pickup_date": "2026-12-06", "return_date": "2026-12-07"}),
    ("correct_return_only", "Đổi ngày trả sang 9/12, giữ ngày nhận và giờ như cũ", {
        "pickupDate": "2026-12-06", "returnDate": "2026-12-07", "pickupTime": "08:00", "returnTime": "10:00"},
     {"return_date": "2026-12-09"}),
    ("short_pending_clock", "8h đi", {"pickupDate": "2026-12-06", "returnDate": "2026-12-07", "pickupTime": "08:00"},
     {"return_time": "08:00"}),
    ("independent_licence_question", "Xe này cần bằng gì?", {"pickupDate": "2026-12-06", "returnDate": "2026-12-07"}, {}),
]


async def evaluate(names=None):
    runtime = await AiRuntimeConfigService().get("vehicle_chatbot", use_cache=False)
    if not runtime:
        print("Không lấy được runtime-config. Khởi động BE và kiểm tra cấu hình kết nối trước.")
        return 2
    service = AssistantService(runtime_config=runtime)
    results = []
    selected = [case for case in CASES if not names or case[0] in names]
    for name, text, known, expected in selected:
        request = PlanRequest(history=[{"role": "user", "content": text, "receivedAt": "2026-12-05T00:00:00Z"}], state={
            "focusVehicleId": 24, "selectedVehicle": {"id": 24, "name": "Lexus NX"}, "lastIntent": "BOOKING_REQUEST",
            "shownVehicles": [{"idx": 1, "id": 24, "name": "Lexus NX"}],
            "bookingProgress": {"vehicleId": 24, **known},
            "memory": {"pendingQuestion": "Bạn muốn trả xe lúc mấy giờ?" if name == "short_pending_clock" else None}})
        started = time.monotonic()
        try:
            plan = await service.plan(request)
            actual = {key: getattr(plan.rental_update, key).value for key in plan.rental_update.model_fields_set
                      if getattr(plan.rental_update, key) is not None} if plan.rental_update else {}
            lookup = any(tool.name == "vehicles.detail" and tool.arguments.get("id") == 24 for tool in plan.tools)
            passed = actual == expected and lookup
            results.append({"case": name, "passed": passed, "actual": actual, "expected": expected,
                            "intent": plan.intent, "tools": [tool.name for tool in plan.tools]})
        except AssistantError as error:
            results.append({"case": name, "passed": False, "error": error.code})
        results[-1]["elapsed_ms"] = round((time.monotonic() - started) * 1000)
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        # Avoid bursting requests at a low free-tier RPM quota.
        if name != selected[-1][0]:
            await asyncio.sleep(3)
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-live", action="store_true", help="Permit model API calls using existing runtime configuration")
    parser.add_argument("--case", action="append", choices=[case[0] for case in CASES], help="Run selected cases only")
    arguments = parser.parse_args()
    if not arguments.allow_live:
        parser.error("Use --allow-live to authorize live model calls; this script never creates a booking.")
    raise SystemExit(asyncio.run(evaluate(arguments.case)))
