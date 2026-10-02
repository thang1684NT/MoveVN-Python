"""Live semantic evaluation using the Admin-configured model. No business tools run.

Run from MoveVN-Python: python scripts/evaluate_nlu.py [--limit 5]
Only synthetic cases are sent. Output contains case IDs and metrics, never credentials.
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.rental_nlu import UnderstandingRequest
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.assistant_service import AssistantError, AssistantService
from app.services.rental_nlu_service import RentalNluService


def case(name, message, expected, **context):
    return name, UnderstandingRequest.model_validate({"current_date": "2026-09-30",
        "history": [{"role": "user", "content": message}], **context}), expected


DATES = {"start_date": "2026-10-06", "end_date": "2026-10-08"}
CARS = [{"car_id": 11, "car_name": "Toyota Vios", "daily_price": 700000},
        {"car_id": 22, "car_name": "Mazda 3", "daily_price": 900000}]
CASES = [
    case("tomorrow_partial", "mai còn xe ko", {"entities.start_date": "2026-10-01", "entities.end_date": None}),
    case("bare_range", "6-8/10", {"entities.start_date": "2026-10-06", "entities.end_date": "2026-10-08"}),
    case("spoken_range", "6 tới 8 tháng 10 có xe k", {"entities.start_date": "2026-10-06", "entities.end_date": "2026-10-08"}),
    case("full_range", "6/10 tới 8/10 có xe k", {"entities.start_date": "2026-10-06", "entities.end_date": "2026-10-08"}),
    case("browse_model", "có Mazda 3 ko", {"action": "SEARCH_CARS", "needs_clarification": False, "entities.car_id": None}),
    case("seat_edit", "7 chỗ thì sao", {"entities.seat_count": 7, "entities.start_date": "2026-10-06",
        "entities.end_date": "2026-10-08", "entities.transmission": "automatic"}, state=DATES | {"seat_count": 5, "transmission": "automatic"}),
    case("ambiguous_edit", "đổi ngày 8", {"needs_clarification": True, "entities.start_date": "2026-10-06", "entities.end_date": "2026-10-09"},
        state={"start_date": "2026-10-06", "end_date": "2026-10-09"}),
    case("extend_return", "thuê thêm 1 ngày thì sao", {"entities.start_date": "2026-10-06", "entities.end_date": "2026-10-09"}, state=DATES),
    case("ordinal", "chiếc thứ hai số tự động à", {"entities.car_id": 22, "action": "GET_CAR_DETAILS"}, shown_cars=CARS),
    case("focused_price", "con lúc nãy bao nhiêu", {"entities.car_id": 22}, shown_cars=CARS, focus_car_id=22),
    case("cheapest_reference", "cho xem con rẻ nhất", {"entities.car_id": 11}, shown_cars=CARS),
    case("money_k", "5 chỗ dưới 700k/ngày", {"entities.seat_count": 5, "entities.max_price": 700000}),
    case("money_tr", "7c dưới 1tr/ngày", {"entities.seat_count": 7, "entities.max_price": 1000000}),
    case("money_tr2", "xe at dưới 1tr2/ngày", {"entities.transmission": "automatic", "entities.max_price": 1200000}),
    case("money_slang", "xe mt dưới 1 củ/ngày", {"entities.transmission": "manual", "entities.max_price": 1000000}),
    case("combined", "6-8/10 có mazda 3 số tự động dưới 1tr/ngày không", {"entities.start_date": "2026-10-06",
        "entities.end_date": "2026-10-08", "entities.transmission": "automatic", "entities.max_price": 1000000}),
    case("documents", "thuê xe cần mang gì", {"intent": "DOCUMENT_REQUIREMENTS", "action": "SEARCH_POLICY"}),
    case("deposit", "cọc nhiêu", {"intent": "DEPOSIT_INFORMATION", "action": "SEARCH_POLICY"}),
    case("license", "bằng b2 được không", {"intent": "DRIVER_LICENSE_REQUIREMENTS", "action": "SEARCH_POLICY"}),
    case("delivery", "có giao xe tận nơi k", {"intent": "DELIVERY_INFORMATION", "action": "SEARCH_POLICY"}),
    case("pickup", "lấy xe ở đâu", {"intent": "PICKUP_INFORMATION"}),
    case("missing_booking", "tôi muốn đặt xe", {"needs_clarification": True, "action": "ASK_CLARIFICATION"}),
    case("month_from_state", "thuê từ 6 tới 8", {"entities.start_date": "2026-10-06", "entities.end_date": "2026-10-08"}, state=DATES),
    case("year_rollover", "2/1 đến 4/1 còn xe ko", {"entities.start_date": "2027-01-02", "entities.end_date": "2027-01-04"}),
]


async def main(limit=0):
    config = await AiRuntimeConfigService().get("vehicle_chatbot", use_cache=False)
    if not config:
        print("BLOCKED: Admin vehicle_chatbot runtime configuration is unavailable.")
        return 2
    nlu = RentalNluService(AssistantService(runtime_config=config))
    cases = CASES[:limit] if limit else CASES
    passed = 0
    for name, request, expected in cases:
        try:
            result = (await nlu.understand(request)).model_dump()
            failures = []
            for path, value in expected.items():
                actual = result
                for key in path.split("."):
                    actual = actual[key]
                if actual != value:
                    failures.append(path)
            if failures:
                print(f"FAIL {name}: {', '.join(failures)}")
            else:
                passed += 1
                print(f"PASS {name}")
        except AssistantError as exc:
            print(f"FAIL {name}: {exc.code}")
        print("", end="", flush=True)
    print(f"Semantic evaluation: {passed}/{len(cases)} passed")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.limit)))
