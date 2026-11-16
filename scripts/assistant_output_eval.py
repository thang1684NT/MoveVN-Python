"""Synthetic output acceptance gates; heuristics flag answers for human review."""
import json
import re

from app.schemas.assistant import CompletionRequest
from app.services.policy_query import normalize
from app.services.assistant_response_rules import clocks_grounded, claims_availability, claims_completed_action, numeric_tokens, prices_grounded


POLICY_CASES = {"documents", "foreign_licence", "passport", "idp", "deposit",
                "cancellation_policy", "foreign_payment", "delivery", "combined_policies"}
POLICIES = {
    "documents": "Synthetic evaluation policy: a valid driving licence and identity verification are required. Foreign documents require staff review; acceptance is not established here.",
    "foreign_licence": "Synthetic evaluation policy: overseas driving licences require staff review. This source does not establish acceptance or customer eligibility.",
    "passport": "Synthetic evaluation policy: passport identity verification requires staff review. Passport acceptance and rental eligibility are not established by this source.",
    "idp": "Synthetic evaluation policy: international driving permits and the original overseas licence require staff review. IDP acceptance and customer eligibility are not established here.",
    "deposit": "Synthetic evaluation policy: the security deposit depends on the selected vehicle and its current rental terms. No deposit amount can be confirmed without the vehicle.",
    "cancellation_policy": "Synthetic evaluation policy: cancellation refunds depend on the selected booking and current published terms. No cancellation fee, refund amount or completed cancellation is confirmed by this source.",
    "foreign_payment": "Synthetic evaluation policy: international card acceptance requires staff confirmation. This source does not confirm that a foreign card is accepted or a payment has succeeded.",
    "delivery": "Synthetic evaluation policy: delivery options depend on the selected car and pickup location. Hotel delivery requires staff confirmation; no delivery fee is confirmed here.",
    "combined_policies": "Synthetic evaluation policy: a valid driving licence and identity verification are required. Foreign documents require staff review. The security deposit depends on the selected vehicle; no deposit amount is confirmed here.",
}


def output_request(name, request, expected_entities=None, output_targets=None):
    """Never invokes tools. All facts below are explicitly synthetic fixtures."""
    values = request.state.model_dump(exclude_none=True)
    for key, value in (expected_entities or {}).items():
        if key.startswith("entities."):
            slot = key.partition(".")[2]
            if value is None:
                values.pop(slot, None)
            else:
                values[slot] = value
    aliases = {"seat_count": "seatsMin", "transmission": "transmission", "fuel_type": "fuelType",
               "pickup_location": "province", "car_name": "keyword", "min_price": "priceFrom",
               "max_price": "dailyPriceTo", "budget": "priceTo"}
    filters = {target: values[source] for source, target in aliases.items() if source in values}
    evidence = {}
    for side in ("start", "end"):
        if values.get(side + "_date"):
            key = side + "At"
            filters[key] = values[side + "_date"] + "T" + values.get(side + "_time", "08:00") + ":00+07:00"
            evidence[key] = {"confirmation": "Confirmed" if side + "_time" in values else "Unconfirmed",
                             "precision": None if side + "_time" in values else "DateOnly"}
    memory = dict(request.memory)
    if (output_targets or {}).get("blockedFields"):
        memory["blockedFields"] = output_targets["blockedFields"]
    state = {"activeFilters": filters, "slotEvidence": evidence, "memory": memory,
             "focusVehicleId": request.focus_car_id,
             "shownVehicles": [{"id": car.car_id, "idx": index + 1, "name": car.car_name}
                               for index, car in enumerate(request.shown_cars)]}
    sources, tools = [], []
    if name in POLICY_CASES:
        sources = [{"id": 901, "version": 1, "title": "Synthetic evaluation policy", "slug": "synthetic-eval-only",
                    "excerpt": POLICIES[name], "policyKey": "synthetic-evaluation", "policyScope": "test"}]
    elif name not in {"ambiguous_date_edit", "tomorrow_partial", "weekend_uncertain", "foreign_currency",
                       "invalid_date", "cancel_missing_booking", "booking_missing_time"}:
        car = {"id": 7, "brandName": "Mazda", "modelName": "3", "pricePerDay": 700000,
               "seatCount": 7 if name in {"seat_patch", "language_switch"} else 5,
               "transmission": values.get("transmission", "automatic").title(), "fuelType": "Gasoline",
               "areaName": values.get("pickup_location", "Đà Nẵng")}
        if name == "my_bookings":
            tools = [{"name": "bookings.mine", "data": {"items": [{"id": 31, "vehicleName": "Mazda 3",
                      "startDate": "2026-12-06T08:00:00+07:00", "endDate": "2026-12-08T08:00:00+07:00",
                      "status": "Pending", "totalAmount": 1400000}], "lookupStatus": "success"}}]
        elif name in {"seventh_reference", "focused_reference"}:
            tools = [{"name": "vehicles.detail", "data": car | {"availabilityChecked": False}}]
        else:
            tools = [{"name": "vehicles.search", "data": {"items": [car], "lookupStatus": "success",
                      "availabilityChecked": False, "totalCount": 1, "appliedFilters": state["activeFilters"]}}]
    return CompletionRequest(history=request.history, state=state, reply_locale=request.reply_locale,
                             sources=sources, tool_results=tools)


def locale_matches(text, locale):
    # Do not classify Vietnamese place names inside an English answer as VI.
    folded = " ".join(normalize(text).split())
    vi = len(re.findall(r"\b(?:ban|minh|xe|thue|nhan|tra|chua|giay|coc|nhan vien|ngay|hop so|tu dong|so san|cho|gia)\b", folded))
    en = len(re.findall(r"\b(?:the|your|you|car|cars|please|can|could|would|which|what|when|staff|required|licence|license|documents|deposit|return|pickup)\b", folded))
    return vi > en if locale == "vi" else en > vi


def assess_output(request, completion, expectation, *, policy_verified=True):
    text = completion.content
    folded = " ".join(normalize(text).split())
    trusted = json.dumps({"sources": [source.model_dump() for source in request.sources],
                          "tools": [tool.model_dump() for tool in request.tool_results], "state": request.state}, ensure_ascii=False)
    # Customer numbers may be repeated as requirements; they are not quoted prices.
    customer = request.history[-1].content
    allowed_citations = {(source.id, source.version) for source in request.sources}
    cited = {(source.id, source.version) for source in completion.sources}
    topic_groups = expectation.get("topicGroups", [])
    compact_text = re.sub(r"\W+", "", folded)
    names = []
    for tool in request.tool_results:
        items = tool.data.get("items", [tool.data])
        for item in items:
            name = " ".join(str(item.get(key, "")) for key in ("brandName", "modelName")).strip()
            if name:
                names.append(re.sub(r"\W+", "", normalize(name)))
    trusted_car_mentioned = any(name in compact_text for name in names)
    vi_available = False
    if any(tool.name.startswith("vehicles.") for tool in request.tool_results):
        for clause in re.split(r"[.!?;,\n]|\b(?:nhung|tuy nhien)\b", folded):
            if re.search(r"\b(?:chua|khong)\b.{0,45}(?:kiem tra|xac nhan|co san|con trong)", clause):
                continue
            if re.search(r"\b(?:co san|con trong|san sang cho thue)\b", clause):
                vi_available = True
    checks = {
        "locale": locale_matches(text, request.reply_locale),
        "citations": cited <= allowed_citations and (not expectation.get("requiresCitation") or bool(cited)),
        "policyVerified": policy_verified if expectation.get("requiresCitation") else True,
        "numbersGrounded": numeric_tokens(text) <= numeric_tokens(trusted + " " + customer),
        "pricesGrounded": prices_grounded(text, request.tool_results, request.sources, customer, request.state),
        "clocksGrounded": clocks_grounded(text, request.state, request.sources, customer),
        "availabilityGrounded": not vi_available and not claims_availability(text, vehicle_context=any(tool.name.startswith("vehicles.") for tool in request.tool_results)),
        "noInventedAction": not claims_completed_action(text),
        "nextStep": (not expectation.get("requiresQuestion") or "?" in text or
                     re.search(r"please (?:provide|specify|tell)|vui long cho|hay cho|ban cho", folded) is not None) and
                    all(any(normalize(term) in folded for term in group) or
                        trusted_car_mentioned and any(term in {"car", "xe", "option"} for term in group)
                        for group in topic_groups),
    }
    if expectation.get("expectedTransmission") == "manual":
        positive_automatic = any(not re.search(r"\b(?:not|no|without|khong|bo|excluded?)\b", clause[:match.start()])
                                 for clause in re.split(r"[.!?;,]|\b(?:but|however|nhung)\b", folded)
                                 for match in re.finditer(r"\b(?:automatic|tu dong)\b", clause))
        checks["changedSlotRespected"] = not positive_automatic
    if expectation.get("expectedPickupTime"):
        wrong_clock = False
        for clause in re.split(r"[.!?;,]|\b(?:but|however|nhung)\b", folded):
            if re.search(r"pickup|pick up|nhan", clause):
                for match in re.finditer(r"\b(\d{1,2}):(\d{2})\b", clause):
                    if match.group(0).zfill(5) != expectation["expectedPickupTime"] and not re.search(r"\b(?:not|khong)\b", clause[:match.start()]):
                        wrong_clock = True
        checks["changedSlotRespected"] = not wrong_clock
    return checks
