"""Semantic understanding only. No catalog facts or booking mutations are generated."""
import json
from datetime import datetime, timedelta, timezone

from app.schemas.rental_nlu import Understanding, UnderstandingRequest
from app.services.assistant_service import AssistantError, AssistantService
from app.services.rental_semantics import RENTAL_SEMANTICS

NLU_PROMPT = RENTAL_SEMANTICS + """
Return ONLY a JSON object matching the supplied response schema, using snake_case.
intent and action represent the primary request; extract all constraints from every
request and include all relevant topics in search_query for combined policy questions.
entities is the FULL effective state. context_updates contains ONLY changed fields;
omitting a field preserves it, explicit null clears a field at the customer's request.
Include customer_name/phone_number only when the customer actually supplies them.
Never put system facts into entities. car_id may only come from state, focus_car_id
or shown_cars. A named car with no known ID is a search, not an invented reference.
Use null for unknown fields; use [] for missing_required_information when browsing
needs no more input. Leave unknown start_time/end_time null. Dates are YYYY-MM-DD,
times HH:mm, prices integer VND. confidence is a number from 0 to 1.
State/history must not be discarded when only one requirement changes.
If a date edit is ambiguous, do not change either date; ask one short question.
Missing information means absent necessary entities; ambiguous dates already known
do not belong in missing_required_information. Use needs_clarification instead.
For 'my bookings' without an ID, route GET_BOOKING to the customer's booking list;
do not require an ID for listing. A specific modification/cancellation does need one.
Do not claim this routing response executed any action or looked up any facts.
"""


class RentalNluService:
    def __init__(self, assistant=None):
        self.assistant = assistant or AssistantService()

    async def understand(self, request: UnderstandingRequest) -> Understanding:
        context = {
            "CURRENT_DATE": request.current_date or datetime.now(timezone(timedelta(hours=7))).date().isoformat(),
            "timezone": "Asia/Ho_Chi_Minh",
            "state": request.state.model_dump(),
            "shown_cars": [car.model_dump() for car in request.shown_cars],
            "focus_car_id": request.focus_car_id,
            "history": [item.model_dump() for item in request.history],
        }
        # Drop only old dialogue. Never truncate the latest message, active slots or
        # displayed order, which could change the meaning of a short reference.
        while len(json.dumps(context, ensure_ascii=False).encode("utf-8")) > 16000 and len(context["history"]) > 1:
            context["history"].pop(0)
            context["context_limited"] = True
        if len(json.dumps(context, ensure_ascii=False).encode("utf-8")) > 16000:
            raise AssistantError("AI_INPUT_TOO_LARGE")
        prompt = NLU_PROMPT + "\nResponse schema:\n" + json.dumps(Understanding.model_json_schema(), ensure_ascii=False)
        return await self.assistant._generate(prompt, context, Understanding, validation_context={"request": request})
