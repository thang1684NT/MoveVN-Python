"""Semantic understanding only. No catalog facts or booking mutations are generated."""
import json
from datetime import datetime, timedelta, timezone

from app.schemas.rental_nlu import Understanding, UnderstandingRequest
from app.services.assistant_service import AssistantError, AssistantService
from app.services.rental_semantics import RENTAL_SEMANTICS
from app.services.assistant_budget import within_budget, vietnam_reference_date
from app.services.assistant_privacy import redact_context
from app.services.assistant_context import history_views, last_assistant_turn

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
For changed fields, optionally include slot_evidence with origin user_explicit,
derived or assumed; evidence_text must quote the latest customer message exactly.
Derived values list their dependency field names. Never claim user confirmation,
invent booking hours, or update customer_name/phone_number (backend-owned).
"""


class RentalNluService:
    def __init__(self, assistant=None):
        self.assistant = assistant or AssistantService()

    @within_budget(22)
    async def understand(self, request: UnderstandingRequest) -> Understanding:
        # Identity/contact values are owned by the backend, not extracted by a provider.
        private = {key: getattr(request.state, key) for key in ("customer_name", "phone_number")}
        safe_state = request.state.model_copy(update={key: None for key in private})
        validation_request = request.model_copy(update={"state": safe_state})
        history, references = history_views(request.history)
        context = {
            "CURRENT_DATE": request.current_date or vietnam_reference_date(),
            "timezone": "Asia/Ho_Chi_Minh",
            "state": safe_state.model_dump(),
            "shown_cars": [car.model_dump() for car in request.shown_cars],
            "focus_car_id": request.focus_car_id,
            "history": history,
        }
        if last := last_assistant_turn(history):
            context["lastAssistantTurn"] = last
        if references:
            context["historicalReferences"] = references
        # Drop only old dialogue. Never truncate the latest message, active slots or
        # displayed order, which could change the meaning of a short reference.
        AssistantService._fit_context(context, budget_override=16000)
        prompt = NLU_PROMPT + "\nResponse schema:\n" + json.dumps(Understanding.model_json_schema(), ensure_ascii=False)
        result = await self.assistant._generate(prompt, redact_context(context), Understanding,
            validation_context={"request": validation_request, "private_fields": set(private)})
        result.entities = result.entities.model_copy(update=private)
        return result
