"""Semantic understanding only. No catalog facts or booking mutations are generated."""
import json
from datetime import datetime, timedelta, timezone

from app.schemas.rental_nlu import Understanding, UnderstandingProposal, UnderstandingRequest
from app.services.assistant_service import AssistantError, AssistantService
from app.services.rental_semantics import RENTAL_SEMANTICS
from app.services.assistant_context import compact, dialogue

NLU_PROMPT = RENTAL_SEMANTICS + """
Return ONLY a JSON object matching the supplied response schema, using snake_case.
intent and action represent the primary request; extract all constraints from every
request and include all relevant topics in search_query for combined policy questions.
This INTERNAL response is a sparse proposal. Return context_updates containing ONLY
changed fields; do NOT emit entities. The server derives full entities by merging
the supplied state and this patch. Omission preserves a slot; explicit null clears
it only at the customer's request.
Extract EVERY explicit customer constraint into its structured entity and changed
patch field, even for a short browsing question. A named make/model belongs in
car_name as the complete catalog name; brand/model may supplement it. search_query
does not replace structured slots. Do not return an empty patch when the customer
has supplied a new name, date, seat requirement, budget or location.
Pattern in either language: "Có [vehicle name] không?" / "Do you have [vehicle name]?"
is browsing with context_updates.car_name="[vehicle name]". Leaving the name only
in search_query loses the next turn's constraint.
For CAR_INFORMATION, use GET_CAR_DETAILS with the trusted focus/shown car ID;
knowledge search cannot establish a car's transmission or other specifications.
With a selected car, 'Xe này cần bằng gì?' asks for that car's configured required
licence: GET_CAR_DETAILS, not SEARCH_POLICY. General rental-document questions use policy.
Include customer_name/phone_number only when the customer actually supplies them.
Never put system facts into entities. car_id may only come from state, focus_car_id
or shown_cars. A named car with no known ID is a search, not an invented reference.
Use null for unknown fields; use [] for missing_required_information when browsing
needs no more input. Leave unknown start_time/end_time null. Dates are YYYY-MM-DD,
times HH:mm, prices integer VND. confidence is a number from 0 to 1.
State/history must not be discarded when only one requirement changes.
For a delivery request, extract delivery_address / return_delivery_address as full
address text and delivery_requested=true. Extract promo_code when supplied. These
are sparse, evidenced proposals; the customer selects coordinates through the address
card. Never invent coordinates or fees. A short confirmation continues the existing
booking; do not erase known dates, addresses or a promotion code.
An unconfirmed rental proposal is NOT an existing booking. When no booking_id is
known and the customer supplies/changes delivery details, dates or times for the
selected trip, use intent=CREATE_BOOKING and action=CREATE_BOOKING. This only
prepares a draft for review; it does not submit an order. Use the same action for
continuing after location confirmation. Do not ask for a booking_id in this flow.
UPDATE_BOOKING is only for a customer's explicit change to an already-created order.
car_type is a stated body style (SUV, Sedan, Hatchback, MPV/Minivan, etc.), not
the fixed vehicle domain Car. Do not infer a body style from a soft preference.
For qualitative vehicle preferences (spacious, comfortable, economical, luggage
room), action=SEARCH_CARS. Preserve the preference in search_query and the changed
special_request slot with user-provided evidence; keep all existing structured
slots. Do not infer an exact seat_count from 'spacious'. A preference alone is
not SEARCH_POLICY/SEARCH_KNOWLEDGE and does not require clarification to browse.
If a date edit is ambiguous, do not change either date; ask one short question.
Missing information means absent necessary entities; ambiguous dates already known
do not belong in missing_required_information. Use needs_clarification instead.
For 'my bookings' without an ID, route GET_BOOKING to the customer's booking list;
do not require an ID for listing. A specific modification/cancellation does need one.
For an existing booking's current status, payment or next step, use intent BOOKING_STATUS
and action GET_BOOKING with the known booking_id. The real payment state is checked by tools.
Do not claim this routing response executed any action or looked up any facts.
Write clarification_question in replyLocale. For each explicit changed slot, provide
slot_evidence[slot] with origin=user_provided and evidence_text copied exactly from
the latest user message. Inferred or assumed values must be labelled accordingly;
never fabricate a quote span. Evidence does not authorize an action.
"""


class RentalNluService:
    def __init__(self, assistant=None):
        self.assistant = assistant or AssistantService()

    async def understand(self, request: UnderstandingRequest) -> Understanding:
        context = {
            "CURRENT_DATE": request.current_date or datetime.now(timezone(timedelta(hours=7))).date().isoformat(),
            "timezone": "Asia/Ho_Chi_Minh",
            "replyLocale": request.reply_locale,
            "state": request.state.model_dump(exclude_none=True),
            "shown_cars": [car.model_dump(exclude_none=True) for car in request.shown_cars],
            "focus_car_id": request.focus_car_id,
            "memory": compact(request.memory, preserve_lists=True),
            "history": dialogue(request.history, limit=21),
        }
        # Drop only old dialogue. Never truncate the latest message, active slots or
        # displayed order, which could change the meaning of a short reference.
        while len(json.dumps(context, ensure_ascii=False).encode("utf-8")) > 16000 and len(context["history"]) > 1:
            context["history"].pop(0)
            context["context_limited"] = True
        if len(json.dumps(context, ensure_ascii=False).encode("utf-8")) > 16000:
            raise AssistantError("AI_INPUT_TOO_LARGE")
        # _generate appends the response schema once. Duplicating it consumed the
        # provider's token-per-minute budget without adding any interpretation.
        proposal = await self.assistant._generate(NLU_PROMPT, context, UnderstandingProposal,
            validation_context={"request": request}, schema_repairs=1, budget_seconds=5.5, token_limit=1600)
        return proposal.understanding()
