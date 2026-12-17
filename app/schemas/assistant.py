from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationInfo, field_validator, model_validator
import re
from datetime import datetime, timezone, timedelta
from unidecode import unidecode
from app.services.vehicle_filter_values import normalize_category, normalize_filters, category_mentions
from pydantic.alias_generators import to_camel


class AssistantModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid", strict=True)


class HistoryItem(AssistantModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=64000)
    message_id: str | None = Field(default=None, max_length=64)
    received_at: str | None = Field(default=None, max_length=64)
    references: list[dict[str, Any]] | dict[str, Any] | None = None
    rental_period: dict[str, Any] | None = None


class PlanRequest(AssistantModel):
    task_code: Literal["vehicle_chatbot"] = "vehicle_chatbot"
    history: list[HistoryItem] = Field(min_length=1, max_length=21)
    state: dict[str, Any] | None = None
    reply_locale: Literal["vi", "en"] = "vi"
    current_utc: str | None = Field(default=None, max_length=64)


SEARCH_ARGUMENTS = ("keyword", "type", "province", "district", "priceFrom", "priceTo", "dailyPriceTo",
                    "startDate", "endDate", "page", "seatCount", "transmission", "fuelType", "bodyType", "sortBy")


class ToolCall(AssistantModel):
    name: Literal["vehicles.search", "vehicles.detail", "vehicles.reviews", "promotions.list", "bookings.mine", "bookings.detail", "bookings.cancellationQuote"]
    arguments: dict[str, Any]

    @model_validator(mode="after")
    def allowed_arguments(self):
        allowed = {
            "vehicles.search": SEARCH_ARGUMENTS,
            "bookings.mine": {"page"},
            "promotions.list": set(),
        }.get(self.name, {"id"})
        if self.arguments.keys() - allowed:
            raise ValueError("Unsupported tool arguments")
        if self.name == "vehicles.search":
            for field, target in {"type": "vehicle_type", "fuelType": "fuel_type", "transmission": "transmission", "bodyType": "body_type"}.items():
                if self.arguments.get(field) is not None:
                    self.arguments[field] = normalize_category(self.arguments[field], target, expand_automatic=False)
            if self.arguments.get("seatCount") is not None:
                seats = normalize_filters({"seat_count": self.arguments["seatCount"]})
                self.arguments["seatCount"] = (">=" + str(seats["seats_min"])) if "seats_min" in seats else str(seats["seat_count"])
            for field in ("province", "district", "keyword"):
                if isinstance(self.arguments.get(field), str):
                    self.arguments[field] = self.arguments[field].strip()
            for field in ("priceFrom", "priceTo", "dailyPriceTo"):
                if self.arguments.get(field) is not None:
                    self.arguments[field] = normalize_filters({"price_max": self.arguments[field]})["price_max"]
            if self.arguments.get("priceFrom") is not None and self.arguments.get("priceTo") is not None and self.arguments["priceFrom"] > self.arguments["priceTo"]:
                raise ValueError("Minimum price exceeds maximum price")
            dates = {}
            for field in ("startDate", "endDate"):
                if self.arguments.get(field) is not None:
                    raw = self.arguments[field]
                    if not isinstance(raw, str):
                        raise ValueError("Search date must be ISO text")
                    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                    if len(raw) == 10:
                        parsed = parsed.replace(hour=8)  # browsing default, not a confirmed booking time
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone(timedelta(hours=7)))
                    dates[field] = parsed
                    self.arguments[field] = parsed.isoformat()
            if len(dates) == 2 and dates["endDate"] <= dates["startDate"]:
                raise ValueError("Return date must follow pickup date")
        return self


class RentalSlotUpdate(AssistantModel):
    value: str | None = Field(max_length=500)
    evidence: str = Field(min_length=1, max_length=2000)


class RentalUpdate(AssistantModel):
    # Sparse: omission retains a slot; an evidenced null explicitly clears it.
    pickup_date: RentalSlotUpdate | None = None
    return_date: RentalSlotUpdate | None = None
    pickup_time: RentalSlotUpdate | None = None
    return_time: RentalSlotUpdate | None = None
    pickup_mode: RentalSlotUpdate | None = None
    pickup_address: RentalSlotUpdate | None = None
    return_address: RentalSlotUpdate | None = None
    promo_code: RentalSlotUpdate | None = None

    @model_validator(mode="before")
    @classmethod
    def omit_empty_placeholders(cls, value):
        if not isinstance(value, dict):
            return value
        # Null without evidence cannot authorize a clear. Some JSON models emit
        # these optional placeholders alongside real, evidenced changes.
        names = {name for field, details in cls.model_fields.items() for name in (field, details.alias)}
        return {name: slot for name, slot in value.items() if not (name in names
            and isinstance(slot, dict) and set(slot) <= {"value", "evidence"}
            and "value" in slot and slot["value"] is None
            and isinstance(slot.get("evidence", ""), str) and not slot.get("evidence", "").strip())}

    @model_validator(mode="after")
    def normalized_slots(self):
        for name in self.model_fields_set:
            slot = getattr(self, name)
            if slot is None or slot.value is None:
                continue
            value = slot.value
            if name.endswith("_date"):
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    raise ValueError("Rental date must be YYYY-MM-DD")
                datetime.strptime(value, "%Y-%m-%d")
            elif name.endswith("_time"):
                if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
                    raise ValueError("Rental time must be HH:mm")
            elif name == "pickup_mode" and value not in {"self_pickup", "delivery"}:
                raise ValueError("Unsupported pickup mode")
            elif name == "promo_code" and len(value) > 50:
                raise ValueError("Promotion code is too long")
        return self


class Plan(AssistantModel):
    query: str = Field(min_length=1, max_length=2000)
    tools: list[ToolCall] = Field(max_length=3)
    policy_query: str | None = Field(default=None, min_length=1, max_length=2000)
    intent: str | None = Field(default=None, max_length=40, exclude_if=lambda value: value is None)
    rental_update: RentalUpdate | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def omitted_lookup_for_rental_patch(cls, value):
        if (isinstance(value, dict) and "tools" not in value
                and (value.get("rentalUpdate") or value.get("rental_update"))
                and not (value.get("policyQuery") or value.get("policy_query"))
                and value.get("intent") in (None, "CLARIFICATION", "BOOKING_REQUEST", "CREATE_BOOKING")):
            # Only the validated slot patch below may derive a read-only lookup
            # from trusted selection. A missing tools field alone remains invalid.
            return {**value, "tools": []}
        return value

    @model_validator(mode="after")
    def search_intent_has_catalog_lookup(self, info: ValidationInfo):
        request = (info.context or {}).get("request")
        if request is not None and self.rental_update and not self.tools and not self.policy_query and self.intent in (None, "CLARIFICATION", "BOOKING_REQUEST", "CREATE_BOOKING"):
            state = request.state or {}
            focus = (state.get("selectedVehicle") or {}).get("id") or state.get("focusVehicleId")
            changed = any(getattr(self.rental_update, name) is not None for name in self.rental_update.model_fields_set)
            if changed and not state.get("vehicleSelectionCleared") and isinstance(focus, int) and not isinstance(focus, bool) and focus > 0:
                # The model already understood the supplied slot. Continue the
                # active workflow from trusted state without parsing the text again.
                self.intent = "BOOKING_REQUEST"
                self.tools = [ToolCall(name="vehicles.detail", arguments={"id": focus})]
        if (info.context or {}).get("require_intent") and not self.intent:
            # A single read-only catalog lookup is unambiguous even when a draft
            # is open. Never infer booking intent or silently apply rental edits.
            if (len(self.tools) == 1 and self.tools[0].name == "vehicles.search"
                    and not self.policy_query and self.rental_update is None):
                self.intent = "VEHICLE_SEARCH"
            else:
                raise ValueError("Active rental plan requires an explicit intent, including BOOKING_REQUEST when continuing without slot changes")
        if self.intent == "VEHICLE_SEARCH" and not any(tool.name == "vehicles.search" for tool in self.tools):
            raise ValueError("Vehicle search intent requires vehicles.search, not policy-only retrieval")
        if self.intent in {"BOOKING_REQUEST", "CREATE_BOOKING"} and not any(tool.name in {"vehicles.detail", "vehicles.search"} for tool in self.tools):
            raise ValueError("Booking request requires a selected vehicle lookup or catalog search; use CLARIFICATION when no vehicle can be selected")
        if request is not None:
            if self.rental_update:
                latest = request.history[-1].content
                for name in self.rental_update.model_fields_set:
                    slot = getattr(self.rental_update, name)
                    if slot is not None and slot.evidence not in latest:
                        raise ValueError("Rental slot evidence must quote the latest customer message")
            filters = (request.state or {}).get("activeFilters") or {}
            for field, target in {"fuelType": "fuel_type", "transmission": "transmission", "bodyType": "body_type"}.items():
                explicit = category_mentions(request.history[-1].content, target)
                # Only reject a contradiction we can prove. Novel wording is a
                # semantic proposal, not an invalid response just because it is
                # absent from the alias vocabulary. Backend evidence handling
                # preserves confirmed constraints and can ask for clarification.
                if not explicit:
                    continue
                expected = ",".join(sorted(explicit))
                for tool in self.tools:
                    if tool.name != "vehicles.search":
                        continue
                    proposed = tool.arguments.get(field)
                    if explicit and proposed is None:
                        raise ValueError("Catalog filter disagrees with explicit evidence: " + field)
                    if proposed is not None:
                        wanted = set(normalize_category(expected, target).split(","))
                        actual = set(normalize_category(proposed, target).split(","))
                        if actual != wanted:
                            raise ValueError("Catalog filter disagrees with explicit evidence: " + field)
            user_text = unidecode(" ".join(item.content for item in request.history if item.role == "user")).lower()
            # Seats shown in car cards are facts, not customer requirements. Only
            # explicit user counts or existing structured filters justify a cap.
            spoken = {1: ("one", "mot"), 2: ("two", "hai"), 3: ("three", "ba"),
                      4: ("four", "bon"), 5: ("five", "nam"), 6: ("six", "sau"),
                      7: ("seven", "bay"), 8: ("eight", "tam"), 9: ("nine", "chin"),
                      10: ("ten", "muoi"), 11: ("eleven", "muoi mot"), 12: ("twelve", "muoi hai")}
            known = {str(filters[key]) for key in ("seatCount", "seatsMin", "seat_count") if filters.get(key) is not None}
            for tool in self.tools:
                count = tool.arguments.get("seatCount") if tool.name == "vehicles.search" else None
                if count is None or str(count) in known:
                    continue
                count_text = str(count).removeprefix(">=").strip()
                if count_text in known:
                    continue
                number = int(count_text) if count_text.isdigit() else -1
                tokens = [re.escape(count_text), *(re.escape(word) for word in spoken.get(number, ()))]
                pattern = r"(?<!\w)(?:" + "|".join(tokens) + r")\s*[- ]?\s*(?:cho|ghe|c|seats?|seaters?|nguoi|people|passengers?)(?!\w)"
                if not re.search(pattern, user_text):
                    raise ValueError("Unproven seat count: qualitative preferences do not specify a numeric seat requirement")
        return self

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query is blank")
        return value


class PolicyMetadata(AssistantModel):
    policy_key: str | None = Field(default=None, exclude_if=lambda value: value is None)
    policy_scope: str | None = Field(default=None, exclude_if=lambda value: value is None)
    effective_from_utc: str | None = Field(default=None, exclude_if=lambda value: value is None)
    effective_to_utc: str | None = Field(default=None, exclude_if=lambda value: value is None)
    supersedes_page_id: int | None = Field(default=None, exclude_if=lambda value: value is None)
    content_hash: str | None = Field(default=None, exclude_if=lambda value: value is None)
    chunk_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


class PolicyDocument(PolicyMetadata):
    id: int
    version: int
    title: str
    content: str


class RetrievalRequest(AssistantModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=6, ge=1, le=6)
    documents: list[PolicyDocument] = Field(default_factory=list)
    indexed: bool = False
    reply_locale: Literal["vi", "en"] = "vi"


class SourceReference(AssistantModel):
    id: int
    version: int


class RetrievalHit(SourceReference, PolicyMetadata):
    excerpt: str = Field(min_length=1, max_length=4000)


class Source(RetrievalHit):
    title: str
    slug: str
    content_type: str | None = Field(default=None, exclude_if=lambda value: value is None)
    retrieved_at: str | None = None


class ToolResult(AssistantModel):
    name: str
    data: dict[str, Any]


class CompletionRequest(PlanRequest):
    sources: list[Source] = Field(max_length=6)
    tool_results: list[ToolResult] = Field(max_length=3)


class Completion(AssistantModel):
    content: str = Field(min_length=1, max_length=8000)
    sources: list[SourceReference] = Field(max_length=6)
    suggest_handoff: bool
    _policy_verified: bool = PrivateAttr(default=False)
    _verification_digest: str | None = PrivateAttr(default=None)
    _safe_refusal: bool = PrivateAttr(default=False)
    _source_excerpt: bool = PrivateAttr(default=False)

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Content is blank")
        return value.strip()


class VerificationRequest(AssistantModel):
    question: str | None = Field(default=None, max_length=64000)
    content: str = Field(min_length=1, max_length=8000)
    sources: list[Source] = Field(max_length=6)
    tool_results: list[ToolResult] = Field(default_factory=list, max_length=3)
    reply_locale: Literal["vi", "en"] = "vi"


class Verification(AssistantModel):
    supported: bool
    reason_code: Literal["SUPPORTED", "UNSUPPORTED", "NO_EVIDENCE", "POLICY_CONFLICT"]

    @model_validator(mode="after")
    def consistent_verdict(self):
        if self.supported != (self.reason_code == "SUPPORTED"):
            raise ValueError("Verification verdict and reason must agree")
        return self


class AgentCall(AssistantModel):
    id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z][a-zA-Z.]+$")
    args: dict[str, Any]


class AgentToolSchema(AssistantModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(max_length=1500)
    parameters: dict[str, Any]


class ScratchEntry(AssistantModel):
    call_id: str
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]


class RepairFeedback(AssistantModel):
    reason_code: str = Field(min_length=1, max_length=100)
    rejected_keys: list[str] = Field(default_factory=list, max_length=500)
    instruction: str | None = Field(default=None, max_length=1000)


class StepRequest(AssistantModel):
    now: str = Field(max_length=40)
    user_role: Literal["Customer", "Provider", "Owner", "Staff", "Admin"]
    state: dict[str, Any]
    messages: list[HistoryItem] = Field(min_length=1, max_length=7)
    scratchpad: list[ScratchEntry] = Field(default_factory=list, max_length=30)
    tools: list[AgentToolSchema] = Field(max_length=30)
    iteration: int = Field(ge=1, le=6)
    force_final: bool = False
    grounding_keys: list[str] = Field(default_factory=list, max_length=500)
    reply_locale: Literal["vi", "en"] = "vi"
    repair_feedback: RepairFeedback | None = None


class AgentStep(AssistantModel):
    type: Literal["tool_calls", "final"]
    calls: list[AgentCall] = Field(default_factory=list, max_length=6)
    content: str | None = Field(default=None, max_length=8000)
    sources: list[SourceReference] = Field(default_factory=list, max_length=6)
    suggest_handoff: bool = False
    model: str | None = None
    tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def exclusive_shape(self):
        if self.type == "tool_calls":
            if not self.calls or self.content is not None or self.sources:
                raise ValueError("Tool step cannot contain a final answer")
            if len({c.id for c in self.calls}) != len(self.calls):
                raise ValueError("Duplicate call IDs")
        elif self.calls or not self.content or not self.content.strip():
            raise ValueError("Final requires nonblank content and no calls")
        return self
