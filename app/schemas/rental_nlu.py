"""Snake-case wire contract for the self-drive rental understanding endpoint."""
from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from app.schemas.assistant import HistoryItem

Text = Annotated[str, Field(min_length=1, max_length=500)]
Money = Annotated[int, Field(ge=0, le=1_000_000_000)]
Identifier = Annotated[int, Field(gt=0)]


class NluModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class RentalEntities(NluModel):
    start_date: str | None = None
    end_date: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    rental_days: Annotated[int, Field(ge=1, le=3650)] | None = None
    car_id: Identifier | None = None
    car_name: Text | None = None
    brand: Text | None = None
    model: Text | None = None
    car_type: Text | None = None
    seat_count: Annotated[int, Field(ge=1, le=50)] | None = None
    transmission: Literal["automatic", "manual"] | None = None
    fuel_type: Text | None = None
    pickup_location: Text | None = None
    return_location: Text | None = None
    delivery_requested: bool | None = None
    budget: Money | None = None
    min_price: Money | None = None
    max_price: Money | None = None
    booking_id: Identifier | None = None
    customer_name: Text | None = None
    phone_number: Annotated[str, Field(min_length=3, max_length=30)] | None = None
    special_request: Annotated[str, Field(min_length=1, max_length=2000)] | None = None

    @field_validator("start_date", "end_date")
    @classmethod
    def valid_date(cls, value):
        if value is not None:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError("Date must be YYYY-MM-DD")
            date.fromisoformat(value)
        return value

    @field_validator("start_time", "end_time")
    @classmethod
    def valid_time(cls, value):
        if value is not None and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("Time must be HH:mm")
        return value


class ShownCar(NluModel):
    car_id: Identifier
    car_name: Text
    daily_price: Money | None = None


class UnderstandingRequest(NluModel):
    history: list[HistoryItem] = Field(min_length=1, max_length=81)
    current_date: str | None = None
    state: RentalEntities = Field(default_factory=RentalEntities)
    shown_cars: list[ShownCar] = Field(default_factory=list, max_length=20)
    focus_car_id: Identifier | None = None
    slot_evidence: dict[str, "SlotEvidence"] | None = None

    _date = field_validator("current_date")(RentalEntities.valid_date.__func__)

    @model_validator(mode="after")
    def latest_is_customer(self):
        if self.history[-1].role != "user":
            raise ValueError("Latest message must be from the customer")
        if len({car.car_id for car in self.shown_cars}) != len(self.shown_cars):
            raise ValueError("Shown cars must have unique IDs")
        return self


class SlotEvidence(NluModel):
    origin: Literal["user_explicit", "derived", "assumed", "legacy_unverified"]
    evidence_text: str | None = Field(default=None, max_length=500)
    dependencies: list[str] = Field(default_factory=list, max_length=5)


class Understanding(NluModel):
    intent: str = Field(min_length=1, max_length=80, pattern=r"^[A-Z][A-Z0-9_]*$")
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    entities: RentalEntities
    # Kept as a sparse dictionary so unset fields do not serialize as null resets.
    context_updates: dict[str, object]
    missing_required_information: list[str] = Field(max_length=26)
    action: Literal["SEARCH_CARS", "GET_CAR_DETAILS", "CHECK_AVAILABILITY", "CALCULATE_PRICE",
                    "CREATE_BOOKING", "GET_BOOKING", "UPDATE_BOOKING", "CANCEL_BOOKING",
                    "SEARCH_POLICY", "SEARCH_KNOWLEDGE", "ASK_CLARIFICATION", "NO_TOOL_REQUIRED"]
    search_query: str | None = Field(max_length=2000)
    needs_clarification: bool
    clarification_question: str | None = Field(max_length=300)
    slot_evidence: dict[str, SlotEvidence] | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def consistent_interpretation(self, info: ValidationInfo):
        patch = RentalEntities.model_validate(self.context_updates)
        self.context_updates = patch.model_dump(exclude_unset=True)
        known_fields = RentalEntities.model_fields
        if any(key not in known_fields for key in self.missing_required_information):
            raise ValueError("Unknown missing entity")
        if len(set(self.missing_required_information)) != len(self.missing_required_information):
            raise ValueError("Duplicate missing entity")
        if self.needs_clarification:
            if not self.clarification_question or not self.clarification_question.strip():
                raise ValueError("Clarification requires a short question")
        elif self.clarification_question is not None or self.action == "ASK_CLARIFICATION":
            raise ValueError("Inconsistent clarification")
        if self.action in {"SEARCH_POLICY", "SEARCH_KNOWLEDGE"} and not (self.search_query or "").strip():
            raise ValueError("Knowledge lookup requires a semantic query")
        if info.context is not None:
            request = info.context["request"]
            if self.context_updates.keys() & info.context.get("private_fields", set()):
                raise ValueError("Identity/contact slots are backend-owned")
            for key, evidence in (self.slot_evidence or {}).items():
                if key not in self.context_updates or key not in known_fields:
                    raise ValueError("Evidence must refer to a changed known slot")
                if any(dependency not in known_fields for dependency in evidence.dependencies):
                    raise ValueError("Evidence dependency must be a known slot")
                if evidence.origin == "user_explicit" and (not evidence.evidence_text or evidence.evidence_text not in request.history[-1].content):
                    raise ValueError("Explicit evidence must quote the latest customer message")
                if evidence.origin == "derived" and not evidence.dependencies:
                    raise ValueError("Derived evidence requires dependencies; backend must verify calculation")
                if evidence.origin == "assumed" and key in {"start_time", "end_time", "car_id", "booking_id"}:
                    raise ValueError("Critical booking identity/times cannot be assumed")
            merged = request.state.model_dump() | self.context_updates
            # Full entities must agree with the sparse patch. This catches accidental
            # resets and makes context_updates safe for the caller to persist.
            if self.entities.model_dump() != merged:
                raise ValueError("Entities must preserve state and apply only context_updates")
            if self.entities.car_id is not None:
                known_ids = {c.car_id for c in request.shown_cars} | {request.state.car_id, request.focus_car_id}
                if self.entities.car_id not in known_ids:
                    raise ValueError("Car reference must come from supplied catalog context")
        values = self.entities
        if values.start_date and values.end_date:
            if values.end_date < values.start_date:
                raise ValueError("Return date precedes pickup")
            if values.end_date == values.start_date and values.start_time and values.end_time and values.end_time <= values.start_time:
                raise ValueError("Return time precedes pickup")
        if values.min_price is not None and values.max_price is not None and values.min_price > values.max_price:
            raise ValueError("Minimum budget exceeds maximum")
        for key in self.missing_required_information:
            if getattr(values, key) is not None:
                raise ValueError("Do not ask again for a known entity")
        required = {
            "GET_CAR_DETAILS": ("car_id",),
            "CHECK_AVAILABILITY": ("start_date", "end_date"),
            "CALCULATE_PRICE": ("car_id", "start_date", "end_date"),
            "CREATE_BOOKING": ("car_id", "start_date", "end_date", "start_time", "end_time"),
            "UPDATE_BOOKING": ("booking_id",),
            "CANCEL_BOOKING": ("booking_id",),
        }.get(self.action, ())
        missing = [key for key in required if getattr(values, key) is None]
        if missing:
            self.action = "ASK_CLARIFICATION"
            self.needs_clarification = True
            self.missing_required_information = list(dict.fromkeys(self.missing_required_information + missing))
            if not self.clarification_question:
                self.clarification_question = {
                    "car_id": "Bạn muốn chọn chiếc xe nào ạ?",
                    "start_date": "Bạn muốn nhận xe ngày nào ạ?",
                    "end_date": "Bạn muốn trả xe ngày nào ạ?",
                    "start_time": "Bạn muốn nhận xe lúc mấy giờ ạ?",
                    "end_time": "Bạn muốn trả xe lúc mấy giờ ạ?",
                    "booking_id": "Bạn muốn xem hoặc thay đổi đơn đặt xe nào ạ?",
                }[missing[0]]
        return self
