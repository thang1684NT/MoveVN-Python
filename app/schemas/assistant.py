from typing import Annotated, Any, Literal
import math
import re
import unicodedata
from typing_extensions import TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel


class AssistantModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid", strict=True)


class HistoryItem(AssistantModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=64000)
    message_id: str | None = Field(default=None, max_length=80)
    received_at: str | None = Field(default=None, max_length=40)
    references: list[dict[str, Any]] | None = Field(default=None, max_length=12)
    rental_period: dict[str, str | None] | None = None


class PlanRequest(AssistantModel):
    task_code: Literal["vehicle_chatbot"] = "vehicle_chatbot"
    history: list[HistoryItem] = Field(min_length=1, max_length=81)
    state: dict[str, Any] | None = None


class ToolCall(AssistantModel):
    name: Literal["vehicles.search", "vehicles.detail", "vehicles.reviews", "promotions.list", "bookings.mine", "bookings.detail", "bookings.cancellationQuote"]
    arguments: dict[str, Any] = Field(description="Tool arguments only. Omit unknown optional filters/nulls. For search, use fuelType=Gasoline|Diesel|Electric|Hybrid and transmission=Automatic|Manual|CVT|DCT for explicit vehicle attributes; keyword is a catalog name/location, never an attribute. Money is numeric VND, ID/page is an integer, seatCount is a digit string.")

    @model_validator(mode="after")
    def allowed_arguments(self):
        allowed = {
            "vehicles.search": {"keyword", "type", "province", "priceFrom", "priceTo", "dailyPriceTo", "startDate", "endDate", "page", "seatCount", "transmission", "fuelType", "sortBy"},
            "bookings.mine": {"page"},
            "promotions.list": set(),
        }.get(self.name, {"id"})
        if self.arguments.keys() - allowed:
            raise ValueError("Unsupported tool arguments")
        # Optional nulls mean no read-filter, not a state clear operation. Never
        # forward them to the strict C# tool contract as malformed parameters.
        self.arguments = {key: value.strip() if isinstance(value, str) else value
                          for key, value in self.arguments.items() if value is not None and value != ""}
        self.arguments = {key: value for key, value in self.arguments.items() if value != ""}
        if self.name == "vehicles.search":
            aliases = {
                "transmission": {"automatic": "Automatic", "auto": "Automatic", "at": "Automatic", "so tu dong": "Automatic",
                                 "manual": "Manual", "mt": "Manual", "so san": "Manual", "cvt": "CVT", "dct": "DCT"},
                "fuelType": {"gasoline": "Gasoline", "gas": "Gasoline", "petrol": "Gasoline", "xang": "Gasoline",
                             "diesel": "Diesel", "dau": "Diesel", "electric": "Electric", "dien": "Electric", "hybrid": "Hybrid"},
            }
            for key, mapping in aliases.items():
                if key not in self.arguments:
                    continue
                raw = self.arguments[key]
                if not isinstance(raw, str):
                    raise ValueError("Invalid catalog code")
                normalized = "".join(char for char in unicodedata.normalize("NFD", raw.lower().replace("đ", "d")) if unicodedata.category(char) != "Mn")
                codes = [mapping.get(code.strip()) for code in normalized.split(",")]
                if not all(codes):
                    raise ValueError("Unsupported catalog code")
                self.arguments[key] = ",".join(dict.fromkeys(codes))
            if "seatCount" in self.arguments:
                seats = self.arguments["seatCount"]
                if type(seats) is int:
                    seats = str(seats)
                if not isinstance(seats, str) or not re.fullmatch(r"(?:>=)?\d{1,2}", seats) or not 1 <= int(seats.removeprefix(">=")) <= 50:
                    raise ValueError("Invalid seat count")
                self.arguments["seatCount"] = seats
            for key in ("priceFrom", "priceTo", "dailyPriceTo"):
                if key in self.arguments and (type(self.arguments[key]) not in (int, float) or not math.isfinite(self.arguments[key]) or not 0 <= self.arguments[key] <= 1000000000):
                    raise ValueError("Invalid money")
            for key in ("keyword", "province", "type", "sortBy", "startDate", "endDate"):
                if key in self.arguments and (not isinstance(self.arguments[key], str) or len(self.arguments[key]) > (2000 if key == "keyword" else 200)):
                    raise ValueError("Invalid text argument")
        for key in ("id", "page"):
            if key in self.arguments:
                value = self.arguments[key]
                if isinstance(value, str) and value.isascii() and value.isdecimal():
                    value = int(value)
                if type(value) is not int or not 1 <= value <= (1000 if key == "page" else 9223372036854775807):
                    raise ValueError("Invalid resource ID or page")
                self.arguments[key] = value
        if self.name not in {"vehicles.search", "bookings.mine", "promotions.list"} and "id" not in self.arguments:
            raise ValueError("Resource ID is required")
        return self


class RentalPeriod(TypedDict, total=False):
    startAt: Annotated[str | None, Field(description="Known pickup day: YYYY-MM-DD when no clock was given; timezone-aware ISO8601 only for an explicit clock.")]
    endAt: Annotated[str | None, Field(description="Known return day/time. Null if the user has not supplied it; never invent a duration.")]
    startEvidence: Annotated[str | None, Field(description="Exact customer quote supplying pickup date AND clock when present. For 'ngày mai', compute CURRENT_DATE plus one day in startAt.")]
    endEvidence: Annotated[str | None, Field(description="Exact customer quote supplying return date AND clock when present.")]
    startTimeEvidence: Annotated[str | None, Field(description="Exact customer quote for the pickup clock, including an earlier user message if only the calendar day changed.")]
    endTimeEvidence: Annotated[str | None, Field(description="Exact customer quote for the return clock, including an earlier user message if only the calendar day changed.")]


class Plan(AssistantModel):
    query: str = Field(default="", max_length=2000)
    tools: list[ToolCall] = Field(max_length=3)
    policy_query: str | None = Field(default=None, min_length=1, max_length=2000)
    intent: str | None = Field(default=None, max_length=80, pattern=r"^[A-Z][A-Z0-9_]*$", exclude_if=lambda v: v is None)
    rental_period: RentalPeriod | None = Field(default=None, exclude_if=lambda v: v is None)

    @field_validator("query", mode="before")
    @classmethod
    def empty_optional_keyword(cls, value):
        return "" if value is None else value

    @model_validator(mode="after")
    def nonblank_query(self):
        if not self.query.strip():
            if self.policy_query:
                self.query = self.policy_query
            elif self.tools:
                # Structured read-only tools already express the request. The
                # fallback query is metadata and is not sent as a catalog keyword.
                self.query = "xe" if any(tool.name.startswith("vehicles.") for tool in self.tools) else "tra cứu"
            elif self.intent == "CLARIFICATION":
                # An unresolved customer choice has no retrieval query yet.
                # Backend asks one question without interpreting this as a fact.
                self.query = "clarification"
            else:
                raise ValueError("Query is blank")
        return self


class PolicyMetadata(AssistantModel):
    policy_key: str | None = Field(default=None, max_length=120, exclude_if=lambda v: v is None)
    policy_scope: str | None = Field(default=None, max_length=80, exclude_if=lambda v: v is None)
    effective_from_utc: str | None = Field(default=None, exclude_if=lambda v: v is None)
    effective_to_utc: str | None = Field(default=None, exclude_if=lambda v: v is None)
    supersedes_page_id: int | None = Field(default=None, exclude_if=lambda v: v is None)
    content_hash: str | None = Field(default=None, exclude_if=lambda v: v is None)
    chunk_id: str | None = Field(default=None, exclude_if=lambda v: v is None)
    retrieved_at: str | None = Field(default=None, exclude_if=lambda v: v is None)


class PolicyDocument(PolicyMetadata):
    id: int
    version: int
    title: str
    content: str
    is_active: bool = True
    status: str = "PUBLISHED"


class RetrievalRequest(AssistantModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=6, ge=1, le=6)
    documents: list[PolicyDocument] = Field(default_factory=list)
    indexed: bool = False


class SourceReference(AssistantModel):
    id: int
    version: int


class RetrievalHit(SourceReference, PolicyMetadata):
    excerpt: str = Field(min_length=1, max_length=4000)


class Source(RetrievalHit):
    title: str
    slug: str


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

    @field_validator("content")
    @classmethod
    def nonblank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Content is blank")
        return value.strip()


class VerifyRequest(AssistantModel):
    content: str = Field(min_length=1, max_length=8000)
    sources: list[Source] = Field(max_length=6)


class VerifyResult(AssistantModel):
    supported: bool
    reason_code: Literal["SUPPORTED", "UNSUPPORTED_CLAIM", "CONFLICTING_EVIDENCE", "NO_EVIDENCE"]

    @model_validator(mode="after")
    def consistent_verdict(self):
        if self.supported != (self.reason_code == "SUPPORTED"):
            raise ValueError("Supported verdict requires SUPPORTED reason only")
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


class StepRequest(AssistantModel):
    now: str = Field(max_length=40)
    user_role: Literal["Customer", "Provider", "Owner", "Staff", "Admin"]
    state: dict[str, Any]
    messages: list[HistoryItem] = Field(min_length=1, max_length=81)
    scratchpad: list[ScratchEntry] = Field(default_factory=list, max_length=30)
    tools: list[AgentToolSchema] = Field(max_length=30)
    iteration: int = Field(ge=1, le=6)
    force_final: bool = False
    grounding_keys: list[str] = Field(default_factory=list, max_length=500)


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
