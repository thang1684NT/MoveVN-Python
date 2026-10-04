from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel


class AssistantModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid", strict=True)


class HistoryItem(AssistantModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=64000)


class PlanRequest(AssistantModel):
    task_code: Literal["vehicle_chatbot"] = "vehicle_chatbot"
    history: list[HistoryItem] = Field(min_length=1, max_length=21)


class ToolCall(AssistantModel):
    name: Literal["vehicles.search", "vehicles.detail", "vehicles.reviews", "promotions.list", "bookings.mine", "bookings.detail", "bookings.cancellationQuote"]
    arguments: dict[str, Any]

    @model_validator(mode="after")
    def allowed_arguments(self):
        allowed = {
            "vehicles.search": {"keyword", "type", "province", "priceFrom", "priceTo", "dailyPriceTo", "startDate", "endDate", "page", "seatCount", "transmission", "fuelType", "sortBy"},
            "bookings.mine": {"page"},
            "promotions.list": set(),
        }.get(self.name, {"id"})
        if self.arguments.keys() - allowed:
            raise ValueError("Unsupported tool arguments")
        return self


class Plan(AssistantModel):
    query: str = Field(min_length=1, max_length=2000)
    tools: list[ToolCall] = Field(max_length=3)
    policy_query: str | None = Field(default=None, min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query is blank")
        return value


class PolicyDocument(AssistantModel):
    id: int
    version: int
    title: str
    content: str


class RetrievalRequest(AssistantModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=6, ge=1, le=6)
    documents: list[PolicyDocument] = Field(default_factory=list)
    indexed: bool = False


class SourceReference(AssistantModel):
    id: int
    version: int


class RetrievalHit(SourceReference):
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
    messages: list[HistoryItem] = Field(min_length=1, max_length=7)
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
