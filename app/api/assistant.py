import logging

import asyncio
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.security import verify_internal_api_key
from app.schemas.assistant import Completion, CompletionRequest, Plan, PlanRequest, RetrievalHit, RetrievalRequest, VerifyRequest, VerifyResult
from app.services.assistant_service import AssistantError, AssistantService
from app.services.policy_index_service import PolicyIndexService
from app.schemas.rental_nlu import Understanding, UnderstandingRequest
from app.services.rental_nlu_service import RentalNluService

from app.services.assistant_budget import budget_scope, remaining_seconds
from app.services.assistant_usage import usage_scope, usage_headers


class AssistantUsageRoute(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()

        async def measured(request):
            with usage_scope() as usage:
                try:
                    response = await original(request)
                except StarletteHTTPException as exc:
                    exc.headers = {**(exc.headers or {}), **usage_headers(usage)}
                    raise
                except RequestValidationError as exc:
                    response = await request_validation_exception_handler(request, exc)
                response.headers.update(usage_headers(usage))
                return response
        return measured


async def request_budget(x_assistant_budget_ms: int = Header(default=60000, ge=1, le=60000),
                         x_assistant_accepted_at: str | None = Header(default=None, max_length=40)):
    # This router is internal-authenticated. Never trust a client body to extend a deadline.
    accepted = datetime.now(timezone.utc)
    if x_assistant_accepted_at is not None:
        try:
            accepted = datetime.fromisoformat(x_assistant_accepted_at.replace("Z", "+00:00"))
            if accepted.tzinfo is None or accepted.utcoffset() != timedelta(0):
                raise ValueError("UTC timezone required")
        except ValueError as exc:
            raise HTTPException(422, "Invalid X-Assistant-Accepted-At") from exc
    with budget_scope(x_assistant_budget_ms / 1000, accepted_at=accepted):
        try:
            async with asyncio.timeout(remaining_seconds()):
                yield
        except TimeoutError as exc:
            raise HTTPException(504, "AI_TIMEOUT") from exc


router = APIRouter(prefix="/assistant", tags=["assistant"], route_class=AssistantUsageRoute,
                   dependencies=[Depends(verify_internal_api_key), Depends(request_budget)])
logger = logging.getLogger(__name__)

from app.schemas.assistant import AgentStep, StepRequest
from app.services.agent_service import AgentService


def agent_service() -> AgentService:
    return AgentService()


@router.post("/step", response_model=AgentStep)
async def step(request: StepRequest, agent: AgentService = Depends(agent_service)) -> AgentStep:
    try:
        return await agent.step(request)
    except AssistantError as exc:
        raise error_response(exc) from exc


def service() -> AssistantService:
    return AssistantService()


def nlu_service() -> RentalNluService:
    return RentalNluService()


@router.post("/understand", response_model=Understanding)
async def understand(request: UnderstandingRequest, nlu: RentalNluService = Depends(nlu_service)) -> Understanding:
    try:
        return await nlu.understand(request)
    except AssistantError as exc:
        raise error_response(exc) from exc


def error_response(exc: AssistantError) -> HTTPException:
    # Never log questions, keys, provider bodies or private tool results.
    logger.warning("Assistant request failed: %s", exc.code)
    status = {"AI_UNAVAILABLE": 503, "AI_INVALID_KEY": 502, "AI_INPUT_TOO_LARGE": 502,
              "AI_RATE_LIMITED": 429, "AI_TIMEOUT": 504, "AI_POLICY_CONFLICT": 409}.get(exc.code, 502)
    return HTTPException(status_code=status, detail=exc.code)


@router.post("/plan", response_model=Plan)
async def plan(request: PlanRequest, assistant: AssistantService = Depends(service)) -> Plan:
    try:
        return await assistant.plan(request)
    except AssistantError as exc:
        raise error_response(exc) from exc


@router.post("/retrieve", response_model=list[RetrievalHit])
async def retrieve(request: RetrievalRequest, assistant: AssistantService = Depends(service)) -> list[RetrievalHit]:
    if request.indexed:
        try:
            return await PolicyIndexService().retrieve(request.query, request.limit)
        except AssistantError as exc:
            raise error_response(exc) from exc
        except Exception as exc:
            logger.warning("Policy lookup failed type=%s", type(exc).__name__)
            raise HTTPException(503, "AI_RETRIEVAL_UNAVAILABLE") from exc
    try:
        return assistant.retrieve(request)
    except AssistantError as exc:
        raise error_response(exc) from exc


@router.post("/index/policies")
async def index_policies(after_id: int = 0):
    try:
        return await PolicyIndexService().sync(after_id)
    except AssistantError as exc:
        raise error_response(exc) from exc
    except Exception as exc:
        logger.warning("Policy indexing failed type=%s", type(exc).__name__)
        raise HTTPException(503, "AI_EMBEDDING_UNAVAILABLE") from exc


@router.post("/complete", response_model=Completion)
async def complete(request: CompletionRequest, assistant: AssistantService = Depends(service)) -> Completion:
    try:
        return await assistant.complete(request)
    except AssistantError as exc:
        raise error_response(exc) from exc


@router.post("/verify", response_model=VerifyResult)
async def verify(request: VerifyRequest, assistant: AssistantService = Depends(service)) -> VerifyResult:
    try:
        return await assistant.verify(request)
    except AssistantError as exc:
        raise error_response(exc) from exc
