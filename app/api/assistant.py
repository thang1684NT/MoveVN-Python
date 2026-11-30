import logging

from fastapi import APIRouter, Depends, HTTPException

from app.core.security import verify_internal_api_key
from app.schemas.assistant import (Completion, CompletionRequest, Plan, PlanRequest, RetrievalHit,
                                   RetrievalRequest, Verification, VerificationRequest)
from app.services.assistant_service import AssistantError, AssistantService
from app.services.policy_index_service import PolicyIndexService
from app.schemas.rental_nlu import Understanding, UnderstandingRequest
from app.services.rental_nlu_service import RentalNluService

router = APIRouter(prefix="/assistant", tags=["assistant"], dependencies=[Depends(verify_internal_api_key)])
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
    status = {"AI_UNAVAILABLE": 503, "AI_TOOLS_UNSUPPORTED": 503, "AI_INVALID_KEY": 502, "AI_INPUT_TOO_LARGE": 502,
              "AI_RATE_LIMITED": 429, "AI_TIMEOUT": 504}.get(exc.code, 502)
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
        except Exception as exc:
            logger.warning("Policy lookup failed type=%s", type(exc).__name__)
            raise HTTPException(503, "AI_RETRIEVAL_UNAVAILABLE") from exc
    return assistant.retrieve(request)


@router.post("/index/policies")
async def index_policies(after_id: int = 0):
    try:
        return await PolicyIndexService().sync(after_id)
    except Exception as exc:
        logger.warning("Policy indexing failed type=%s", type(exc).__name__)
        raise HTTPException(503, "AI_EMBEDDING_UNAVAILABLE") from exc


@router.post("/index/policies/{page_id}")
async def index_policy_page(page_id: int):
    if page_id <= 0:
        raise HTTPException(422, "INVALID_CMS_PAGE_ID")
    try:
        return await PolicyIndexService().sync_page(page_id)
    except Exception as exc:
        logger.warning("Policy page indexing failed type=%s", type(exc).__name__)
        raise HTTPException(503, "AI_EMBEDDING_UNAVAILABLE") from exc


@router.post("/complete", response_model=Completion)
async def complete(request: CompletionRequest, assistant: AssistantService = Depends(service)) -> Completion:
    try:
        return await assistant.complete(request)
    except AssistantError as exc:
        raise error_response(exc) from exc


@router.post("/verify", response_model=Verification)
async def verify(request: VerificationRequest, assistant: AssistantService = Depends(service)) -> Verification:
    try:
        return await assistant.verify(request)
    except AssistantError as exc:
        raise error_response(exc) from exc
