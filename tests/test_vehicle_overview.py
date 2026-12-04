import asyncio
from unittest.mock import AsyncMock

import pytest
from app.schemas.assistant import PlanRequest
from app.services.assistant_service import AssistantService


@pytest.mark.parametrize("text", ["Cho tôi biết thêm về xe này", "Tell me more about this vehicle", "Tell me more about this car!"])
def test_card_overview_reads_selected_vehicle_without_provider(text):
    service = AssistantService(provider=AsyncMock(), runtime_config={})
    service._generate = AsyncMock()
    request = PlanRequest.model_validate({"history": [{"role": "user", "content": text}], "state": {"focusVehicleId": 42}})
    plan = asyncio.run(service.plan(request))
    assert plan.intent == "VEHICLE_DETAIL"
    assert plan.policy_query is None
    assert plan.tools[0].name == "vehicles.detail"
    assert plan.tools[0].arguments == {"id": 42}
    service._generate.assert_not_awaited()
