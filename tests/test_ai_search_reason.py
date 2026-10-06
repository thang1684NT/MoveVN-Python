from app.services.vehicle_rerank_service import VehicleRerankService


def test_build_reason_parses_json_feature_strings() -> None:
    reason = VehicleRerankService.build_reason(
        {"features": '["ABS", "Camera lui"]'},
        {"price_max": 1_500_000},
    )

    assert "ABS" in reason
    assert "Camera lui" in reason
    assert "[," not in reason

