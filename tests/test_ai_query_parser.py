from app.services.vehicle_query_parser_service import VehicleQueryParserService


def test_rule_based_parser_maps_saigon_alias_to_hcm() -> None:
    service = VehicleQueryParserService()

    parsed = service.parse_rule_based("tôi muốn thuê xe ở sài gòn")

    assert parsed.filters["province"] == "Thành phố Hồ Chí Minh"
    assert parsed.semantic_query == "tôi muốn thuê xe ở sài gòn"

