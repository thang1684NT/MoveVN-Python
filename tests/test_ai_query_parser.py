from app.services.vehicle_query_parser_service import VehicleQueryParserService


def test_rule_based_parser_maps_saigon_alias_to_hcm() -> None:
    service = VehicleQueryParserService()

    parsed = service.parse_rule_based("tôi muốn thuê xe ở sài gòn")

    assert parsed.filters["province"] == "Thành phố Hồ Chí Minh"
    assert parsed.semantic_query == "tôi muốn thuê xe ở sài gòn"


def test_rule_based_parser_recognizes_motorbike_type_and_capacity() -> None:
    parsed = VehicleQueryParserService().parse_rule_based("Tìm xe côn tay 150cc ở Đà Nẵng")

    assert parsed.filters["vehicle_type"] == "Motorbike"
    assert parsed.filters["bike_type"] == "Clutch"
    assert parsed.filters["engine_capacity"] == "150"


def test_rule_based_parser_keeps_car_transmission_distinct_from_bike_type() -> None:
    parsed = VehicleQueryParserService().parse_rule_based("Ô tô số sàn chạy xăng")

    assert parsed.filters["vehicle_type"] == "Car"
    assert parsed.filters["transmission"] == "Manual"
    assert parsed.filters["fuel_type"] == "Gasoline"
    assert "bike_type" not in parsed.filters

