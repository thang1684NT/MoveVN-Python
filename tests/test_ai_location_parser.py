from app.services.vehicle_query_parser_service import VehicleQueryParserService


def test_rule_based_parser_maps_major_city_aliases_to_full_province_names() -> None:
    service = VehicleQueryParserService()

    cases = {
        "toi muon thue xe o da nang": "Thành phố Đà Nẵng",
        "toi muon thue xe o ha noi": "Thành phố Hà Nội",
        "toi muon thue xe o hai phong": "Thành phố Hải Phòng",
        "toi muon thue xe o hue": "Thành phố Huế",
        "toi muon thue xe o can tho": "Thành phố Cần Thơ",
        "toi muon thue xe o sai gon": "Thành phố Hồ Chí Minh",
    }

    for query, expected_province in cases.items():
        parsed = service.parse_rule_based(query)
        assert parsed.filters["province"] == expected_province

