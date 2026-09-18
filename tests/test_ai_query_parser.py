from app.services.ai_search_service import AiSearchService


def test_rule_based_parser_maps_saigon_alias_to_hcm() -> None:
    service = AiSearchService()

    parsed = service._parse_query_rule_based("tôi muốn thuê xe ở sài gòn")

    assert parsed.filters["province"] == "Thành phố Hồ Chí Minh"
    assert parsed.semantic_query == "tôi muốn thuê xe ở sài gòn"

