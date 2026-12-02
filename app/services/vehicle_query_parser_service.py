from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from unidecode import unidecode

from app.core.config import get_settings
from app.schemas.ai import ParsedVehicleQuery
from app.services.ai_provider_service import AiProviderService
from app.services.ai_runtime_config_service import AiRuntimeConfigService
from app.services.ai_task_executor import AssistantError, execute_ai_task


class VehicleQueryParserService:
    def __init__(
        self,
        runtime_config_service: AiRuntimeConfigService | None = None,
        provider_service: AiProviderService | None = None,
    ) -> None:
        self._runtime_config_service = runtime_config_service or AiRuntimeConfigService()
        self.last_runtime_config = None
        self._provider_service = provider_service or AiProviderService()

    async def parse(self, query: str) -> ParsedVehicleQuery:
        settings = get_settings()
        runtime_config = await self._runtime_config_service.get("query_parser")
        self.last_runtime_config = runtime_config
        provider = str(runtime_config.get("provider") if runtime_config else settings.ai_query_parser_provider)
        if provider.lower() != "rule_based":
            async def invoke(config):
                if str(config.get("provider")).lower() == "rule_based":
                    parsed = self.parse_rule_based(query)
                else:
                    parsed = await self._parse_with_llm(query, config)
                if parsed is None:
                    raise AssistantError("AI_INVALID_RESPONSE")
                self.last_runtime_config = config
                return parsed

            try:
                return await execute_ai_task("query_parser", runtime_config or {
                    "provider": provider, "model": settings.ai_query_parser_model,
                }, invoke, budget_seconds=settings.request_timeout_seconds)
            except AssistantError:
                self.last_runtime_config = {"provider": "rule_based", "model": "rule-based-parser"}

        return self.parse_rule_based(query)

    def parse_rule_based(self, query: str) -> ParsedVehicleQuery:
        normalized = query.strip()
        lowered = normalized.lower()
        ascii_query = unidecode(lowered)
        filters: dict[str, Any] = {}

        filters.update(self._parse_location_filters(ascii_query))

        ascii_seat_match = re.search(r"(\d+)\s*(cho|seats?|ghe)", ascii_query)
        if ascii_seat_match:
            filters["seats_min"] = int(ascii_seat_match.group(1))

        ascii_price_match = re.search(
            r"(?:duoi|khoang|tam|toi da|max|<=|gia)\s*(\d+)\s*(?:trieu|tr)\s*(\d+)?",
            ascii_query,
        )
        if ascii_price_match:
            filters["price_max"] = int(ascii_price_match.group(1)) * 1_000_000
            if ascii_price_match.group(2):
                filters["price_max"] += int(ascii_price_match.group(2)) * 100_000

        parsed_dates = self._parse_date_range(ascii_query)
        if parsed_dates:
            filters["start_date"] = parsed_dates[0]
            filters["end_date"] = parsed_dates[1]

        seat_match = re.search(r"(\d+)\s*(ch[oỗ]|seats?|gh[eế])", lowered)
        if seat_match and "seats_min" not in filters:
            filters["seats_min"] = int(seat_match.group(1))

        compact_price_match = re.search(r"(?:d[uư][oớ]i|<=|t[oố]i đa|max)\s*(\d+)\s*tr\s*(\d+)", lowered)
        if compact_price_match and "price_max" not in filters:
            filters["price_max"] = (
                int(compact_price_match.group(1)) * 1_000_000
                + int(compact_price_match.group(2)) * 100_000
            )
        price_match = re.search(
            r"(?:d[uư][oớ]i|<=|t[oố]i đa|max)\s*(\d+(?:[,.]\d+)?)\s*(tr|tri[eệ]u|k|ng[aà]n)?",
            lowered,
        )
        if price_match and "price_max" not in filters:
            number = float(price_match.group(1).replace(",", "."))
            unit = price_match.group(2) or ""
            if unit in {"tr", "triệu", "trieu"}:
                number *= 1_000_000
            elif unit in {"k", "ngàn", "ngan"}:
                number *= 1_000
            filters["price_max"] = int(number)

        vehicle_type = self._detect_vehicle_type(lowered)
        bike_types = (
            (r"\b(?:xe\s+)?(?:tay\s+ga|xe\s+ga|scooter)\b", "Scooter"),
            (r"\b(?:xe\s+)?con\s+tay\b", "Clutch"),
            (r"\bxe\s+so\b", "Manual"),
            (r"\b(?:xe\s+the\s+thao|sport\s*bike)\b", "Sport"),
            (r"\bcruiser\b", "Cruiser"),
            (r"\badventure\b", "Adventure"),
        )
        for pattern, bike_type in bike_types:
            if re.search(pattern, ascii_query):
                filters["bike_type"] = bike_type
                vehicle_type = vehicle_type or "Motorbike"
                break
        if vehicle_type:
            filters["vehicle_type"] = vehicle_type

        capacity = re.search(r"(?<!\d)(\d{2,4})\s*(?:cc|cm3)(?!\w)", ascii_query)
        if capacity:
            filters["engine_capacity"] = capacity.group(1)

        for fuel_name, fuel_type in (("xang", "Gasoline"), ("dau", "Diesel"),
                                     ("dien", "Electric"), ("hybrid", "Hybrid")):
            if re.search(rf"\b{fuel_name}\b", ascii_query):
                filters["fuel_type"] = fuel_type
                break

        if filters.get("vehicle_type") != "Motorbike":
            if "số tự động" in lowered or "tu dong" in lowered or "automatic" in lowered:
                filters["transmission"] = "Automatic"
            elif "số sàn" in lowered or "so san" in lowered or "manual" in lowered:
                filters["transmission"] = "Manual"

        semantic_query = normalized
        for phrase in ("dưới", "duoi", "tối đa", "toi da", "không quá", "khong qua"):
            semantic_query = semantic_query.replace(phrase, " ")
        semantic_query = re.sub(r"\s+", " ", semantic_query).strip()

        return ParsedVehicleQuery(filters=filters, semantic_query=semantic_query or normalized)

    async def _parse_with_llm(
        self,
        query: str,
        runtime_config: dict[str, Any] | None = None,
    ) -> ParsedVehicleQuery | None:
        settings = get_settings()
        content = await self._provider_service.chat_completion(
            provider=str(runtime_config.get("provider") if runtime_config else settings.ai_query_parser_provider),
            model=str(runtime_config.get("model") if runtime_config else settings.ai_query_parser_model),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là query parser cho search thuê xe. Chỉ trả JSON hợp lệ với keys: "
                        "filters và semantic_query. filters chỉ được gồm seats_min, price_max, "
                        "vehicle_type, fuel_type, transmission, bike_type, engine_capacity, "
                        "province, district, start_date, end_date. "
                        "bike_type chỉ dùng một trong Scooter, Manual, Clutch, Sport, Cruiser, Adventure. "
                        "Với xe máy, không đặt transmission. "
                        "engine_capacity chỉ là số cc, ví dụ '150'. "
                        "fuel_type dùng Gasoline, Diesel, Electric, Hybrid hoặc Plug-in Hybrid. "
                        "Map Sai Gon, Saigon, HCM, TP HCM to province='Thành phố Hồ Chí Minh'."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=float(
                runtime_config.get("temperature")
                if runtime_config and runtime_config.get("temperature") is not None
                else 0
            ),
            max_tokens=runtime_config.get("maxTokens") if runtime_config else None,
            top_p=runtime_config.get("topP") if runtime_config else None,
            top_k=runtime_config.get("topK") if runtime_config else None,
            stop_sequences=runtime_config.get("stopSequences") if runtime_config else None,
            api_key=runtime_config.get("apiKey") if runtime_config else None,
            base_url=runtime_config.get("baseUrl") if runtime_config else None,
            raise_on_error=True,
        )
        if not content:
            return None
        payload = self._provider_service.extract_json_object(content)
        if not payload:
            return None
        filters = dict(payload.get("filters") or {})
        capacity = filters.get("engine_capacity")
        if capacity is not None:
            match = re.fullmatch(r"\s*(\d{2,4})\s*(?:cc|cm3|cm³)?\s*", str(capacity), re.IGNORECASE)
            if match:
                filters["engine_capacity"] = match.group(1)
            else:
                filters.pop("engine_capacity", None)
        return ParsedVehicleQuery(
            filters=filters,
            semantic_query=str(payload.get("semantic_query") or query),
        )

    @staticmethod
    def _parse_location_filters(ascii_query: str) -> dict[str, Any]:
        location_aliases = [
            (("sai gon", "saigon", "tp hcm", "tphcm", "hcm", "ho chi minh"), "Thành phố Hồ Chí Minh"),
            (("da nang", "danang"), "Thành phố Đà Nẵng"),
            (("ha noi", "hanoi"), "Thành phố Hà Nội"),
            (("hai phong", "haiphong"), "Thành phố Hải Phòng"),
            (("hue", "thua thien hue"), "Thành phố Huế"),
            (("can tho", "cantho"), "Thành phố Cần Thơ"),
        ]

        filters: dict[str, Any] = {}
        for aliases, province in location_aliases:
            if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", ascii_query) for alias in aliases):
                filters["province"] = province
                break

        district_aliases = [
            (("quan 1", "q1", "district 1"), "Quận 1"),
            (("quan 3", "q3", "district 3"), "Quận 3"),
            (("quan 7", "q7", "district 7"), "Quận 7"),
            (("thu duc", "tp thu duc"), "Thủ Đức"),
            (("hai chau",), "Hải Châu"),
            (("son tra",), "Sơn Trà"),
            (("ngu hanh son",), "Ngũ Hành Sơn"),
            (("thanh khe",), "Thanh Khê"),
            (("lien chieu",), "Liên Chiểu"),
            (("cam le",), "Cẩm Lệ"),
        ]
        for aliases, district in district_aliases:
            if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", ascii_query) for alias in aliases):
                filters["district"] = district
                break

        return filters

    @staticmethod
    def _parse_date_range(ascii_query: str) -> tuple[str, str] | None:
        if not any(token in ascii_query for token in ("tu", "den", "toi", "ngay")):
            return None

        matches = list(
            re.finditer(
                r"(?<!\d)(\d{1,2})\s*(?:/|-|thang\s+)\s*(\d{1,2})(?:\s*(?:/|-|nam\s+)\s*(\d{4}))?",
                ascii_query,
            )
        )
        if len(matches) < 2:
            return None

        current_year = datetime.now().year

        def build(match: re.Match[str]) -> date | None:
            day = int(match.group(1))
            month = int(match.group(2))
            year = int(match.group(3) or current_year)
            try:
                return date(year, month, day)
            except ValueError:
                return None

        start = build(matches[0])
        end = build(matches[1])
        if not start or not end:
            return None
        if end < start and not matches[1].group(3):
            try:
                end = date(start.year + 1, end.month, end.day)
            except ValueError:
                return None
        return start.isoformat(), end.isoformat()

    @staticmethod
    def _detect_vehicle_type(query: str) -> str | None:
        if any(token in query for token in ("ô tô", "oto", "xe hơi", "car")):
            return "Car"
        if any(token in query for token in ("xe máy", "motorbike", "motor")):
            return "Motorbike"
        return None
