from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from urllib.parse import quote_plus

from app.core.config import get_settings


MOTORBIKE_TYPE_LABELS = {
    "Scooter": "xe tay ga",
    "Manual": "xe số",
    "Clutch": "xe côn tay",
    "Sport": "xe thể thao",
    "Cruiser": "xe cruiser",
    "Adventure": "xe adventure",
}


def motorbike_type_label(value: Any) -> str:
    raw = str(value or "").strip()
    return MOTORBIKE_TYPE_LABELS.get(raw, raw)


def get_db_dsn() -> tuple[str | None, str | None]:
    raw_value = get_settings().ai_search_db_connection
    if not raw_value or raw_value.strip().strip("'\"") == "":
        return None, "AI_SEARCH_DB_CONNECTION is not configured."

    value = raw_value.strip().strip("'\"")
    if value.startswith(("postgresql://", "postgres://")):
        return value, None

    if ";" in value and "=" in value:
        parts: dict[str, str] = {}
        for segment in value.split(";"):
            if "=" not in segment:
                continue
            key, segment_value = segment.split("=", 1)
            parts[key.strip().lower()] = segment_value.strip()

        host = parts.get("host") or parts.get("server")
        port = parts.get("port") or "5432"
        database = parts.get("database") or parts.get("db")
        username = parts.get("username") or parts.get("user id") or parts.get("user")
        password = parts.get("password")
        if host and database and username and password is not None:
            return (
                f"postgresql://{quote_plus(username)}:{quote_plus(password)}"
                f"@{host}:{port}/{quote_plus(database)}",
                None,
            )

    return None, (
        "AI_SEARCH_DB_CONNECTION must be a postgres/postgresql URL or a "
        "Host=...;Database=... connection string."
    )


def json_safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def normalize_features(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            return normalize_features(json.loads(text))
        except json.JSONDecodeError:
            return [text]

    if not isinstance(value, (list, tuple, set)):
        return []

    features: list[str] = []
    seen: set[str] = set()
    for item in value:
        if item is None:
            continue
        if isinstance(item, dict):
            raw = item.get("name") or item.get("Name") or item.get("title") or item.get("value")
        else:
            raw = item

        text = str(raw or "").strip()
        if not text or text in {"[", "]", ",", '"'}:
            continue

        key = text.lower()
        if key not in seen:
            seen.add(key)
            features.append(text)

    return features
