"""Bounded numeric specification check against current catalog tool evidence.

Not an independent semantic verifier: this checks measured values, not all prose
or attribution among multiple vehicles. Policy and money have separate guards.
"""
from decimal import Decimal
import re
import unicodedata

MEASURES = re.compile(r"(?<![\w/])(\d+(?:[.,]\d+)?)\s*(?:[-–—‑]\s*(\d+(?:[.,]\d+)?))?\s*(km/h|kwh|km|kw|hp|ma luc|cho|do)\b")


def fold(text):
    return "".join(char for char in unicodedata.normalize("NFD", text.lower().replace("đ", "d")) if unicodedata.category(char) != "Mn")


def measures(text):
    values = set()
    for match in MEASURES.finditer(fold(text)):
        for value in match.group(1, 2):
            if value:
                values.add((Decimal(value.replace(",", ".")), match[3]))
    return values


def unsupported_specifications(content, tools):
    requested = measures(content)
    if not requested:
        return False
    evidence = set()
    has_vehicle = False

    def collect(data):
        nonlocal has_vehicle
        if not isinstance(data, dict):
            return
        if type(data.get("id")) is int and data["id"] > 0:
            has_vehicle = True
        seats = data.get("seatCount")
        if type(seats) is int:
            evidence.add((Decimal(seats), "cho"))
        for key in ("description", "features", "specifications"):
            values = data.get(key, [])
            for text in values if isinstance(values, list) else [values]:
                if isinstance(text, str):
                    evidence.update(measures(text))
                    if re.search(r"\bcamera\s+360\b", fold(text)):
                        evidence.add((Decimal(360), "do"))
        for item in data.get("items", []):
            collect(item)

    for tool in tools:
        if tool.get("name", "") in {"vehicles.search", "vehicles.detail"}:
            collect(tool.get("data", {}))
    return has_vehicle and bool(requested - evidence)
