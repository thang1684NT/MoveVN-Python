"""Normalize structured catalog values; free-form preferences stay in semantic_query."""
import math
import re
from datetime import datetime, timezone, timedelta
from unidecode import unidecode


GROUPS = {
    "vehicle_type": ["Car|cars|oto|o to|xe o to|xe oto|xe hoi|automobile", "Motorbike|motorcycle|motorcycles|xe may|moto|mo to|xe ga|xe tay ga|xe so"],
    "fuel_type": ["Gasoline|gas|petrol|xang", "Diesel|dau", "Electric|ev|bev|dien", "Hybrid|hev", "Plug-in Hybrid|plug in hybrid|plugin hybrid|phev|hybrid sac dien"],
    "transmission": ["Automatic|auto|at|tu dong|so tu dong", "Manual|mt|so san|san", "CVT", "DCT"],
    "body_type": ["Sedan", "SUV", "Hatchback", "Coupe", "Convertible|mui tran", "Wagon|estate", "Pickup|pick up|ban tai", "MPV/Minivan|mpv|minivan|mini van"],
    "bike_type": ["Scooter|tay ga|xe ga", "Manual|xe so", "Clutch|con tay", "Sport|sportbike|sport bike", "Cruiser", "Adventure"],
}


def key(value):
    return re.sub(r"\s*/\s*", "/", re.sub(r"[\s_-]+", " ", unidecode(str(value)).strip().lower()))


VOCABULARY = {field: {key(alias): group.split("|")[0] for group in groups for alias in group.split("|")}
              for field, groups in GROUPS.items()}
ALLOWED = set(GROUPS) | {"seats_min", "seat_count", "price_min", "price_max", "province", "district", "start_date", "end_date", "engine_capacity"}


def normalize_category(value, field, *, expand_automatic=True):
    if not isinstance(value, str):
        raise ValueError("Vehicle category must be text: " + field)
    values = []
    for item in value.split(","):
        canonical = VOCABULARY[field].get(key(item))
        if canonical is None:
            raise ValueError("Unrecognized vehicle category: " + field)
        values.extend(["Automatic", "CVT", "DCT"] if expand_automatic and field == "transmission" and canonical == "Automatic" else [canonical])
    if field == "vehicle_type" and len(set(values)) != 1:
        raise ValueError("Choose one vehicle type")
    return ",".join(dict.fromkeys(values))


def category_mentions(text, field):
    """Literal field evidence, not an intent classifier. Prefer the longest alias.

    This keeps 'hybrid sac dien' from also becoming an Electric requirement and
    avoids treating the English preposition 'at' as an automatic gearbox.
    """
    folded = key(text)
    matches = []
    for alias, canonical in VOCABULARY[field].items():
        if field == "transmission" and alias in {"at", "san"}:
            continue
        for match in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", folded):
            before = folded[max(0, match.start() - 50):match.start()]
            # Accent folding makes 'đậu/đầu/dầu' all 'dau' and 'diễn/điện'
            # both 'dien'. These bare words cannot prove a fuel constraint.
            # Leave unfamiliar phrasing to the semantic planner instead of
            # demanding Diesel for 'dễ đậu đỗ' or 'xe đầu tiên'.
            if field == "fuel_type" and alias in {"dau", "dien"}:
                fuel_context = re.search(r"\b(?:chay|may|nhien lieu|dong co)\s+$", before)
                explicit_accent = ("dầu" if alias == "dau" else "điện") in str(text).lower()
                vehicle_context = explicit_accent and re.search(r"\bxe\s+$", before)
                standalone = re.fullmatch(alias + r"(?:\s+(?:di|nhe|thoi))?[.!?]*", folded)
                if not (fuel_context or vehicle_context or standalone):
                    continue
            if re.search(r"\b(?:khong|dung|not|no|never|without|dont|don't|do not)\s*(?:(?:can|chon|lay|xe|so|muon|want|need|an|a|any|only)\s+)*$", before):
                continue
            matches.append((match.start(), match.end(), canonical))
    accepted = []
    for start, end, canonical in sorted(matches, key=lambda row: row[1] - row[0], reverse=True):
        if not any(start < old_end and end > old_start for old_start, old_end, _ in accepted):
            accepted.append((start, end, canonical))
    return {canonical for _, _, canonical in accepted}


def normalize_filters(filters):
    result = {}
    for raw_field, value in filters.items():
        field = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", raw_field).replace("-", "_").lower()
        if field not in ALLOWED:
            raise ValueError("Unsupported structured vehicle filter: " + field)
        if value is None:
            continue
        if field in VOCABULARY:
            result[field] = normalize_category(value, field)
        elif field in {"seat_count", "seats_min"}:
            if isinstance(value, float) and math.isfinite(value) and value.is_integer():
                value = int(value)
            match = re.fullmatch(r"(>=|at least|tu|toi thieu|it nhat)?\s*(\d{1,2})\s*[-]?\s*(?:cho|ghe|seats?|seater)?", key(value))
            if isinstance(value, bool) or match is None or not 1 <= int(match.group(2)) <= 50:
                raise ValueError("Seat count must be between 1 and 50")
            target = "seats_min" if match.group(1) else field
            result[target] = int(match.group(2))
        elif field in {"price_min", "price_max"}:
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise ValueError("Price must be a nonnegative finite number")
            price = float(value)
            if not math.isfinite(price) or price < 0:
                raise ValueError("Price must be a nonnegative finite number")
            result[field] = price
        elif field in {"start_date", "end_date"}:
            if not isinstance(value, str):
                raise ValueError("Date must be ISO text")
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            result[field] = value
        else:
            if not isinstance(value, str):
                raise ValueError("Filter must be text: " + field)
            result[field] = value.strip()
    if result.get("price_min", 0) > result.get("price_max", math.inf):
        raise ValueError("Minimum price exceeds maximum price")
    if "seat_count" in result and result["seat_count"] < result.get("seats_min", 1):
        raise ValueError("Conflicting seat constraints")
    if "start_date" in result and "end_date" in result:
        def instant(value):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.replace(tzinfo=timezone(timedelta(hours=7))) if parsed.tzinfo is None else parsed
        if instant(result["end_date"]) <= instant(result["start_date"]):
            raise ValueError("Return date must follow pickup date")
    return result
