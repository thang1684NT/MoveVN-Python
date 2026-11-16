"""Bound free text without losing authoritative slots or displayed references."""
import re


DENIED_FIELDS = {"confirmtoken", "checkouturl", "qrcode", "apikey", "password", "secret",
                 "email", "phone", "phonenumber", "licenseplate", "nationalid",
                 "pickupaddress", "returnaddress", "customernote"}


def compact(value, *, tight=False, depth=0, preserve_lists=False):
    if depth > 12:
        return None
    if isinstance(value, str):
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value)[:800 if tight else 1600]
    if isinstance(value, list):
        selected = value if preserve_lists else value[:3 if tight else 6]
        return [compact(item, tight=tight, depth=depth + 1, preserve_lists=preserve_lists) for item in selected]
    if isinstance(value, dict):
        return {key: compact(item, tight=tight, depth=depth + 1, preserve_lists=preserve_lists)
                for key, item in value.items()
                if re.sub(r"[^a-z0-9]", "", key.lower()) not in DENIED_FIELDS}
    return value


def dialogue(history, *, limit=5, prior_chars=1200):
    """The latest input is indivisible. Older prose is replaceable by server memory."""
    selected = history[-limit:]
    result = []
    for index, item in enumerate(selected):
        entry = item.model_dump(by_alias=True, exclude_none=True)
        if index < len(selected) - 1:
            entry["content"] = entry["content"][:prior_chars]
        result.append(entry)
    return result
