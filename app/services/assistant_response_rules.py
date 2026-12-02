"""Narrow, evidence-based response checks shared by generation and evaluation."""
import json
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unidecode import unidecode
from app.services.cms_evidence import readable_excerpt

from app.services.policy_query import normalize


def claims_availability(text, *, vehicle_context=True):
    for clause in re.split(r"[.!?;,\n]|\b(?:but|however|and|nhung|tuy nhien)\b", normalize(text)):
        # Mentioning a future check is not a claim that a car is available.
        # Remove only its scoped object, not the rest of the sentence: a later
        # independent claim must still be rejected.
        clause = re.sub(r"\b(?:de |se |co the )?kiem tra\s+(?:xem\s+|lieu\s+)?(?:xe\s+)?(?:con trong|co san)(?:\s+khong)?\b", "", clause)
        clause = re.sub(r"\bcheck\s+(?:whether|if|which)\s+(?:(?:the|a|this|that|these|your)\s+)?(?:cars?|vehicles?)\s+(?:(?:is|are|still)\s+)?available\b", "", clause)
        if re.search(r"(?:cannot|can't|not yet|unable|chua the|khong the|chua (?:duoc )?(?:kiem tra|xac nhan)).{0,80}(?:availab|car|vehicle|xe|lich trong|co san|con trong)", clause):
            continue
        if re.search(r"(?:cars?|vehicles?)\s+(?:are |is |still )?available|available\s+(?:cars?|vehicles?)|no\s+(?:matching )?cars?|fully booked|(?:con|het)\s+xe|xe\s+(?:con trong|san sang)", clause):
            return True
        non_car = re.search(r"\b(?:staff|support|help|assistance|payment methods?|delivery|sources?|nhan vien|ho tro|giao xe)\b", clause)
        if re.search(r"\bavailable\b", clause) and not non_car:
            return True
        if vehicle_context and re.search(r"\b(?:co san|con trong|san sang cho thue)\b", clause):
            return True
    return False


def claims_completed_action(text):
    patterns = (r"\bi (?:have )?(?:booked|cancelled|canceled|paid)|booking (?:is |has been |was )?(?:confirmed|created|submitted|cancelled|canceled)|"
                r"payment (?:is |has been |was )?(?:successful|confirmed|succeeded|completed)|"
                r"i (?:have )?extended (?:your |the )?(?:booking|rental)|"
                r"(?:rental|booking) (?:has been |was |is )?(?:extended|updated|changed)|"
                r"(?:don(?: dat xe| thue xe)?|dat xe|thanh toan).{0,25}(?:da (?:duoc )?xac nhan|da thanh cong|thanh cong)|"
                r"minh da (?:dat xe|huy don|thanh toan|dang (?:ky |ki )?xe|gui ho so)|"
                r"\bi (?:have )?(?:registered|listed|published) (?:your |the |a )?(?:car|vehicle|owner profile)|"
                r"your (?:car|vehicle|owner application) (?:has been |is |was )?(?:published|approved|registered)")
    for clause in re.split(r"[.!?;,\n]|\b(?:but|however|nhung|tuy nhien)\b", normalize(text).replace("**", "").replace("__", "")):
        # A process condition describes a future step, not an action performed
        # for this customer. An independent success assertion stays checked.
        if re.match(r"\s*(?:[-*•–]\s*)?(?:sau khi|khi|neu|if|when|once|after|until)\b", clause) and not re.search(r"\b(?:minh da|toi da|i (?:have |already )?(?:booked|paid|cancelled|canceled|extended|registered|listed|published))\b", clause):
            continue
        if re.search(r"\b(?:cannot|can't|not|never|chua|khong)\b", clause):
            continue
        if re.search(patterns, clause):
            return True
    return False


def unverified_completed_action(text, tool_results):
    if not claims_completed_action(text):
        return False
    folded = normalize(text)
    # These read-only stages cannot execute a fresh change, regardless of history.
    if re.search(r"\bi (?:have )?(?:booked|cancelled|canceled|paid|extended|registered|listed|published)|\b(?:rental|booking).{0,20}(?:extended|updated|changed)|minh da|your (?:car|vehicle|owner application).{0,25}(?:published|approved|registered)", folded):
        return True
    facts = [tool.data for tool in tool_results if tool.name in {"bookings.detail", "payments.status"}]
    if "payment" in folded or "thanh toan" in folded:
        return not any(fact.get("isConfirmed") is True or fact.get("status") in {"Paid", "Confirmed"} for fact in facts)
    if "cancel" in folded or "huy" in folded:
        return not any(fact.get("status") == "Cancelled" for fact in facts)
    return not any(fact.get("status") in {"Confirmed", "DepositPaid", "InProgress", "Completed"} for fact in facts)


def numeric_tokens(text):
    return {str(int(match.replace(",", "").replace(".", "")))
            for match in re.findall(r"\d+(?:[.,]\d+)*", text)}


def policy_quantity_issues(text, sources, tool_results):
    """Check percentages/licence classes, not list labels or every digit in prose.

    Necessary, not sufficient: the semantic verifier still checks what a number
    applies to and its conditions. General advice cannot invent licence classes.
    """
    evidence = "\n".join(readable_excerpt(source.excerpt) for source in sources)
    evidence += "\n" + json.dumps([tool.data for tool in tool_results], ensure_ascii=False)
    # Duration/clock conditions are checked semantically and by clocks_grounded;
    # treating every '14h' as a duration recreates the old numeric false positives.
    pattern = r"(?<!\w)(\d+(?:[.,]\d+)?)\s*(%)"
    def quantities(value):
        return {(str(Decimal(n.replace(',', '.')).normalize()), unit)
                for n, unit in re.findall(pattern, normalize(value))}
    issues = []
    if sources:
        allowed = quantities(evidence)
        # Public DTO percentages are numeric rather than prose.
        for tool in tool_results:
            for key, value in tool.data.items():
                if key.lower().endswith("percent") and isinstance(value, (int, float)):
                    allowed.add((str(Decimal(str(value)).normalize()), "%"))
        issues.extend("unsupported_quantity:" + n + unit for n, unit in sorted(quantities(text) - allowed))
    # Preserve case on the class code. Lowercasing 'khách hàng để ...'
    # incorrectly turns 'hàng để' into a claim about licence class DE.
    classes = r"\b(?i:hang|class|bang|gplx)\s+(?i:lai\s+xe\s+)?(A[12]?|B[12E]?|C[1E]?|D[12E]?|E|F[BCDE]?)\b"
    claimed = {code.lower() for code in re.findall(classes, unidecode(text))}
    available = {code.lower() for code in re.findall(classes, unidecode(evidence))}
    for tool in tool_results:
        if isinstance(tool.data.get("requiredLicenseClassCode"), str):
            available.add(normalize(tool.data["requiredLicenseClassCode"]))
    issues.extend("unsupported_licence_class:" + code for code in sorted(claimed - available))
    return issues


def support_channel_issues(text, sources):
    """Do not broaden explicit channel eligibility using a general disputes page."""
    allowed = set()
    for source in sources:
        evidence = normalize(readable_excerpt(source.excerpt))
        for match in re.finditer(r"\b(?:kenh\s+)?ticket\b[^.!?\n]{0,70}\b(?:danh cho|for|available to)\b([^.!?\n]{1,80})", evidence):
            scope = match.group(1)
            if re.search(r"\b(khach thue|customers?|renters?)\b", scope):
                allowed.add("customer")
            if re.search(r"\b(chu xe|owners?)\b", scope):
                allowed.add("owner")
    if allowed == {"customer"}:
        for clause in re.split(r"[.!?;\n]", normalize(text)):
            if ("ticket" in clause and re.search(r"\b(chu xe|owners?|ca hai ben|hai ben deu|both parties|everyone)\b", clause)
                    and not re.search(r"\b(khong|chua|not|cannot|can't)\b", clause)):
                return ["ticket_channel_is_for_renters; do_not_extend_it_to_owners_or_merge_it_with_dispute_claims"]
            if "ticket" in clause and re.search(r"\d+\s*(gio|hours?|duong dan|bang chung|links?)", clause):
                return ["ticket_and_dispute_are_different_channels; do_not_attach_dispute_deadlines_or_evidence_limits_to_ticket"]
    return []


def narrative_numbers_grounded(text, tool_results, sources, customer, state=None):
    evidence = {"tools": [tool.data for tool in tool_results], "sources": [source.excerpt for source in sources],
                "filters": (state or {}).get("activeFilters", {}), "period": effective_rental_period(state, tool_results), "customer": customer}
    # Markdown list labels are presentation, not fees/durations/vehicle facts.
    markers = re.compile(r"(?im)^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?(?:(?:bước|buoc|step)[ \t]+)?\d{1,2}[.):：](?:\*\*)?[ \t]+")
    labels = len(markers.findall(text))
    prose = markers.sub("", text)
    if labels:
        prose = re.sub(rf"\b{labels}\s+(?:bước|buoc|steps?)\b", "steps", prose, flags=re.I)
    return numeric_tokens(prose) <= numeric_tokens(json.dumps(evidence, ensure_ascii=False))


def vietnam_datetime(raw):
    parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    zone = timezone(timedelta(hours=7))
    return parsed.replace(tzinfo=zone) if parsed.tzinfo is None else parsed.astimezone(zone)


def effective_rental_period(state, tool_results):
    filters = (state or {}).get("activeFilters", {})
    period = {"startAt": filters.get("startAt") or filters.get("start_date"),
              "endAt": filters.get("endAt") or filters.get("end_date")}
    for tool in tool_results:
        applied = tool.data.get("appliedFilters", {})
        for key, alias in (("startAt", "startDate"), ("endAt", "endDate")):
            period[key] = applied.get(key) or applied.get(alias) or period[key]
    for key in ("startAt", "endAt"):
        proof = (state or {}).get("slotEvidence", {}).get(key, {})
        if period.get(key):
            try:
                local = vietnam_datetime(period[key])
                period[key] = local.isoformat() if proof.get("confirmation") == "Confirmed" and proof.get("precision") != "DateOnly" else local.date().isoformat()
            except ValueError:
                period[key] = str(period[key])[:10]
    return {key: value for key, value in period.items() if value}


def clock_values(text):
    result = set()
    folded = re.sub(r"([Tt]\d{2}:\d{2}(?::\d{2})?)(?:[+-]\d{2}:\d{2}|Z)", r"\1", text)
    folded = re.sub(r"\bUTC[+-]\d{1,2}(?::\d{2})?", "", folded, flags=re.I)
    for match in re.finditer(r"(?<!\d)(\d{1,2})(?::(\d{2})\b|\s*(am|pm)\b|\s*(?:h|gio)\b(?:\s*(sang|chieu|toi))?)", normalize(folded)):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if match.group(3):
            hour = hour % 12 + (12 if match.group(3) == "pm" else 0)
        elif match.group(4) in {"chieu", "toi"} and hour < 12:
            hour += 12
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            result.add((hour, minute))
    return result


def clocks_grounded(text, state, sources, customer):
    allowed = clock_values(customer)
    for source in sources:
        allowed |= clock_values(source.excerpt)
    filters = (state or {}).get("activeFilters", {})
    for key in ("startAt", "endAt"):
        proof = (state or {}).get("slotEvidence", {}).get(key, {})
        if proof.get("confirmation") == "Confirmed" and proof.get("precision") != "DateOnly" and filters.get(key):
            try:
                time = datetime.fromisoformat(str(filters[key]).replace("Z", "+00:00")).astimezone(timezone(timedelta(hours=7)))
                allowed.add((time.hour, time.minute))
            except ValueError:
                pass
    return clock_values(text) <= allowed


def safe_catalog_response(locale, state, tool_results):
    blocked = (state or {}).get("memory", {}).get("blockedFields", [])
    if any(item.get("reason") == "currency" for item in blocked):
        return "What budget would you like to use in VND?" if locale == "en" else "Bạn muốn dùng ngân sách bao nhiêu VND?"
    if any(item.get("field") == "dates" for item in blocked):
        known = (state or {}).get("activeFilters", {})
        if known.get("startAt") and known.get("endAt"):
            return "Which date would you like to change: pickup or return?" if locale == "en" else "Bạn muốn đổi ngày nhận hay ngày trả xe?"
        return "What exact pickup and return dates would you like?" if locale == "en" else "Bạn muốn nhận và trả xe vào những ngày cụ thể nào?"
    period = effective_rental_period(state, tool_results)
    dates = {}
    for key, raw in period.items():
        try:
            parsed = vietnam_datetime(raw)
            dates[key] = parsed.date().isoformat()
            proof = (state or {}).get("slotEvidence", {}).get(key, {})
            if proof.get("confirmation") == "Confirmed" and proof.get("precision") != "DateOnly":
                dates[key] += " " + parsed.strftime("%H:%M")
        except ValueError:
            pass
    if dates.get("startAt") and not dates.get("endAt"):
        return (f"I have kept your pickup date, {dates['startAt']}. What return date would you like?" if locale == "en" else
                f"Mình giữ ngày nhận xe {dates['startAt']}. Bạn muốn trả xe ngày nào?")
    if dates.get("endAt") and not dates.get("startAt"):
        return (f"I have kept your return date, {dates['endAt']}. What pickup date would you like?" if locale == "en" else
                f"Mình giữ ngày trả xe {dates['endAt']}. Bạn muốn nhận xe ngày nào?")
    evidence = (state or {}).get("slotEvidence", {})
    if len(dates) == 2 and evidence.get("startAt", {}).get("confirmation") == "Confirmed" and evidence.get("startAt", {}).get("precision") != "DateOnly" \
            and (evidence.get("endAt", {}).get("confirmation") != "Confirmed" or evidence.get("endAt", {}).get("precision") == "DateOnly"):
        return (f"Pickup is kept at {dates['startAt']} in Vietnam time (UTC+7). What return time would you like on {dates['endAt']}?" if locale == "en" else
                f"Mình giữ lịch nhận xe {dates['startAt']} theo giờ Việt Nam (UTC+7). Bạn muốn trả xe lúc mấy giờ ngày {dates['endAt']}?")
    if len(dates) == 2:
        filters = (state or {}).get("activeFilters", {})
        additions = []
        transmission = filters.get("transmission", "").lower()
        if transmission in {"manual", "automatic"}:
            additions.append(transmission + " transmission" if locale == "en" else "số sàn" if transmission == "manual" else "số tự động")
        budget = filters.get("dailyPriceTo") or filters.get("priceTo")
        if isinstance(budget, (int, float)):
            additions.append((f"a budget up to VND {int(budget)}" if locale == "en" else f"ngân sách tối đa {int(budget)} VND")
                             + (" per day" if locale == "en" else "/ngày") if filters.get("dailyPriceTo") else
                             (f"a trip budget up to VND {int(budget)}" if locale == "en" else f"ngân sách cả chuyến tối đa {int(budget)} VND"))
        else:
            additions.append("no upper budget limit" if locale == "en" else "không giới hạn ngân sách tối đa")
        extra = ", " + ", ".join(additions) if additions else ""
        return (f"The car search uses pickup {dates['startAt']} and return {dates['endAt']}{extra}. "
                "Availability still needs to be checked; your booking has not been changed." if locale == "en" else
                f"Tiêu chí tìm xe giữ ngày nhận {dates['startAt']} và ngày trả {dates['endAt']}{extra}. "
                "Lịch trống vẫn cần kiểm tra; đơn thuê của bạn chưa được thay đổi.")
    return ("Take a look at the cars below. Availability has not been checked yet; choose one and I can check it for your rental dates."
            if locale == "en" else "Bạn xem các xe bên dưới nhé. Mình chưa kiểm tra lịch trống; chọn được chiếc nào, mình sẽ kiểm tra theo ngày bạn thuê.")


def blocked_question_satisfied(text, state):
    blocked = (state or {}).get("memory", {}).get("blockedFields", [])
    folded = normalize(text)
    asking = "?" in text or re.search(r"please (?:provide|specify|tell)|vui long|hay cho|ban cho", folded)
    if any(item.get("reason") == "currency" for item in blocked):
        return bool(asking and re.search(r"vnd|viet nam dong|dong", folded))
    if any(item.get("field") == "dates" for item in blocked):
        return bool(asking and re.search(r"date|pickup|return|ngay|nhan|tra", folded))
    filters = (state or {}).get("activeFilters", {})
    if asking and filters.get("startAt") and not filters.get("endAt") and re.search(r"budget|ngan sach", folded) \
            and not re.search(r"return|end date|tra xe|ngay tra", folded):
        return False
    return True


def unverified_vehicle_availability(text, tool_results):
    vehicles = [tool.data for tool in tool_results if tool.name.startswith("vehicles.")]
    if not vehicles:
        return False
    checked = all(data.get("availabilityChecked") is True and data.get("lookupStatus") != "unavailable"
                  for data in vehicles)
    return not checked and claims_availability(text)


def money_mentions(text, *, with_spans=False):
    result = [] if with_spans else set()
    pattern = r"(?:(?P<before>VND|USD|EUR|GBP|[$€£₫])\s*(?P<a>\d[\d.,]*)|(?P<b>\d[\d.,]*)\s*(?P<after>VND|USD|EUR|GBP|dong|đồng|₫|€|£|\$))"
    for match in re.finditer(pattern, text, re.IGNORECASE):
        currency = (match.group("before") or match.group("after")).upper()
        currency = {"₫": "VND", "DONG": "VND", "ĐỒNG": "VND", "$": "USD", "€": "EUR", "£": "GBP"}.get(currency, currency)
        amount = (match.group("a") or match.group("b")).replace(",", "").replace(".", "").rstrip(".,")
        if with_spans:
            result.append((currency, amount, match.start(), match.end()))
        else:
            result.add((currency, amount))
    return result


def tool_money(value):
    result = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"appliedFilters", "activeFilters", "filters", "state", "requirements", "requestedFilters"}:
                continue  # Customer constraints are never authoritative prices.
            monetary = re.search(r"price|amount|fee|rentaldiscount|promotiondiscount", key, re.I) or key.lower() in {"rental", "total", "deposit"}
            if monetary and not re.search(r"percent|count|days", key, re.I) and isinstance(item, (int, float)) and not isinstance(item, bool):
                result.add(("VND", str(int(item))))
            result.update(tool_money(item))
    elif isinstance(value, list):
        for item in value:
            result.update(tool_money(item))
    return result


def prices_grounded(text, tool_results, sources, customer, state=None):
    allowed = tool_money([tool.data for tool in tool_results])
    for source in sources:
        allowed |= money_mentions(source.excerpt)
    budgets = money_mentions(customer)
    filters = (state or {}).get("activeFilters", {})
    for key in ("priceFrom", "priceTo", "dailyPriceTo", "min_price", "max_price", "budget"):
        if isinstance(filters.get(key), (int, float)):
            budgets.add(("VND", str(int(filters[key]))))
    # A customer's budget can be restated only as a constraint, never as a quote.
    for clause in re.split(r"(?<=[.!?;])\s+|\n", text):
        for currency, amount, start, _ in money_mentions(clause, with_spans=True):
            pair = (currency, amount)
            if pair in allowed:
                continue
            prefix = normalize(clause[max(0, start - 100):start])
            budget_at = max((match.start() for match in re.finditer(r"\b(?:budget|ngan sach|gioi han chi|han muc)\b", prefix)), default=-1)
            quote_at = max((match.start() for match in re.finditer(r"\b(?:costs?|priced?|rate|quote|gia|bao gia|tong tien)\b", prefix)), default=-1)
            if pair not in budgets or budget_at < 0 or quote_at > budget_at:
                return False
    return True
