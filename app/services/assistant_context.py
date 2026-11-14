"""Literal conversation evidence and server references, never inferred booking state."""

REFERENCE_FIELDS = frozenset("id brandName modelName vehicleName pricePerDay totalDynamicPrice rentalDays page hasMore observedAt".split())
FILTER_FIELDS = frozenset("keyword type province district priceFrom priceTo dailyPriceTo startAt endAt startDate endDate seatCount seatsMin transmission fuelType page sortBy brandId modelId".split())
SOCIAL = frozenset(("hello", "hi", "hey", "alo", "xin chào", "chào bạn", "xin chao", "chao ban", "cảm ơn", "cam on", "thanks", "thank you"))


def _reference(value):
    if not isinstance(value, dict) or not isinstance(value.get("data"), dict):
        return None
    name, data = value.get("name"), value["data"]
    if not isinstance(name, str) or not name.startswith(("vehicles.", "bookings.")):
        return None
    def card(item):
        return {key: field[:160] if isinstance(field, str) else field for key, field in item.items()
                if key in REFERENCE_FIELDS and isinstance(field, (str, int, float, bool))}
    projected = card(data)
    if isinstance(data.get("items"), list):
        # Retain original ordinal positions, including items four and five.
        projected["items"] = [dict(card(item), displayedIndex=index + 1) for index, item in enumerate(data["items"][:20]) if isinstance(item, dict)]
    if isinstance(data.get("appliedFilters"), dict):
        projected["appliedFilters"] = {key: field for key, field in data["appliedFilters"].items()
            if key in FILTER_FIELDS and (field is None or isinstance(field, (str, int, float, bool)))}
    return {"name": name, "data": projected}


def history_views(items):
    """Separate typed server references before disposable assistant prose is compacted."""
    history, reference_turns = [], []
    for item in items:
        dumped = item.model_dump(by_alias=True, exclude_none=True)
        refs, period = dumped.pop("references", None), dumped.pop("rentalPeriod", None)
        if item.role == "assistant" and (refs is not None or period):
            projected = [result for value in refs or [] if (result := _reference(value)) is not None]
            turn = {"historicalOnly": True, "references": projected}
            for key in ("messageId", "receivedAt"):
                if key in dumped:
                    turn[key] = dumped[key]
            if period:
                turn["unconfirmedRentalPeriod"] = period
            if projected or period:
                reference_turns.append(turn)
            # Legacy direct providers still receive inline references from C#.
            # The Python path already has the typed copy and avoids duplicating it.
            if dumped["content"].startswith("Historical context only; recheck live facts:"):
                dumped["content"] = dumped["content"].split(" Resource references:", 1)[0]
        history.append(dumped)
    selected = reference_turns[-8:]
    last_search = next((turn for turn in reversed(reference_turns) if any(ref["name"] == "vehicles.search" for ref in turn["references"])), None)
    if last_search and last_search not in selected:
        selected = [last_search] + selected[-7:]
    return history, selected


def last_assistant_turn(history):
    item = next((item for item in reversed(history) if item["role"] == "assistant"), None)
    if not item:
        return None
    content = item["content"]
    if len(content) > 1500:
        content = content[:700] + "\n[...omitted assistant prose...]\n" + content[-700:]
    return {**item, "content": content, "historicalOnly": True}


def trim_history(context, key="history", *, assistant_only=False):
    history = context[key]
    disposable = next((index for index, item in enumerate(history[:-1]) if item["role"] == "assistant"), None)
    if disposable is not None:
        history.pop(disposable)
        return True
    if assistant_only or len(history) <= 1:
        return False
    # Literal turns backing the current reducer state outrank unrelated chatter.
    # Read only server state provenance, never IDs suggested in customer prose.
    state = context.get("state") or {}
    evidence = state.get("slotEvidence", {}) if isinstance(state, dict) else {}
    source_ids = {entry.get("sourceMessageId") for entry in evidence.values()
                  if isinstance(entry, dict) and entry.get("origin") == "user_provided" and entry.get("sourceMessageId")} if isinstance(evidence, dict) else set()
    protected = {index for index, item in enumerate(history[:-1]) if item.get("messageId") in source_ids}
    # Also retain a short initial request and recent replies when there is room.
    # When forced to discard customer text, disclose the loss to the model.
    anchor = next((index for index, item in enumerate(history[:-1]) if item["role"] == "user"
        and len(item["content"]) <= 2000 and item["content"].strip().casefold().strip("!?. ") not in SOCIAL), None)
    recent = set(range(max(0, len(history) - 5), len(history) - 1))
    candidates = list(range(len(history) - 1))
    removable = min(candidates, key=lambda index: (index in protected, index in recent, index == anchor, index))
    history.pop(removable)
    context["omittedCustomerTurns"] = context.get("omittedCustomerTurns", 0) + 1
    return True


def trim_reference_turns(context):
    turns = context.get("historicalReferences", [])
    if len(turns) <= 1:
        return False
    latest_search = next((index for index in range(len(turns) - 1, -1, -1)
        if any(ref["name"] == "vehicles.search" for ref in turns[index]["references"])), None)
    removable = next((index for index in range(len(turns) - 1) if index != latest_search), None)
    if removable is None:
        return False
    turns.pop(removable)
    return True


def trim_reference_details(context):
    """Drop stale display/price metadata before dropping a referenced car identity.

    IDs, displayedIndex, model names and customer constraints remain intact.
    This is a context-size repair, never a change to catalog facts or state.
    """
    disposable = []
    for turn in context.get("historicalReferences", []):
        for ref in turn["references"]:
            data = ref["data"]
            for card in [data, *data.get("items", [])]:
                for key in ("vehicleName", "pricePerDay", "totalDynamicPrice", "rentalDays", "observedAt"):
                    if key in card:
                        disposable.append((len(str(card[key])), card, key))
    if not disposable:
        return False
    _, card, key = max(disposable, key=lambda candidate: candidate[0])
    del card[key]
    return True
