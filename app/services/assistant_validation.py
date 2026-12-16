"""Bounded validation diagnostics and retry instructions without generated content."""
from pydantic import ValidationError

from app.schemas.assistant import Plan, RentalSlotUpdate, RentalUpdate, ToolCall


_PLAN_FIELDS = frozenset(
    label for model in (Plan, ToolCall, RentalUpdate, RentalSlotUpdate)
    for name, field in model.model_fields.items() for label in (name, field.alias)
)

# The message prefix comes from a validator. Never include its free-form suffix.
_FEEDBACK = {
    "Active rental plan requires": "EXPLICIT_INTENT_REQUIRED: classify the latest request. Only continuing the known rental uses BOOKING_REQUEST with the selected ID.",
    "Booking request requires": "BOOKING_LOOKUP_REQUIRED: use vehicles.detail for a known selection, vehicles.search for an unseen name or CLARIFICATION for ambiguous selection.",
    "Vehicle search intent requires": "MISSING_CATALOG_LOOKUP: VEHICLE_SEARCH requires vehicles.search. Put the requested name in keyword.",
    "Unsupported tool arguments": "INVALID_TOOL_ARGUMENTS: for named vehicles use vehicles.search with keyword, never a model or vehicle ID field.",
    "Unproven seat count": "INVENTED_SEAT_FILTER: omit seatCount unless supported by a customer requirement or active filter.",
    ("Unrecognized vehicle category", "Unsupported structured vehicle filter"): "UNRECOGNIZED_FILTER: normalize a known alias or use CLARIFICATION. Keep soft preferences in query.",
    "Catalog filter disagrees": "CATALOG_FILTER_EVIDENCE: match the latest explicit requirement to its filter and retain unchanged state.",
    ("Evidence must", "Rental slot evidence"): "INVALID_EVIDENCE: quote an exact latest-message substring for each changed field. Omit unchanged slots.",
    "Entities must preserve": "STATE_PATCH_MISMATCH: construct full entities from supplied state plus exactly context_updates.",
    "Car reference must": "UNTRUSTED_CAR_ID: use only supplied focus_car_id/shown_cars IDs in display order.",
    "Vehicle information requires": "WRONG_FACT_SOURCE: CAR_INFORMATION uses GET_CAR_DETAILS for a known ID or SEARCH_CARS when no ID exists.",
}


def validation_feedback(exc, *, plan=False):
    """Locations of forbidden extras can contain arbitrary model-generated keys."""
    issues = []
    hints = []
    if isinstance(exc, ValidationError):
        for error in exc.errors(include_input=False, include_url=False)[:6]:
            location = [key if isinstance(key, int) or key in _PLAN_FIELDS else "*"
                        for key in error["loc"]] if plan else []
            issues.append({"type": error["type"], "loc": location})
            message = str((error.get("ctx") or {}).get("error", ""))
            hint = next((text for prefix, text in _FEEDBACK.items() if message.startswith(prefix)), None)
            if plan and hint:
                # The code comes only from the static hints above, never a
                # validator message suffix containing customer/model content.
                issues[-1]["reason"] = hint.split(":", 1)[0]
            if plan and error["type"] == "extra_forbidden" and location[:1] in (["rentalUpdate"], ["rental_update"]):
                hint = "Use rentalUpdate only for changed trip slots. Search unseen vehicle names with vehicles.search and keyword."
            if plan and location[:1] in (["rentalUpdate"], ["rental_update"]) and location[-1:] == ["evidence"]:
                hint = "Each changed rental slot needs a nonempty exact substring of the latest user message as evidence. Omit unchanged slot objects entirely."
            if hint and hint not in hints:
                hints.append(hint)
    if not issues:
        issues.append({"type": "schema_or_state_mismatch", "loc": []})
    reasons = [issue["type"] + " at " + (".".join(map(str, issue["loc"])) or "root") for issue in issues]
    return issues, "Repair the previous JSON response. " + ". ".join(reasons + hints) + " Preserve unchanged state and use only supplied evidence."
