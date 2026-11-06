"""Policy eligibility and explicit lineage. Timestamps never imply precedence."""
from datetime import datetime, timezone
import hashlib

from app.services.ai_task_executor import AssistantError


def instant(value):
    if not value:
        return None
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("Timezone required")
        return parsed.astimezone(timezone.utc)
    except (ValueError, TypeError, AttributeError) as exc:
        raise AssistantError("AI_INVALID_SOURCE") from exc


def eligible_policies(documents, now=None):
    now = now or datetime.now(timezone.utc)
    eligible = []
    for doc in documents:
        if not doc.get("is_active", True) or doc.get("status", "PUBLISHED") != "PUBLISHED":
            continue
        start, end = instant(doc.get("effective_from_utc")), instant(doc.get("effective_to_utc"))
        if start and end and end <= start:
            raise AssistantError("AI_INVALID_SOURCE")
        if (start and start > now) or (end and end <= now):
            continue
        eligible.append(doc)
    by_id = {doc["id"]: doc for doc in eligible}
    superseded = set()
    for doc in eligible:
        target = by_id.get(doc.get("supersedes_page_id"))
        if target is None:
            continue
        if target["id"] == doc["id"] or (target.get("policy_key"), target.get("policy_scope") or "public") != (doc.get("policy_key"), doc.get("policy_scope") or "public"):
            raise AssistantError("AI_POLICY_CONFLICT")
        seen = {doc["id"]}
        current = target
        while current:
            if current["id"] in seen:
                raise AssistantError("AI_POLICY_CONFLICT")
            seen.add(current["id"])
            current = by_id.get(current.get("supersedes_page_id"))
        superseded.add(target["id"])
    return [doc for doc in eligible if doc["id"] not in superseded]


def assert_no_policy_conflicts(documents, relevant_ids):
    groups = {}
    for doc in documents:
        key = (doc.get("policy_key") or "").strip()
        if key:
            groups.setdefault((key, doc.get("policy_scope") or "public"), set()).add(doc["id"])
    if any(len(ids) > 1 and ids.intersection(relevant_ids) for ids in groups.values()):
        raise AssistantError("AI_POLICY_CONFLICT")


def hit_metadata(doc, excerpt, number=0):
    result = {name: doc.get(name) for name in (
        "policy_key", "policy_scope", "effective_from_utc", "effective_to_utc", "supersedes_page_id", "content_hash") if doc.get(name) is not None}
    # Legacy documents keep their original response shape. V3 evidence has stable provenance.
    if result:
        result["content_hash"] = result.get("content_hash") or hashlib.sha256(doc["content"].encode()).hexdigest().upper()
        digest = hashlib.sha256(excerpt.encode()).hexdigest()[:16]
        result["chunk_id"] = f"{doc['id']}:{doc['version']}:{number}:{digest}"
    return result
