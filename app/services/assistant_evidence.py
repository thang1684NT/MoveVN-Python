"""Small, source-bound policy contexts and cross-service verification receipts."""
import hashlib
import re
from datetime import datetime, timezone

from app.services.policy_query import TOPICS, normalize
from app.services.assistant_knowledge import knowledge_topic, standalone_knowledge_query
from app.services.cms_evidence import readable_excerpt


def policy_families(text):
    folded = normalize(text)
    # Related terms stay together: a refund exception may live in a deposit chunk.
    families = ({0, 4, 8, 10}, {1, 2, 3}, {5, 6, 7}, {9, 11, 12}, {13}, {14})
    topics = {i for i, (pattern, _) in enumerate(TOPICS) if re.search(pattern, folded)}
    return {i for i, members in enumerate(families) if topics & members}


def simple_policy_query(request):
    if request.history[-1].role != "user":
        return None
    text = request.history[-1].content.strip()
    if query := standalone_knowledge_query(text):
        return query
    folded = normalize(text)
    if len(text) > 500 or not policy_families(text) or len(policy_families(text)) > 1:
        return None
    memory = (request.state or {}).get("memory") or {}
    if not isinstance(memory, dict):
        return None
    # An explicit standalone policy question is independent of an old search's
    # pending dates/budget. Referential questions still need the semantic planner.
    if re.search(r"\b(cai do|viec do|nhu tren|xe nay|xe do|that one|this vehicle|what about that)\b", folded):
        return None
    if re.search(r"\b(tim|find|search|so sanh|compare|goi y|recommend|co xe|con xe|xe nao|available|availability|gia xe|gia thue|bao gia|quote|dat xe|book|my booking|don cua toi|trang thai|status|huy don|huy giup|huy ho|giup toi huy|please cancel|cancel my|cancel booking|thanh toan ho|pay my)\b|(?:don|booking|xe)\s*#?\s*\d+|\d{1,2}[/\-]\d{1,2}", folded):
        return None
    if re.search(r"\b(promotions?|discounts?|promo|khuyen mai|ma giam gia|uu dai|bookings?|don thue|giup toi|giup minh|ho toi|ho minh|doi xe|today|tomorrow|tonight|weekend|hom nay|ngay mai|cuoi tuan)\b", folded):
        return None
    if not re.search(r"\b(chinh sach|quy dinh|dieu kien|thu tuc|policy|policies|rules|requirements|what|which|how|can i|do i|co can|can gi|can mang|giay to gi|bao nhieu|the nao|nhu nao|lam gi|giai quyet|xu ly|khong|khong a)\b|\?", folded):
        return None
    return text


def selected_sources(request):
    query = simple_policy_query(request) if not request.tool_results else None
    guide_topic = knowledge_topic(query or "")
    matching = [source for source in request.sources if knowledge_topic(source.title) == guide_topic] if guide_topic else []
    if matching:
        identities = {(source.id, source.version) for source in matching}
        request_sources = [source for source in request.sources if (source.id, source.version) in identities
                           or knowledge_topic(source.title) == guide_topic
                           or knowledge_topic(readable_excerpt(source.excerpt)) == guide_topic]
    else:
        request_sources = request.sources
    wanted = policy_families(query) if query else set()
    relevant = [s for s in request_sources if wanted & policy_families(s.title + " " + s.excerpt + " " + (s.policy_key or ""))]
    identities = {(s.id, s.version) for s in relevant}
    keys = {s.policy_key for s in relevant if s.policy_key}
    seen, result = set(), []
    for source in request_sources:
        families = policy_families(source.title + " " + source.excerpt + " " + (source.policy_key or ""))
        if relevant and families and not wanted & families and (source.id, source.version) not in identities and source.policy_key not in keys:
            continue
        identity = (source.id, source.version, source.excerpt, source.policy_scope, source.content_hash,
                    source.effective_from_utc, source.effective_to_utc, source.supersedes_page_id)
        if identity not in seen:
            seen.add(identity)
            result.append(source)
    return result


def source_context(source):
    # Keep the entire excerpt and applicability metadata. Transport/audit fields
    # (slug, hash, retrieval time, chunk ID) are held by the server, not the model.
    fields = ("id", "version", "title", "contentType", "excerpt", "policyScope", "effectiveFromUtc", "effectiveToUtc", "supersedesPageId")
    payload = source.model_dump(by_alias=True, exclude_none=True)
    payload["excerpt"] = readable_excerpt(source.excerpt)
    return {key: payload[key] for key in fields if key in payload}


def source_groups(sources):
    groups = []
    for source in sources:
        ids, keys = {(source.id, source.version)}, {source.policy_key} if source.policy_key else set()
        intersecting = [group for group in groups if ids & group[0] or keys & group[1]]
        for group in intersecting:
            ids |= group[0]
            keys |= group[1]
            groups.remove(group)
        groups.append((ids, keys))
    return [ids for ids, _ in groups]


def verification_digest(content, sources, question=""):
    """v1: length-prefixed UTF-8 fields; the C# adapter uses the same format.

    Source order is irrelevant. Excerpts, page versions and policy hashes are
    bound, so neither another answer nor a newer policy can reuse this receipt.
    """
    fields = ["movevn-policy-v2", question, content] if question else ["movevn-policy-v1", content]
    def date_field(value):
        if not value:
            return ""
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        date = date.replace(tzinfo=date.tzinfo or timezone.utc).astimezone(timezone.utc)
        return date.strftime("%Y-%m-%dT%H:%M:%S") + f".{date.microsecond // 1000:03d}Z"
    for source in sorted(sources, key=lambda s: (s.id, s.version, s.excerpt, s.content_hash or "")):
        fields.extend((str(source.id), str(source.version), source.excerpt, source.content_hash or "",
                       source.policy_key or "", source.policy_scope or "", source.content_type or "",
                       date_field(source.effective_from_utc), date_field(source.effective_to_utc),
                       str(source.supersedes_page_id) if source.supersedes_page_id is not None else ""))
    digest = hashlib.sha256()
    for field in fields:
        value = field.encode("utf-8")
        digest.update(str(len(value)).encode("ascii") + b":" + value)
    return digest.hexdigest()
