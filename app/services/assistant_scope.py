"""Shared scope for legacy and native assistants: general advice vs platform commitments."""
import re

from app.services.policy_query import normalize

ADVICE_RULES = """
Vehicle and rental-related general advice is in scope: choosing a vehicle, explaining
specifications, trip preparation, energy economy and initial breakdown/accident guidance.
Use general knowledge for that advice; CMS evidence is not required for every helpful
sentence. Keep advice conditional when the situation is unclear, prioritize immediate
safety for incidents, ask one relevant question and offer owner/support/roadside help.
Do not diagnose a fault with certainty from a short message or prescribe hazardous repairs.
Platform-specific prices, availability, eligibility, fees, refunds, liability, insurance,
support contacts and completed actions still require supplied authoritative evidence.
Do not state legal requirements, fines or who pays without evidence. Do not output any
telephone/emergency number unless it is supplied by a source/tool, even from memory.
For mixed questions, answer the general part even if the MoveVN-specific part is unverified;
clearly state which platform detail needs confirmation. Stay within vehicles and rentals.
Answer the LATEST user question. Use history only to resolve a reference or continuation;
an earlier payment, listing or rental question must not replace a new incident question.
"""


def standalone_advice(text):
    """Conservative shortcut; ambiguous, mixed and policy requests keep semantic planning."""
    text = normalize(text)
    if len(text) > 500 or re.search(r"\b(movevn|chinh sach|quy dinh|boi thuong|trach nhiem|ai tra|ai chiu|chi phi|bao hiem|policy|refund|liable|liability|insurance|who pays|fee|cost|tim xe|find a car)\b", text):
        return False
    incident = r"tai nan|chet may|thung lop|no lop|xe bi hong|xe gap su co|car breaks? down|car broke down|breakdown|flat tyre|flat tire|accident"
    question = r"lam gi|lam sao|the nao|nhu nao|xu ly|huong dan|how|what|should|help|\?|^(?:khi )?(?:xe|car|my car|vehicle)\b"
    return bool(re.search(incident, text) and re.search(question, text))


def platform_policy_claim(text):
    """A GENERAL_ADVICE route is not permission to fabricate MoveVN commitments."""
    text = normalize(text)
    for clause in re.split(r"[.!?;\n]", text):
        if re.search(r"\b(hotline|emergency number|so cuu ho|so dien thoai|goi|call)\b.{0,45}\b\d{3,}\b", clause):
            return True
        if (re.search(r"\b(movevn|nen tang|he thong|platform)\b", clause) and re.search(
                r"\b(coc|hoan|phi|boi thuong|bao hiem|trach nhiem|bat buoc|yeu cau|deposit|refund|fees?|insurance|liability|required|must)\b", clause)
                or re.search(r"\b(ban (?:se )?duoc|you (?:will|are entitled to)|we (?:will|cover))\b.{0,80}\b(hoan|boi thuong|refund|reimburse|insurance)\b", clause)):
            return True
    return False


def platform_question(text):
    text = normalize(text)
    return bool(re.search(r"\b(movevn|dat xe|dang xe|chu xe|dang ky|thanh toan|hop dong|coc|hoan tien|boi thuong|trach nhiem|bao hiem|bang lai|giay phep|ai chiu|ai tra|policy|refund|deposit|insurance|liability|book(?:ing)?|payment|licen[cs]e)\b", text))
