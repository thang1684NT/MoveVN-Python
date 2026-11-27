"""Bilingual topic expansion for lexical fallback; never manufactures policy facts."""
import re
import unicodedata


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
                   if unicodedata.category(c) != "Mn")


TOPICS = (
    (r"\b(deposits?|coc)\b", "deposit đặt cọc thế chấp"),
    (r"\b(documents?|paperwork|passport|giay to|ho chieu)\b", "required documents giấy tờ hộ chiếu"),
    (r"\b(licen[cs]es?|idp|bang lai|gplx)\b", "driver license bằng lái giấy phép lái xe quốc tế"),
    (r"\b(foreign|overseas|international|nuoc ngoai|quoc te)\b", "foreign international nước ngoài quốc tế"),
    (r"\b(cancel(?:lation|led|ing)?|refunds?|huy|hoan tien)\b", "cancellation refund hủy hoàn tiền"),
    (r"\b(delivery|deliver|giao xe)\b", "vehicle delivery giao nhận xe tận nơi"),
    (r"\b(pickup|pick up|nhan xe)\b", "pickup nhận xe"),
    (r"\b(return|drop off|tra xe)\b", "return trả xe"),
    (r"\b(payments?|pay|thanh toan)\b", "payment thanh toán"),
    (r"\b(insurance|bao hiem)\b", "insurance bảo hiểm"),
    (r"\b(fees?|charges?|phi)\b", "fee phí phụ thu"),
    (r"\b(disputes?|complaints?|tranh chap|khieu nai)\b", "dispute complaint tranh chấp khiếu nại"),
    (r"\b(incident|accident|damage|breakdown|su co|tai nan|hu hong)\b", "incident accident damage sự cố tai nạn hư hỏng"),
    (r"\b(hotline|contact|support|lien he|ho tro)\b", "contact hotline support liên hệ hỗ trợ"),
    (r"\b(noi quy|quy che|quy dinh|dieu khoan|rules?|regulations?)\b", "rules regulation policy nội quy quy chế quy định điều khoản"),
)


def expand_policy_query(query):
    folded = normalize(query)
    additions = [terms for pattern, terms in TOPICS if re.search(pattern, folded)]
    return query + (" " + " ".join(additions) if additions else "")


def policy_terms(query):
    stop = set("toi ban minh la va cua cho co khong gi nao ve voi can hay duoc mot the a an is are do does i my what how to for of and".split())
    return list(dict.fromkeys(term for term in re.findall(r"[a-z0-9]+", normalize(expand_policy_query(query)))
                             if len(term) > 1 and term not in stop))[:64]
