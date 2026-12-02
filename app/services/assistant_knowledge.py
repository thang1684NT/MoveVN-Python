"""Route public how-to questions to knowledge, never to a business mutation."""
import re

from app.services.policy_query import normalize


QUERIES = {
    "vehicle_listing": "hướng dẫn đăng xe cho thuê tạo tin đăng giấy tờ xe kiểm duyệt vehicle listing",
    "owner_onboarding": "đăng ký trở thành chủ xe điều kiện tài khoản xác minh ngân hàng owner registration",
    "rental_process": "hướng dẫn quy trình đặt xe thuê xe khách thuê rental booking process",
}


def knowledge_topic(text):
    text = normalize(text)
    if re.search(r"\b(?:dang(?: (?:ky|ki))? xe|dang tin(?: cho thue)?|giay to xe|kiem duyet xe|vehicle listing|car listing|list(?:ing)? (?:a |my |your )?(?:car|vehicle)|add (?:a |my |your )?vehicle)\b", text):
        return "vehicle_listing"
    if re.search(r"\b(?:chu xe|car owner|vehicle owner|host)\b", text) and re.search(r"\b(?:dang (?:ky|ki)|tro thanh|lam chu xe|tong quan|register|registration|become|onboarding|overview|sign up)\b", text):
        return "owner_onboarding"
    if re.search(r"\b(?:quy trinh (?:thue|dat)|(?:huong dan|cach) (?:dat|thue) xe|(?:thue|dat) xe.*(?:buoc|can lam)|rental (?:process|steps)|booking (?:process|guide)|how (?:do i|to) (?:rent|book))\b", text):
        return "rental_process"
    return None


def standalone_knowledge_query(text):
    folded = normalize(text)
    topic = knowledge_topic(text)
    if not topic or len(text) > 500 or not re.search(r"\b(?:huong dan|quy trinh|thu tuc|cach|buoc|can lam|the nao|nhu nao|lam sao|how|steps?|process|procedure)\b", folded):
        return None
    # Instructions on using the product do not authorize performing the action.
    # Mixed catalog/current-booking requests continue through the semantic planner.
    if re.search(r"\b(?:tim xe|tim giup|find|search|so sanh|compare|goi y|recommend|co xe|con xe|xe nao|lich trong|available|availability|gia xe|bao gia|quote|my booking|don cua toi|trang thai|status|huy don|huy giup|huy ho|dang giup|dang ho|dat giup|dat ho|giup toi dang|cancel my|pay my|khuyen mai nao|promotions?)\b|(?:don|booking|xe)\s*#?\s*\d+|\d{1,2}[/\-]\d{1,2}", folded):
        return None
    return QUERIES[topic]
