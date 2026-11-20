"""Defense in depth at the model boundary; authoritative business data is unchanged."""
import re
import unicodedata


def normalized_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", key).lower())


PRIVATE_FIELDS = {
    "apikey", "apisecret", "jwtkey", "jwtsecret", "password", "smtppassword", "secret",
    "authorization", "accesstoken", "refreshtoken", "token", "confirmtoken", "checksumkey",
    "encryptionkey", "dbconnection", "mongoconnection", "connectionstring", "privatekey",
    "checkouturl", "qrcode", "email", "emailaddress", "phone", "phonenumber", "mobilephone",
    "customername", "fullname", "firstname", "lastname", "mobilenumber", "contactnumber",
    "licenseplate", "pickupaddress", "returnaddress", "address", "bankaccount", "bankaccountnumber",
    "pickuplatitude", "pickuplongitude", "returnlatitude", "returnlongitude",
    "customernote", "nationalid", "cccd", "identitynumber", "driverlicensenumber",
}


def is_private_field(key: str) -> bool:
    value = normalized_key(key)
    return value in PRIVATE_FIELDS or value.endswith(("password", "apikey", "secret", "privatekey", "checksumkey", "accesstoken", "refreshtoken", "resttoken"))


def redact_text(value: str) -> str:
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", value)
    value = re.sub(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", "[REDACTED_EMAIL]", value)
    value = re.sub(r"(?<!\w)(?:\+84|0084|0)(?:[ .-]?\d){8,10}(?!\d)", "[REDACTED_PHONE]", value)
    value = re.sub(r"(?i)\b(?:cccd|cmnd|căn cước|passport|hộ chiếu|số gplx|bank account)\s*(?:là|[:=])?\s*[a-z0-9-]{6,20}\b", "[REDACTED_IDENTITY]", value)
    value = re.sub(r"(?i)\b(?:địa chỉ nhà|địa chỉ nhận|địa chỉ trả|home address|pickup address|return address|họ và tên|họ tên|tên tôi là|tên mình là)\s*[:=]?\s*[^;\n.!?]+", "[REDACTED_PERSONAL]", value)
    value = re.sub(r"(?i)\b(?:api[_ -]?key|api[_ -]?secret|password|secret|token|jwt[_ -]?key|checksum[_ -]?key|encryption[_ -]?key)\s*[:=]\s*[^\s;,]+", "[REDACTED_SECRET]", value)
    value = re.sub(r"(?i)\bBearer\s+[a-z0-9._~+/=-]+", "Bearer [REDACTED]", value)
    value = re.sub(r"\beyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+", "[REDACTED_TOKEN]", value)
    value = re.sub(r"(?i)(mongodb(?:\+srv)?|postgres(?:ql)?)://[^\s]+", "[REDACTED_CONNECTION]", value)
    return value


def redact_context(value):
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_context(item) for item in value]
    if isinstance(value, dict):
        return {key: redact_context(item) for key, item in value.items() if not is_private_field(key)}
    return value
