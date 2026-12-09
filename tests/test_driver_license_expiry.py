from app.schemas.requests import DriverLicenseVerificationRequest
from app.services.driver_license_service import DriverLicenseService
from app.services.ocr_service import OcrLine

import pytest


def _build_response(lines: list[str]):
    service = DriverLicenseService()
    request = DriverLicenseVerificationRequest(frontImageUrl="uploaded-file")
    return service.build_response_from_lines(
        request,
        [OcrLine(text, 0.9) for text in lines],
    )


@pytest.mark.parametrize(
    ("line", "expected_date"),
    [
        ("Có giá trị đến: 15/07/2030", "15/07/2030"),
        ("Có giá trị đến ngày 15/07/2030", "15/07/2030"),
        ("Giá trị đến: 15/07/2030", "15/07/2030"),
        ("Hạn đến: 15/07/2030", "15/07/2030"),
        ("Ngày hết hạn: 15/07/2030", "15/07/2030"),
        ("Hết hạn: 15-07-2030", "15/07/2030"),
        ("Hạn sử dụng: 15.07.2030", "15/07/2030"),
        ("Expiration date: 15/07/2030", "15/07/2030"),
        ("Date of expiry: 15/07/2030", "15/07/2030"),
        ("Expiry: 15/07/2030", "15/07/2030"),
        ("Expires: 2030-07-15", "15/07/2030"),
        ("Valid until: 2030/07/15", "15/07/2030"),
        ("Co gia tri den 15/07/2030", "15/07/2030"),
        ("CÃ³ giÃ¡ trá»‹ Ä‘áº¿n: 15/07/2030", "15/07/2030"),
    ],
)
def test_expiry_date_is_extracted(line: str, expected_date: str) -> None:
    response = _build_response(["GIẤY PHÉP LÁI XE", "Hạng: B", line])

    assert response.extracted.expiry_date == expected_date
    assert response.extracted.expiry_status == "FixedDate"


@pytest.mark.parametrize(
    "lines",
    [
        ["GIẤY PHÉP LÁI XE", "Hạng: B", "Ngày hết hạn", "15/07/2030"],
        ["GIẤY PHÉP LÁI XE", "Hạng: B", "Có giá trị đến:", "15/07/2030"],
        ["GIẤY PHÉP LÁI XE", "Hạng: B", "Có giá trị đến", "ngày 15/07/2030"],
    ],
)
def test_expiry_label_and_date_can_be_on_separate_lines(lines: list[str]) -> None:
    response = _build_response(lines)

    assert response.extracted.expiry_date == "15/07/2030"
    assert response.extracted.expiry_status == "FixedDate"


@pytest.mark.parametrize(
    "line",
    [
        "Có giá trị đến: Không thời hạn",
        "Không thời hạn",
        "Không có thời hạn",
        "Vô thời hạn",
        "Unlimited",
        "KhÃ´ng thá»\u009di háº¡n",
    ],
)
def test_unlimited_expiry_status_is_recognized(line: str) -> None:
    response = _build_response(["GIẤY PHÉP LÁI XE", "Hạng: A1", line])

    assert response.extracted.expiry_date == "Không thời hạn"
    assert response.extracted.expiry_status == "Unlimited"


def test_invalid_expiry_date_is_ignored() -> None:
    response = _build_response(
        ["GIẤY PHÉP LÁI XE", "Hạng: B", "Có giá trị đến: 31/02/2030"]
    )

    assert response.extracted.expiry_date is None
    assert response.extracted.expiry_status is None


def test_birth_and_issue_dates_are_not_mistaken_for_expiry() -> None:
    response = _build_response(
        [
            "GIẤY PHÉP LÁI XE",
            "Hạng: B",
            "Ngày sinh: 01/01/1990",
            "Ngày cấp: 01/02/2025",
        ]
    )

    assert response.extracted.expiry_date is None
    assert response.extracted.expiry_status is None


def test_issue_date_is_still_extracted_before_legacy_rule_uses_it() -> None:
    response = _build_response(
        [
            "GIẤY PHÉP LÁI XE",
            "Hạng: A1",
            "Ngày cấp: 01/02/2025",
            "Có giá trị đến: 01/02/2035",
        ]
    )

    assert response.extracted.issue_date == "01/02/2025"
    assert response.extracted.expiry_date == "01/02/2035"
