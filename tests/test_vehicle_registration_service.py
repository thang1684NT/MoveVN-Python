import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.schemas.common import Recommendation, VehicleType
from app.schemas.requests import VehicleRegistrationVerificationRequest
from app.services.ocr_service import OcrLine, OcrProcessingError
from app.services.ocr_space_service import OcrSpaceService
from app.services.vehicle_registration_service import VehicleRegistrationService


client = TestClient(app)


def test_vehicle_registration_swagger_uses_accepted_form_field_names() -> None:
    operation = client.get("/openapi.json").json()["paths"]["/verify/vehicle-registration"]["post"]
    schema_name = operation["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"].split("/")[-1]
    schema = app.openapi()["components"]["schemas"][schema_name]

    assert set(schema["properties"]) == {
        "file",
        "expectedVehicleType",
        "expectedLicensePlate",
        "expectedBrand",
        "expectedModel",
    }
    assert set(schema["required"]) == {"file", "expectedVehicleType"}


def test_two_letter_plate_is_not_assumed_car_without_text_evidence() -> None:
    service = VehicleRegistrationService()

    vehicle_type = service._infer_vehicle_type("", "59AB-12345")

    assert vehicle_type == VehicleType.UNKNOWN


def test_vehicle_type_text_takes_priority_over_ambiguous_plate() -> None:
    service = VehicleRegistrationService()

    vehicle_type = service._infer_vehicle_type("Loai xe: xe may", "59AB-12345")

    assert vehicle_type == VehicleType.MOTORBIKE


def test_base_model_matches_engine_size_model_names() -> None:
    service = VehicleRegistrationService()

    assert service._matches_model("Air Blade", "Air Blade 125") is True
    assert service._matches_model("Air Blade", "Air Blade 150") is True
    assert service._matches_model("Air Blade", "Air Blade 160") is True
    assert service._matches_model("SH", "SH 150") is True
    assert service._matches_model("Vario", "Vario 150") is True
    assert service._matches_model("Vario", "Vario 160") is True


def test_car_model_numbers_are_part_of_model_name() -> None:
    service = VehicleRegistrationService()

    assert service._matches_model("VF 7", "VF7") is True
    assert service._matches_model("VF3", "VF 3") is True
    assert service._matches_model("VF3", "VF7") is False
    assert service._matches_model("CX5", "CX 5") is True


def test_license_plate_match_is_exact_after_normalization() -> None:
    service = VehicleRegistrationService()

    assert service._matches_license_plate("59X1-12345", "59X112345") is True
    assert service._matches_license_plate("59X1-12345", "59X1-54321") is False


def test_car_registration_plate_is_not_confused_with_date_text() -> None:
    service = VehicleRegistrationService()
    text = "\n".join(
        [
            "Biển số đăng ký",
            "KL kéo theo(Towed mass): kg",
            "Hội An, ngày 06 tháng 12 năm 2024",
            "(Number Plate)",
            "TRƯỞNG CA THÀNH PHÓ",
            "92A-415.41(T)",
        ]
    )

    assert service._extract_plate(text) == "92A-41541"


def test_clear_model_mismatch_requires_manual_review() -> None:
    service = VehicleRegistrationService()

    recommendation = service._recommend(["MODEL_MISMATCH_CLEAR"], 0.9)

    assert recommendation == Recommendation.MANUAL_REVIEW


def test_model_not_found_requires_manual_review_when_plate_and_brand_match() -> None:
    service = VehicleRegistrationService()
    request = VehicleRegistrationVerificationRequest(
        expectedVehicleType=VehicleType.MOTORBIKE,
        expectedLicensePlate="59X1-12345",
        expectedBrand="Honda",
        expectedModel="Vision",
        fileUrl="uploaded-file",
    )
    lines = [
        OcrLine("Biển số đăng ký: 59X1-12345", 0.9),
        OcrLine("Nhãn hiệu: HONDA", 0.9),
        OcrLine("Số loại: JF86", 0.9),
    ]

    response = service.build_response_from_lines(request, lines)

    assert response.valid is False
    assert response.recommendation == Recommendation.MANUAL_REVIEW
    assert "MODEL_MISMATCH_CLEAR" in response.flags


def test_brand_or_plate_mismatch_still_rejected() -> None:
    service = VehicleRegistrationService()

    assert service._recommend(["BRAND_MISMATCH_CLEAR", "MODEL_MISMATCH_CLEAR"], 0.9) == Recommendation.REJECT
    assert service._recommend(["LICENSE_PLATE_MISMATCH_CLEAR"], 0.9) == Recommendation.REJECT


def test_model_token_prefix_and_brand_strip_matching() -> None:
    service = VehicleRegistrationService()

    assert service._matches_model("Wave", "Wave Alpha", "Honda") is True
    assert service._matches_model("Exciter", "Exciter 155", "Yamaha") is True
    assert service._matches_model("Exciter155", "Exciter", "Yamaha") is True
    assert service._matches_model("Winner", "Winner X", "Honda") is True
    assert service._matches_model("Vios 1.5G", "Vios", "Toyota") is True
    assert service._matches_model("Mazda Mazda 3", "Mazda 3", "Mazda") is True
    assert service._matches_model("3", "Mazda 3", "Mazda") is True
    assert service._matches_model("Mazda 3", "3", "Mazda") is True

    assert service._matches_model("Wave Alpha", "Wave RSX", "Honda") is False
    assert service._matches_model("Mazda 3", "Mazda 6", "Mazda") is False
    assert service._matches_model("VF", "VF7", "VinFast") is False
    assert service._matches_model("Vision", "Lead", "Honda") is False


def test_label_extraction_tolerates_vietnamese_diacritic_ocr_typos() -> None:
    service = VehicleRegistrationService()
    extracted = service._extract_fields(
        [
            OcrLine("Nhãn hiêu: YAMAHA", 0.9),
            OcrLine("Sô loại: Exciter", 0.9),
            OcrLine("Biển số: 59X1-12345", 0.9),
        ]
    )

    assert extracted.brand == "YAMAHA"
    assert extracted.model == "Exciter"


def test_dark_and_bright_flags_have_vietnamese_error_messages() -> None:
    service = VehicleRegistrationService()

    assert service._error_message(["IMAGE_TOO_DARK"]) == "Ảnh quá tối"
    assert service._error_message(["IMAGE_TOO_BRIGHT"]) == "Ảnh quá sáng"


def test_blurry_image_passes_when_ocr_is_confident() -> None:
    service = VehicleRegistrationService()

    recommendation = service._recommend(["IMAGE_TOO_BLURRY"], 0.9)

    assert recommendation == Recommendation.PASS


def test_blurry_image_requires_manual_review_when_ocr_is_not_confident() -> None:
    service = VehicleRegistrationService()

    recommendation = service._recommend(["IMAGE_TOO_BLURRY"], 0.7)

    assert recommendation == Recommendation.MANUAL_REVIEW


def test_vehicle_registration_file_blocks_ocr_processing_failure(monkeypatch) -> None:
    image = np.full((600, 900, 3), 240, dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".png", image)
    assert encoded_ok

    async def fail_ocr(self, content: bytes, file_name: str, content_type: str):
        raise OcrProcessingError("OCR.space returned 413 Payload Too Large")

    monkeypatch.setattr(OcrSpaceService, "read_text_bytes", fail_ocr)
    response = client.post(
        "/verify/vehicle-registration",
        headers={"X-API-Key": get_settings().internal_api_key},
        data={
            "expectedVehicleType": "Motorbike",
            "expectedLicensePlate": "59X1-12345",
            "expectedBrand": "Honda",
            "expectedModel": "Winner X",
        },
        files={"file": ("cavet.png", encoded.tobytes(), "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["valid"] is False
    assert payload["recommendation"] == "NeedMoreInfo"
    assert "OCR_PROCESSING_FAILED" in payload["flags"]


def test_large_vehicle_registration_image_is_compressed_for_ocr() -> None:
    image = np.random.default_rng(7).integers(0, 256, (1600, 2400, 3), dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".png", image)
    assert encoded_ok
    assert len(encoded) > 900_000

    content, file_name, content_type = VehicleRegistrationService._prepare_ocr_upload(
        encoded.tobytes(), image, "cavet.png", "image/png"
    )

    assert len(content) <= 900_000
    assert file_name == "vehicle-registration.jpg"
    assert content_type == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR) is not None
