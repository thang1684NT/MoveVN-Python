from fastapi.testclient import TestClient
from types import SimpleNamespace

from PIL import Image

from app.main import app


client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_internal_api_key_required() -> None:
    response = client.post(
        "/image/quality-check",
        json={"imageUrl": "https://example.com/test.jpg", "purpose": "DriverLicense"},
    )
    assert response.status_code == 401


def test_yolo_vietocr_endpoint_is_optional_when_disabled(tmp_path, monkeypatch) -> None:
    # Exercise the disabled engine rather than failing earlier on an absent,
    # developer-local sample document. No real identity document is required.
    image_path = tmp_path / "synthetic-license.jpg"
    Image.new("RGB", (640, 400), "white").save(image_path)
    monkeypatch.setattr("app.services.yolo_vietocr_service.get_settings",
                        lambda: SimpleNamespace(yolo_vietocr_enabled=False))

    response = client.post(
        "/verify/driver-license-yolo-vietocr",
        headers={"X-API-Key": "dev-ai-verification-key"},
        json={"frontImageUrl": str(image_path)},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["recommendation"] == "ManualReview"
    assert "YOLO_VIETOCR_UNAVAILABLE" in payload["flags"]


def test_yolo_vietocr_missing_image_still_requires_more_information(tmp_path) -> None:
    response = client.post(
        "/verify/driver-license-yolo-vietocr",
        headers={"X-API-Key": "dev-ai-verification-key"},
        json={"frontImageUrl": str(tmp_path / "missing.jpg")},
    )
    assert response.status_code == 200
    assert response.json()["recommendation"] == "NeedMoreInfo"
    assert "IMAGE_DOWNLOAD_FAILED" in response.json()["flags"]

