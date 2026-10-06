from app.services.vehicle_embedding_service import VehicleEmbeddingService


def test_motorbike_embedding_uses_bike_fields_without_empty_car_labels() -> None:
    text = VehicleEmbeddingService.build_embedding_text(
        {
            "brand_name": "Honda",
            "model_name": "Winner X",
            "vehicle_type": "Motorbike",
            "year": 2025,
            "bike_type": "Clutch",
            "engine_capacity": "150cc",
            "fuel_type": "Gasoline",
            "district": "Hải Châu",
            "features": ["ABS"],
        }
    )

    assert "Loại xe máy: xe côn tay (Clutch)" in text
    assert "Dung tích động cơ: 150cc" in text
    assert "Nhiên liệu: xăng (Gasoline)" in text
    assert "Khu vực: Hải Châu" in text
    assert "Hộp số:" not in text
    assert "Kiểu thân xe:" not in text
    assert "Số chỗ:" not in text


def test_car_embedding_uses_car_fields_and_omits_bike_fields() -> None:
    text = VehicleEmbeddingService.build_embedding_text(
        {
            "brand_name": "Toyota",
            "model_name": "Vios",
            "vehicle_type": "Car",
            "seat_count": 5,
            "transmission": "Automatic",
            "body_type": "Sedan",
            "drivetrain": "FWD",
            "bike_type": "Clutch",
        }
    )

    assert "Số chỗ: 5" in text
    assert "Hộp số: số tự động (Automatic)" in text
    assert "Kiểu thân xe: Sedan" in text
    assert "Dẫn động: cầu trước (FWD)" in text
    assert "Loại xe máy:" not in text
