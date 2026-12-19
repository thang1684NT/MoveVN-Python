import re
from difflib import SequenceMatcher

from app.core.config import get_settings
from app.schemas.common import DocumentType, Recommendation, VehicleType
from app.schemas.requests import VehicleRegistrationVerificationRequest
from app.schemas.responses import VehicleRegistrationExtracted, VehicleRegistrationVerificationResponse
from app.services.image_loader import ImageLoadError, ImageLoader
from app.services.image_quality_service import ImageQualityService
from app.services.ocr_service import OcrLine, OcrProcessingError, OcrUnavailableError, PaddleOcrService
from app.services.ocr_space_service import OcrSpaceService
from app.services.vietnamese_text import normalize_compare_text, normalize_license_plate


class VehicleRegistrationService:
    def __init__(self) -> None:
        self.loader = ImageLoader()
        self.quality = ImageQualityService()
        self.ocr = PaddleOcrService()
        self.ocr_space = OcrSpaceService()

    async def verify(
        self,
        request: VehicleRegistrationVerificationRequest,
    ) -> VehicleRegistrationVerificationResponse:
        flags: list[str] = []

        try:
            image = await self.loader.load(str(request.file_url))
        except (ImageLoadError, OSError, ValueError) as exc:
            return self._response(
                False,
                VehicleType.UNKNOWN,
                False,
                None,
                None,
                None,
                0.0,
                VehicleRegistrationExtracted(rawText=[]),
                ["IMAGE_DOWNLOAD_FAILED"],
                Recommendation.NEED_MORE_INFO,
                str(exc),
            )

        quality = self.quality.check_image(image, DocumentType.VEHICLE_REGISTRATION)
        flags.extend(quality.flags)

        try:
            lines = await self.ocr_space.read_text(str(request.file_url))
        except OcrUnavailableError as exc:
            return self._response(
                False,
                VehicleType.UNKNOWN,
                False,
                None,
                None,
                None,
                0.0,
                VehicleRegistrationExtracted(rawText=[]),
                ["OCR_ENGINE_UNAVAILABLE"],
                Recommendation.NEED_MORE_INFO,
                str(exc),
            )
        except OcrProcessingError as exc:
            return self._response(
                False,
                VehicleType.UNKNOWN,
                False,
                None,
                None,
                None,
                0.0,
                VehicleRegistrationExtracted(rawText=[]),
                ["OCR_PROCESSING_FAILED"],
                Recommendation.NEED_MORE_INFO,
                str(exc),
            )

        if not lines:
            return self._response(
                False,
                VehicleType.UNKNOWN,
                False,
                None,
                None,
                None,
                0.0,
                VehicleRegistrationExtracted(rawText=[]),
                ["NO_TEXT_DETECTED"],
                Recommendation.NEED_MORE_INFO,
                self._error_message(["NO_TEXT_DETECTED"]),
            )

        return self.build_response_from_lines(request, lines, flags)

    async def verify_file(
        self,
        request: VehicleRegistrationVerificationRequest,
        content: bytes,
        file_name: str,
        content_type: str,
    ) -> VehicleRegistrationVerificationResponse:
        if len(content) > get_settings().max_image_bytes:
            return self._file_error("IMAGE_TOO_LARGE", "Image is larger than configured maximum size.")

        try:
            image = self.loader._decode(content)
        except ImageLoadError as exc:
            return self._file_error("IMAGE_DECODE_FAILED", str(exc))

        flags = self.quality.check_image(image, DocumentType.VEHICLE_REGISTRATION).flags
        try:
            ocr_content, ocr_name, ocr_type = self._prepare_ocr_upload(content, image, file_name, content_type)
            lines = await self.ocr_space.read_text_bytes(ocr_content, ocr_name, ocr_type)
        except OcrUnavailableError as exc:
            return self._file_error("OCR_ENGINE_UNAVAILABLE", str(exc), flags)
        except OcrProcessingError as exc:
            return self._file_error("OCR_PROCESSING_FAILED", str(exc), flags)

        return self.build_response_from_lines(request, lines, flags)

    @staticmethod
    def _prepare_ocr_upload(content: bytes, image, file_name: str, content_type: str) -> tuple[bytes, str, str]:
        max_ocr_bytes = min(get_settings().max_image_bytes, 900_000)
        if len(content) <= max_ocr_bytes:
            return content, file_name, content_type

        import cv2

        height, width = image.shape[:2]
        for max_side in (2400, 2000, 1600, 1200):
            scale = min(1.0, max_side / max(height, width))
            resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
            for quality in (90, 80, 70, 60):
                encoded_ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if encoded_ok and len(encoded) <= max_ocr_bytes:
                    return encoded.tobytes(), "vehicle-registration.jpg", "image/jpeg"

        raise OcrProcessingError("Image could not be compressed for OCR.")

    def _file_error(self, flag: str, message: str, flags: list[str] | None = None) -> VehicleRegistrationVerificationResponse:
        return self._response(
            False,
            VehicleType.UNKNOWN,
            False,
            None,
            None,
            None,
            0.0,
            VehicleRegistrationExtracted(rawText=[]),
            [*(flags or []), flag],
            Recommendation.NEED_MORE_INFO,
            message,
        )

    def build_response_from_lines(
        self,
        request: VehicleRegistrationVerificationRequest,
        lines: list[OcrLine],
        flags: list[str] | None = None,
    ) -> VehicleRegistrationVerificationResponse:
        flags = list(flags or [])
        if not lines:
            return self._response(
                False,
                VehicleType.UNKNOWN,
                False,
                None,
                None,
                None,
                0.0,
                VehicleRegistrationExtracted(rawText=[]),
                sorted(set(["NO_TEXT_DETECTED", *flags])),
                Recommendation.NEED_MORE_INFO,
                self._error_message(["NO_TEXT_DETECTED", *flags]),
            )

        extracted = self._extract_fields(lines)
        confidence = round(sum(line.confidence for line in lines) / len(lines), 3)
        registration_vehicle_type = extracted.vehicle_type
        type_matches = registration_vehicle_type in {request.expected_vehicle_type, VehicleType.UNKNOWN}
        plate_matches = self._matches_license_plate(extracted.license_plate, request.expected_license_plate)
        brand_matches = self._matches_name(extracted.brand, request.expected_brand)
        model_matches = self._matches_model(extracted.model, request.expected_model, request.expected_brand)

        if not extracted.license_plate:
            flags.append("LICENSE_PLATE_NOT_FOUND")
        elif plate_matches is False:
            flags.append("LICENSE_PLATE_MISMATCH_CLEAR")

        if request.expected_brand:
            if not extracted.brand:
                flags.append("BRAND_NOT_FOUND")
            elif brand_matches is False:
                flags.append("BRAND_MISMATCH_CLEAR")

        if request.expected_model:
            if not extracted.model:
                flags.append("MODEL_NOT_FOUND")
            elif model_matches is False:
                flags.append("MODEL_MISMATCH_CLEAR")

        if registration_vehicle_type == VehicleType.UNKNOWN:
            flags.append("VEHICLE_TYPE_UNCERTAIN")
        elif not type_matches:
            flags.append("VEHICLE_TYPE_MISMATCH_SIGNAL")

        if confidence < get_settings().low_ocr_confidence_threshold:
            flags.append("LOW_OCR_CONFIDENCE")

        recommendation = self._recommend(flags, confidence)
        valid = recommendation == Recommendation.PASS

        return self._response(
            valid,
            registration_vehicle_type,
            type_matches,
            plate_matches,
            brand_matches,
            model_matches,
            confidence,
            extracted,
            sorted(set(flags)),
            recommendation,
            None if valid else self._error_message(flags),
        )

    def _extract_fields(self, lines: list[OcrLine]) -> VehicleRegistrationExtracted:
        raw_text = [line.text for line in lines]
        joined = "\n".join(raw_text)
        license_plate = self._extract_plate(joined)
        vehicle_type = self._infer_vehicle_type(joined, license_plate)
        owner_name = self._extract_after_label(raw_text, ["chu xe", "ten chu xe", "owner"])
        brand = self._extract_after_label(raw_text, ["nhan hieu", "brand"])
        model = self._extract_after_label(raw_text, ["so loai", "model"])
        engine_number = self._extract_after_label(raw_text, ["so may", "engine"])
        chassis_number = self._extract_after_label(raw_text, ["so khung", "chassis"])

        return VehicleRegistrationExtracted(
            licensePlate=license_plate,
            ownerName=owner_name,
            brand=brand,
            model=model,
            engineNumber=engine_number,
            chassisNumber=chassis_number,
            vehicleType=vehicle_type,
            rawText=raw_text,
        )

    def _extract_plate(self, text: str) -> str | None:
        lines = text.splitlines()
        plate_label_indexes = [
            index
            for index, line in enumerate(lines)
            if any(marker in normalize_compare_text(line) for marker in ["bien so", "plate", "n plate"])
        ]

        for index in plate_label_indexes:
            nearby = " ".join(lines[index : index + 5])
            plate = self._extract_plate_from_text(nearby)
            if plate:
                return plate

        for line in lines:
            compare = normalize_compare_text(line)
            if any(marker in compare for marker in ["engine", "chassis", "so may", "so khung"]):
                continue
            plate = self._extract_plate_from_text(line)
            if plate:
                return plate

        return None

    def _extract_plate_from_text(self, text: str) -> str | None:
        compact_text = normalize_license_plate(text)

        motorbike_match = re.search(r"([0-9]{2}[A-Z][0-9][0-9]{5})", compact_text)
        if motorbike_match:
            plate = motorbike_match.group(1)
            return f"{plate[:4]}-{plate[4:]}"

        car_match = re.search(r"([0-9]{2}[A-Z]{1,2}[0-9]{4,6})", compact_text)
        if car_match:
            plate = car_match.group(1)
            prefix_len = 3 if plate[2].isalpha() and plate[3].isdigit() else 4
            return f"{plate[:prefix_len]}-{plate[prefix_len:]}"

        return None

    def _infer_vehicle_type(self, text: str, license_plate: str | None) -> VehicleType:
        compare = normalize_compare_text(text)
        if any(word in compare for word in ["o to", "oto", "automobile", "xe con", "xe tai"]):
            return VehicleType.CAR
        if any(word in compare for word in ["mo to", "xe may", "motorcycle", "gian may", "gan may"]):
            return VehicleType.MOTORBIKE
        plate = normalize_license_plate(license_plate)
        if re.match(r"^[0-9]{2}[A-Z][0-9][0-9]{5}$", plate):
            return VehicleType.MOTORBIKE
        if re.match(r"^[0-9]{2}[A-Z][0-9]{4,6}$", plate):
            return VehicleType.CAR
        return VehicleType.UNKNOWN

    def _matches_license_plate(self, extracted: str | None, expected: str | None) -> bool | None:
        if not expected:
            return None
        extracted_plate = normalize_license_plate(extracted)
        expected_plate = normalize_license_plate(expected)
        if not extracted_plate:
            return False
        return extracted_plate == expected_plate

    def _matches_name(self, extracted: str | None, expected: str | None) -> bool | None:
        if not expected:
            return None
        extracted_normalized = normalize_compare_text(extracted)
        expected_normalized = normalize_compare_text(expected)
        if not extracted_normalized:
            return False
        return self._text_matches(extracted_normalized, expected_normalized)

    def _matches_model(
        self,
        extracted: str | None,
        expected: str | None,
        expected_brand: str | None = None,
    ) -> bool | None:
        if not expected:
            return None
        extracted_base = self._base_model_name(extracted, expected_brand)
        expected_base = self._base_model_name(expected, expected_brand)
        if not extracted_base:
            return False
        if self._text_matches(extracted_base, expected_base, allow_contains=False):
            return True
        return self._matches_model_token_prefix(extracted_base, expected_base)

    def _base_model_name(self, value: str | None, brand: str | None = None) -> str:
        normalized = normalize_compare_text(value)
        normalized = self._strip_brand_prefix(normalized, brand)
        normalized = re.sub(r"\b(abs|cbs|fi|esp|deluxe|special|premium|standard)\b", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()

        compact = normalized.replace(" ", "")
        if compact.startswith("airblade"):
            return "air blade"
        if compact.startswith("vario"):
            return "vario"
        if re.fullmatch(r"sh\s*(125|150|160|300|350)?", normalized):
            return "sh"

        return normalized

    @staticmethod
    def _strip_brand_prefix(normalized: str, brand: str | None) -> str:
        brand_norm = normalize_compare_text(brand)
        if not normalized or not brand_norm:
            return normalized
        brand_pattern = re.escape(brand_norm)
        current = normalized
        while True:
            stripped = re.sub(rf"^{brand_pattern}(?:\s+|(?=\d))", "", current).strip()
            if not stripped or stripped == current:
                break
            current = stripped
        return current

    @staticmethod
    def _matches_model_token_prefix(left: str, right: str) -> bool:
        left_tokens = re.findall(r"[a-z]+|[0-9]+", left)
        right_tokens = re.findall(r"[a-z]+|[0-9]+", right)
        if not left_tokens or not right_tokens or len(left_tokens) == len(right_tokens):
            return False
        shorter, longer = (left_tokens, right_tokens) if len(left_tokens) < len(right_tokens) else (right_tokens, left_tokens)
        if longer[: len(shorter)] != shorter:
            return False
        prefix_letters = "".join(token for token in shorter if token.isalpha())
        return len(prefix_letters) >= 3 or shorter == ["sh"]

    def _text_matches(self, left: str, right: str, allow_contains: bool = True) -> bool:
        if not left or not right:
            return False
        if left == right:
            return True
        left_compact = left.replace(" ", "")
        right_compact = right.replace(" ", "")
        if left_compact == right_compact:
            return True
        if allow_contains:
            if len(left_compact) >= 4 and left_compact in right_compact:
                return True
            if len(right_compact) >= 4 and right_compact in left_compact:
                return True
        return SequenceMatcher(None, left_compact, right_compact).ratio() >= 0.88

    def _extract_after_label(self, lines: list[str], labels: list[str]) -> str | None:
        normalized_labels = [normalize_compare_text(label) for label in labels if label]
        for index, line in enumerate(lines):
            normalized_line = normalize_compare_text(line)
            for label in normalized_labels:
                if label and re.search(rf"\b{re.escape(label)}\b", normalized_line):
                    parts = re.split(r"[:：]", line, maxsplit=1)
                    if len(parts) == 2 and parts[1].strip():
                        return parts[1].strip()
                    if index + 1 < len(lines):
                        return lines[index + 1].strip()
        return None

    def _error_message(self, flags: list[str]) -> str:
        flag_vn = {
            "IMAGE_TOO_BLURRY": "Ảnh hơi mờ",
            "IMAGE_TOO_SMALL": "Ảnh quá nhỏ",
            "IMAGE_TOO_DARK": "Ảnh quá tối",
            "IMAGE_TOO_BRIGHT": "Ảnh quá sáng",
            "DOCUMENT_NOT_READABLE": "Không đọc rõ giấy tờ",
            "NO_TEXT_DETECTED": "Không phát hiện chữ",
            "OCR_ENGINE_UNAVAILABLE": "Máy OCR không khả dụng",
            "OCR_PROCESSING_FAILED": "Lỗi xử lý OCR",
            "LOW_OCR_CONFIDENCE": "Độ tin cậy OCR thấp",
            "LICENSE_PLATE_NOT_FOUND": "Không tìm thấy biển số",
            "LICENSE_PLATE_MISMATCH_CLEAR": "Biển số không khớp",
            "BRAND_NOT_FOUND": "Không tìm thấy hãng xe",
            "BRAND_MISMATCH_CLEAR": "Hãng xe không khớp",
            "MODEL_NOT_FOUND": "Không tìm thấy dòng xe",
            "MODEL_MISMATCH_CLEAR": "Dòng xe không khớp",
            "VEHICLE_TYPE_UNCERTAIN": "Loại xe chưa chắc chắn",
            "VEHICLE_TYPE_MISMATCH_SIGNAL": "Tín hiệu loại xe chưa khớp",
        }
        texts = [flag_vn.get(f, f) for f in flags]
        return ", ".join(texts) if texts else "Không xác thực được giấy tờ xe."

    def _recommend(self, flags: list[str], confidence: float) -> Recommendation:
        reject_flags = {
            "LICENSE_PLATE_MISMATCH_CLEAR",
            "BRAND_MISMATCH_CLEAR",
            "LICENSE_PLATE_NOT_FOUND",
            "BRAND_NOT_FOUND",
        }
        need_more_flags = {
            "NO_TEXT_DETECTED",
            "IMAGE_TOO_SMALL",
            "DOCUMENT_NOT_READABLE",
        }
        non_blocking_flags = {
            "VEHICLE_TYPE_UNCERTAIN",
            "VEHICLE_TYPE_MISMATCH_SIGNAL",
        }
        if any(flag in reject_flags for flag in flags):
            return Recommendation.REJECT
        if any(flag in need_more_flags for flag in flags):
            return Recommendation.NEED_MORE_INFO
        if flags and all(flag in non_blocking_flags for flag in flags):
            return Recommendation.PASS
        if flags and all(flag in non_blocking_flags | {"IMAGE_TOO_BLURRY"} for flag in flags):
            return Recommendation.PASS if confidence >= get_settings().good_ocr_confidence_threshold else Recommendation.MANUAL_REVIEW
        if flags or confidence < get_settings().good_ocr_confidence_threshold:
            return Recommendation.MANUAL_REVIEW
        return Recommendation.PASS

    def _response(
        self,
        valid: bool,
        registration_vehicle_type: VehicleType,
        type_matches: bool,
        plate_matches: bool | None,
        brand_matches: bool | None,
        model_matches: bool | None,
        confidence: float,
        extracted: VehicleRegistrationExtracted,
        flags: list[str],
        recommendation: Recommendation,
        message: str | None,
    ) -> VehicleRegistrationVerificationResponse:
        return VehicleRegistrationVerificationResponse(
            valid=valid,
            documentType=DocumentType.VEHICLE_REGISTRATION,
            registrationVehicleType=registration_vehicle_type,
            vehicleTypeMatchesExpected=type_matches,
            licensePlateMatchesExpected=plate_matches,
            brandMatchesExpected=brand_matches,
            modelMatchesExpected=model_matches,
            ocrConfidence=confidence,
            extracted=extracted,
            flags=flags,
            recommendation=recommendation,
            message=message,
        )
