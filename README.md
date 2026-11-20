# MoveVN AI Verification Service

Internal FastAPI service for OCR, image quality, and face matching.

## APIs

```text
GET  /health
POST /image/quality-check
POST /verify/national-id
POST /verify/national-id-file
POST /verify/driver-license
POST /verify/vehicle-registration
POST /verify/driver-license-yolo-vietocr
POST /verify/vehicle-registration-yolo-vietocr
POST /face/enroll
POST /face/match-document
```

All non-health endpoints require:

```text
X-API-Key: dev-ai-verification-key
```

Example vehicle registration request (multipart form):

```powershell
curl.exe -X POST http://127.0.0.1:8001/verify/vehicle-registration `
  -H "X-API-Key: dev-ai-verification-key" `
  -F "file=@C:/Users/LEGION/Pictures/WinnerX.png" `
  -F "expectedVehicleType=Motorbike" `
  -F "expectedLicensePlate=59X1-12345" `
  -F "expectedBrand=Honda" `
  -F "expectedModel=Air Blade 125"
```

`expectedLicensePlate`, `expectedBrand`, and `expectedModel` are optional. Model matching is base-name tolerant, so an OCR result like
`Air Blade` can match catalog model names such as `Air Blade 125`, `Air Blade 150`, or `Air Blade 160`.

Example national ID front request:

```json
{
  "fullname": "Nguyen Nam Thang",
  "frontImageUrl": "sample_images/cccd/cccd.png"
}
```

Optional YOLOv5 + VietOCR endpoints use the same request and response schemas as the main verification endpoints:

```text
POST /verify/driver-license-yolo-vietocr
POST /verify/vehicle-registration-yolo-vietocr
```

Enable them only after placing trained YOLOv5 field-detection weights on the service machine:

```env
YOLO_VIETOCR_ENABLED=true
YOLO_VIETOCR_YOLOV5_REPO=ultralytics/yolov5
YOLO_VIETOCR_DRIVER_LICENSE_WEIGHTS=models/gplx_yolov5.pt
YOLO_VIETOCR_VEHICLE_REGISTRATION_WEIGHTS=models/cavet_yolov5.pt
YOLO_VIETOCR_CONFIDENCE_THRESHOLD=0.35
```

Suggested YOLO labels:

```text
Driver license: full_name, license_number, date_of_birth, license_class, issue_date, expiry_date
Vehicle registration: license_plate, owner_name, brand, model, engine_number, chassis_number, vehicle_type
```

## Run

```powershell
cd MoveVN-Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Keep this service running while using the backend CCCD upload flow. The backend
defaults to `http://127.0.0.1:8001` (`AI_VERIFICATION_BASE_URL`); set
`INTERNAL_API_KEY` in this service's `.env` to the same value as the backend's
`AI_VERIFICATION_API_KEY`. Confirm startup at `http://127.0.0.1:8001/health`.

## Test Images

Put local images into:

```text
sample_images/
  driver_license/
  vehicle_registration/
  face/
```

For vehicle registration, upload the image as `file`. The other URL-based endpoints still accept a local
file path in their image URL fields. The backend downloads stored vehicle document URLs and forwards the
image as multipart data to the vehicle registration endpoint.

## OCR Scope

- Driver license OCR with PaddleOCR PP-OCRv6.
- Optional driver license field OCR with YOLOv5 + VietOCR.
- National ID front OCR for basic CCCD fields.
- Driver license classification: `Motorbike` vs `Car`.
- License class verification.
- Vehicle registration OCR for motorbike/car registration only.
- Optional vehicle registration field OCR with YOLOv5 + VietOCR.
- No OCR for inspection or insurance documents in this phase.

## Face Scope

The API contract is ready for:

- Selfie vs CCCD face enrollment.
- Enrolled selfie vs document face matching.

The current implementation has an OpenCV fallback so endpoints are runnable early. Replace the fallback in
`app/services/face_service.py` with InsightFace SCRFD + ArcFace for production accuracy.
