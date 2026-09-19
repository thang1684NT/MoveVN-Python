from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.core.security import verify_internal_api_key
from app.schemas.common import VehicleType
from app.schemas.requests import VehicleRegistrationVerificationRequest
from app.schemas.responses import VehicleRegistrationVerificationResponse
from app.services.vehicle_registration_service import VehicleRegistrationService

router = APIRouter(
    prefix="/verify",
    tags=["vehicle-registration"],
    dependencies=[Depends(verify_internal_api_key)],
)


@router.post("/vehicle-registration", response_model=VehicleRegistrationVerificationResponse)
async def verify_vehicle_registration(
    file: UploadFile = File(...),
    expectedVehicleType: VehicleType = Form(...),
    expectedLicensePlate: str | None = Form(default=None),
    expectedBrand: str | None = Form(default=None),
    expectedModel: str | None = Form(default=None),
) -> VehicleRegistrationVerificationResponse:
    service = VehicleRegistrationService()
    request = VehicleRegistrationVerificationRequest(
        expectedVehicleType=expectedVehicleType,
        expectedLicensePlate=expectedLicensePlate,
        expectedBrand=expectedBrand,
        expectedModel=expectedModel,
        fileUrl="uploaded-file",
    )
    return await service.verify_file(
        request,
        await file.read(),
        file.filename or "vehicle-registration.jpg",
        file.content_type or "application/octet-stream",
    )

