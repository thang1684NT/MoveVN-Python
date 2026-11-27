from fastapi import FastAPI
from contextlib import asynccontextmanager

from app.api import ai, assistant, cccd, driver_license, face, health, image_quality, national_id, vehicle_registration, yolo_vietocr
from app.core.logging import configure_logging
from app.core.ai_resources import ai_resources


configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with ai_resources():
        yield

app = FastAPI(
    lifespan=lifespan,
    title="MoveVN AI Verification Service",
    version="0.1.0",
    description="Internal OCR, image quality, and face matching APIs for MoveVN verification.",
)

app.include_router(health.router)
app.include_router(ai.router)
app.include_router(assistant.router)
app.include_router(image_quality.router)
app.include_router(national_id.router)
app.include_router(driver_license.router)
app.include_router(vehicle_registration.router)
app.include_router(yolo_vietocr.router)
app.include_router(face.router)
app.include_router(cccd.router)

