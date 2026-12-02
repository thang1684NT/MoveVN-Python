from functools import lru_cache
from typing import Literal
from pydantic import Field

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    service_name: str = "ai-verification"
    service_version: str = "0.1.0"
    internal_api_key: str = "dev-ai-verification-key"
    request_timeout_seconds: int = 30
    max_image_bytes: int = 10 * 1024 * 1024
    ocr_language: str = "vi"
    ocr_model_name: str = "PP-OCRv6"
    ocr_space_api_key: str | None = None
    ocr_space_api_url: str = "https://api.ocr.space/parse/image"
    ocr_space_language: str = "vnm"
    yolo_vietocr_enabled: bool = False
    yolo_vietocr_yolov5_repo: str = "ultralytics/yolov5"
    yolo_vietocr_driver_license_weights: str | None = None
    yolo_vietocr_vehicle_registration_weights: str | None = None
    yolo_vietocr_confidence_threshold: float = 0.35
    face_match_pass_threshold: float = 0.75
    face_match_manual_threshold: float = 0.55
    low_ocr_confidence_threshold: float = 0.65
    good_ocr_confidence_threshold: float = 0.80
    ai_search_db_connection: str | None = None
    ai_embedding_provider: str = "local"
    ai_embedding_model: str = "local-hash-embedding"
    ai_embedding_dimension: int = 768
    ai_embedding_cache_max_entries: int = Field(default=256, ge=0)
    ai_embedding_cache_ttl_seconds: float = Field(default=600, ge=0)
    ai_vector_similarity_threshold: float | None = None
    ai_query_parser_provider: str = "rule_based"
    ai_query_parser_model: str = "rule-based-parser"
    ai_vehicle_reranker_provider: str = "rule_based"
    ai_vehicle_reranker_model: str = "rule-based-reranker"
    ai_vehicle_rerank_mode: Literal["adaptive", "llm", "rule_based"] = "adaptive"
    ai_vehicle_rerank_timeout_seconds: float = Field(default=10.0, gt=0)
    ai_gemini_api_key: str | None = None
    ai_gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    ai_groq_api_key: str | None = None
    ai_groq_base_url: str = "https://api.groq.com/openai/v1"
    ai_openrouter_api_key: str | None = None
    ai_openrouter_base_url: str = "https://openrouter.ai/api/v1"
    ai_runtime_config_base_url: str | None = None
    ai_runtime_config_api_key: str | None = None
    ai_runtime_config_cache_seconds: int = 60
    assistant_context_bytes: int = 24000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
