import asyncio
import logging
from types import SimpleNamespace

import numpy as np

from app.services.cccd_service import CccdService
from app.services.ocr_service import OcrLine


def test_cccd_ocr_logs_do_not_include_document_text_or_number(caplog) -> None:
    caplog.set_level(logging.INFO, logger="app.services.cccd_service")
    service = object.__new__(CccdService)
    service.quality = SimpleNamespace(
        check_image=lambda _image, _document_type: SimpleNamespace(acceptable=True, flags=[])
    )
    service.ocr = SimpleNamespace(
        read_text=lambda _image: [OcrLine("ID number: 123456789012", 0.91)]
    )

    asyncio.run(service._process_image(np.zeros((20, 20, 3), dtype=np.uint8)))

    assert "123456789012" not in caplog.text
    assert "ID number" not in caplog.text
    assert "detected 1 text lines" in caplog.text
