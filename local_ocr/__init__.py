"""可复制的本地 OCR 适配模块。"""

from .engine import LocalOCR, LocalOCRError, OCRResult

__all__ = ["LocalOCR", "LocalOCRError", "OCRResult"]
