"""pdf2table: OCR ile PDF içindeki tabloları tespit edip çıkaran araç."""
from .pipeline import ExtractOptions, extract_tables

__all__ = ["ExtractOptions", "extract_tables"]
__version__ = "0.1.0"
