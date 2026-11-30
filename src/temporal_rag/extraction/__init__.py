"""Fact extraction and temporal phrase resolution."""

from temporal_rag.extraction.dates import TimeWindow, extract_window
from temporal_rag.extraction.openai_extractor import (
    ExtractorError,
    FallbackExtractor,
    OpenAIFactExtractor,
    build_extractor,
    parse_fact_payload,
)
from temporal_rag.extraction.rules import RuleBasedExtractor, chunk_text, split_sentences

__all__ = [
    "ExtractorError",
    "FallbackExtractor",
    "OpenAIFactExtractor",
    "RuleBasedExtractor",
    "TimeWindow",
    "build_extractor",
    "chunk_text",
    "extract_window",
    "parse_fact_payload",
    "split_sentences",
]
