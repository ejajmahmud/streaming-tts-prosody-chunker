"""Streaming TTS Prosody Chunker: abbreviation-safe lookahead clause chunker for voice TTS."""
from .core import (
    ABBREVIATIONS,
    ProsodyChunk,
    ProsodyChunkerError,
    StreamingProsodyChunker,
    chunk_token_stream,
)

__version__ = "0.1.0"
__all__ = [
    "ABBREVIATIONS",
    "ProsodyChunk",
    "ProsodyChunkerError",
    "StreamingProsodyChunker",
    "chunk_token_stream",
]
