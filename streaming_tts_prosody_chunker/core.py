"""Core streaming LLM-to-TTS prosodic chunker with lookahead and abbreviation protection."""
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple


ABBREVIATIONS: Set[str] = {
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "fig.",
    "no.",
    "vol.",
    "approx.",
    "inc.",
    "corp.",
    "u.s.",
    "u.k.",
}

DECIMAL_OR_DOMAIN_RE = re.compile(r"[A-Za-z0-9]\.[A-Za-z0-9]")


class ProsodyChunkerError(ValueError):
    """Raised on invalid chunker length bounds."""


@dataclass(frozen=True)
class ProsodyChunk:
    """Single prosody-aligned text chunk ready for streaming TTS synthesis."""

    chunk_index: int
    text: str
    reason: str
    token_count: int
    cumulative_tokens: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "chunk_index": self.chunk_index,
            "text": self.text,
            "reason": self.reason,
            "token_count": self.token_count,
            "cumulative_tokens": self.cumulative_tokens,
        }


class StreamingProsodyChunker:
    """Stateful lookahead chunker for streaming LLM tokens into natural TTS utterances."""

    def __init__(
        self,
        min_chunk_chars: int = 20,
        soft_max_chars: int = 90,
        hard_max_chars: int = 160,
        abbreviations: Optional[Iterable[str]] = None,
    ) -> None:
        if min_chunk_chars < 1 or soft_max_chars < min_chunk_chars or hard_max_chars < soft_max_chars:
            raise ProsodyChunkerError("Bounds must satisfy 1 <= min_chunk_chars <= soft_max_chars <= hard_max_chars.")
        self.min_chunk_chars = min_chunk_chars
        self.soft_max_chars = soft_max_chars
        self.hard_max_chars = hard_max_chars
        self.abbreviations: Set[str] = set(ABBREVIATIONS)
        if abbreviations is not None:
            self.abbreviations.update(a.lower() for a in abbreviations)

        self._buffer = ""
        self._chunk_tokens = 0
        self._total_tokens = 0
        self._chunk_index = 0
        self.ttfa_tokens: Optional[int] = None

    def _is_protected_period(self, buf: str, idx: int) -> bool:
        # Ellipsis check
        if idx > 0 and buf[idx - 1] == ".":
            return True
        if idx + 1 < len(buf) and buf[idx + 1] == ".":
            return True

        # Decimal / domain / version check (e.g., 3.14, v1.2, example.com)
        if idx > 0 and idx + 1 < len(buf) and buf[idx - 1].isalnum() and buf[idx + 1].isalnum():
            return True

        # Trailing word before period
        start = idx - 1
        while start >= 0 and (buf[start].isalnum() or buf[start] == "."):
            start -= 1
        token = buf[start + 1 : idx + 1].lower()
        if token in self.abbreviations:
            return True
        # Single uppercase initial like "J." followed by whitespace and name
        if len(token) == 2 and token[0].isalpha() and buf[idx - 1].isupper():
            return True
        return False

    def _find_split_point(self) -> Optional[Tuple[int, str]]:
        buf = self._buffer
        n = len(buf)
        if n < self.min_chunk_chars:
            return None

        # 1. Strong sentence/newline terminators with 1-char lookahead after '.'
        for idx in range(self.min_chunk_chars - 1, n):
            ch = buf[idx]
            if ch in ("!", "?", "\n"):
                end_idx = idx + 1
                while end_idx < n and buf[end_idx] in ('"', "'", ")", "]"):
                    end_idx += 1
                return end_idx, "sentence_end"
            if ch == ".":
                # Need at least 1 character of lookahead to verify it's not 3.14 or ellipsis ...
                if idx + 1 >= n:
                    continue
                if buf[idx + 1].isspace() or buf[idx + 1] in ('"', "'", ")", "]"):
                    if not self._is_protected_period(buf, idx):
                        end_idx = idx + 1
                        while end_idx < n and buf[end_idx] in ('"', "'", ")", "]"):
                            end_idx += 1
                        return end_idx, "sentence_end"

        # 2. Prosodic clause fallback when buffer grows past soft_max_chars
        if n >= self.soft_max_chars:
            for idx in range(n - 1, self.min_chunk_chars - 2, -1):
                if buf[idx] in (";", ":", "—", ","):
                    if idx + 1 < n and buf[idx + 1].isspace():
                        return idx + 1, "clause_boundary"

        # 3. Hard max safety split at nearest whitespace
        if n >= self.hard_max_chars:
            ws = buf.rfind(" ", self.min_chunk_chars, self.hard_max_chars)
            if ws != -1:
                return ws, "hard_max_whitespace"
            return self.hard_max_chars, "hard_max_forced"

        return None

    def _emit(self, split_idx: int, reason: str) -> ProsodyChunk:
        raw_piece = self._buffer[:split_idx].strip()
        self._buffer = self._buffer[split_idx:].lstrip()
        chunk = ProsodyChunk(
            chunk_index=self._chunk_index,
            text=raw_piece,
            reason=reason,
            token_count=self._chunk_tokens,
            cumulative_tokens=self._total_tokens,
        )
        if self.ttfa_tokens is None:
            self.ttfa_tokens = self._total_tokens
        self._chunk_index += 1
        self._chunk_tokens = 0
        return chunk

    def feed(self, token: str) -> List[ProsodyChunk]:
        """Ingest one streaming token delta and return any ready TTS chunks."""
        self._buffer += token
        self._chunk_tokens += 1
        self._total_tokens += 1

        emitted: List[ProsodyChunk] = []
        while True:
            split = self._find_split_point()
            if split is None:
                break
            split_idx, reason = split
            if self._buffer[:split_idx].strip():
                emitted.append(self._emit(split_idx, reason))
            else:
                self._buffer = self._buffer[split_idx:].lstrip()
        return emitted

    def flush(self) -> List[ProsodyChunk]:
        """Flush any remaining buffered text at end-of-stream."""
        rem = self._buffer.strip()
        if not rem:
            self._buffer = ""
            return []
        chunk = ProsodyChunk(
            chunk_index=self._chunk_index,
            text=rem,
            reason="eos_flush",
            token_count=self._chunk_tokens,
            cumulative_tokens=self._total_tokens,
        )
        if self.ttfa_tokens is None:
            self.ttfa_tokens = self._total_tokens
        self._chunk_index += 1
        self._chunk_tokens = 0
        self._buffer = ""
        return [chunk]


def chunk_token_stream(
    tokens: Iterable[str],
    min_chunk_chars: int = 20,
    soft_max_chars: int = 90,
    hard_max_chars: int = 160,
) -> Tuple[List[ProsodyChunk], Optional[int]]:
    """Convenience helper to chunk an iterable of tokens and return (chunks, ttfa_tokens)."""
    chunker = StreamingProsodyChunker(
        min_chunk_chars=min_chunk_chars,
        soft_max_chars=soft_max_chars,
        hard_max_chars=hard_max_chars,
    )
    chunks: List[ProsodyChunk] = []
    for tok in tokens:
        chunks.extend(chunker.feed(tok))
    chunks.extend(chunker.flush())
    return chunks, chunker.ttfa_tokens
