"""Unit tests for streaming_tts_prosody_chunker."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from streaming_tts_prosody_chunker import (
    ProsodyChunkerError,
    StreamingProsodyChunker,
    chunk_token_stream,
)
from streaming_tts_prosody_chunker.cli import main


class TestStreamingTtsProsodyChunker(unittest.TestCase):
    def test_protects_abbreviations_decimals_and_ellipsis(self) -> None:
        tokens = [
            "Dr.", " ", "Lee ", "saw ", "3.14", " ", "ms, ", "e.g. ", "fast. ",
            "Wait", "...", " ", "Next ", "line ", "now!",
        ]
        chunks, ttfa = chunk_token_stream(tokens, min_chunk_chars=15, soft_max_chars=80, hard_max_chars=140)
        self.assertIsNotNone(ttfa)
        self.assertEqual(chunks[0].text, "Dr. Lee saw 3.14 ms, e.g. fast.")
        self.assertEqual(chunks[1].text, "Wait... Next line now!")

    def test_clause_fallback_and_hard_max(self) -> None:
        text = "First we inspect the database schema carefully, then we apply migrations across all shards without downtime"
        tokens = [w + " " for w in text.split()]
        chunks, _ = chunk_token_stream(tokens, min_chunk_chars=20, soft_max_chars=55, hard_max_chars=90)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].text.endswith(","))

    def test_errors_and_empty_flush(self) -> None:
        chunker = StreamingProsodyChunker()
        self.assertEqual(chunker.flush(), [])
        with self.assertRaises(ProsodyChunkerError):
            StreamingProsodyChunker(min_chunk_chars=50, soft_max_chars=20)
        with self.assertRaises(ProsodyChunkerError):
            StreamingProsodyChunker(min_chunk_chars=0)

    def test_cli_demo_and_error(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "ok")
        self.assertGreaterEqual(len(out["chunks"]), 2)

        err = io.StringIO()
        with redirect_stderr(err):
            bad_rc = main(["--demo", "--min-chars", "200", "--soft-max", "50"])
        self.assertEqual(bad_rc, 1)


if __name__ == "__main__":
    unittest.main()
