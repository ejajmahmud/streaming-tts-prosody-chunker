"""CLI entrypoint for streaming-tts-prosody-chunker."""
import argparse
import json
import sys
from typing import List, Optional

from .core import ProsodyChunkerError, chunk_token_stream


DEMO_TEXT = (
    "Dr. Elena Vance measured 3.14 ms latency, e.g. across edge nodes! "
    "Wait... did the failover trigger at 99.9% load, or did it queue cleanly? "
    "Let's inspect the logs, verify the cache, and confirm status."
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="streaming-tts-prosody-chunker",
        description="Segment streaming LLM tokens at natural TTS prosodic boundaries.",
    )
    parser.add_argument("--text", default=None, help="Input text to simulate token-by-token streaming")
    parser.add_argument("--min-chars", type=int, default=20, help="Minimum chunk characters")
    parser.add_argument("--soft-max", type=int, default=75, help="Soft max chars before clause split")
    parser.add_argument("--hard-max", type=int, default=140, help="Hard max chars per chunk")
    parser.add_argument("--demo", action="store_true", help="Run built-in abbreviation & prosody demo")
    args = parser.parse_args(argv)

    try:
        source = args.text if args.text is not None else DEMO_TEXT
        # Simulate token deltas (~word-level with trailing space)
        words = source.split(" ")
        tokens = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
        chunks, ttfa = chunk_token_stream(
            tokens,
            min_chunk_chars=args.min_chars,
            soft_max_chars=args.soft_max,
            hard_max_chars=args.hard_max,
        )
        payload = {
            "status": "ok",
            "total_tokens": len(tokens),
            "ttfa_tokens": ttfa,
            "chunks": [c.to_dict() for c in chunks],
        }
        print(json.dumps(payload, indent=2))
        return 0
    except ProsodyChunkerError as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
