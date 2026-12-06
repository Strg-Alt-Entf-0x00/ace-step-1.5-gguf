#!/usr/bin/env python3
"""Create a deterministic synthetic WAV fixture for pipeline smoke benchmarks."""

from __future__ import annotations

import argparse
import math
import sys
import wave
from array import array
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / ".data" / "benchmarks" / "synthetic-reference.wav"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--duration", type=int, default=10)
    args = parser.parse_args()
    if args.duration < 1:
        parser.error("--duration must be at least one second")

    sample_rate = 48_000
    pcm = array("h")
    for frame in range(sample_rate * args.duration):
        time_seconds = frame / sample_rate
        left = int(
            4_000
            * (
                math.sin(2 * math.pi * 220 * time_seconds)
                + 0.4 * math.sin(2 * math.pi * 440 * time_seconds)
            )
        )
        right = int(
            4_000
            * (
                math.sin(2 * math.pi * 277.18 * time_seconds)
                + 0.4 * math.sin(2 * math.pi * 554.37 * time_seconds)
            )
        )
        pcm.extend((left, right))

    if sys.byteorder != "little":
        pcm.byteswap()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())
    print(
        f"{output}: {output.stat().st_size} bytes, "
        f"{args.duration}s, PCM16 stereo at {sample_rate}Hz"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
