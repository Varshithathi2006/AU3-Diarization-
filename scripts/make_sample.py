#!/usr/bin/env python3
"""Generate the shareable synthetic sample input.

Two tone bursts with different pitches stand in for two speakers, so the
sample carries no one's voice and can be committed to the repository.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
OUT = Path(__file__).resolve().parent.parent / "samples" / "synthetic_two_bursts.wav"


def main() -> None:
    duration_s = 8.0
    t = np.arange(int(duration_s * SAMPLE_RATE)) / SAMPLE_RATE
    rng = np.random.default_rng(7)
    x = rng.standard_normal(t.size) * 0.002
    for start, end, freq in [(1.0, 3.0, 180), (3.6, 5.4, 260), (6.0, 7.2, 180)]:
        mask = (t >= start) & (t < end)
        envelope = np.minimum(1.0, np.minimum((t[mask] - start) * 10, (end - t[mask]) * 10))
        x[mask] += 0.45 * envelope * np.sin(2 * np.pi * freq * t[mask])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
