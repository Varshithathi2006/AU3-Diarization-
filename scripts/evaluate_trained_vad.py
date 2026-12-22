#!/usr/bin/env python3
"""Score the trained speech detector on the tune meetings.

Uses the cached features from scripts/train_vad.py --extract-only and
the exported weights (numpy inference, exactly what the product runs).
Scoring is identical to the energy-baseline evaluation: union-speech
reference, collar 0.25 s, overlap scored. Never point this at test
data for tuning.

Example:
    python scripts/evaluate_trained_vad.py --sweep
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from au3.trained_vad import load_trained_vad  # noqa: E402
from au3.vad import VadConfig  # noqa: E402
from train_vad import TUNE_MEETINGS, load_meeting, score_probabilities  # noqa: E402


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=root / "data/cache")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--sweep", action="store_true",
                        help="also print pooled error vs threshold")
    args = parser.parse_args()

    vad = load_trained_vad(args.weights)
    meetings = {n: load_meeting(args.cache_dir / f"{n}.npz")
                for n in TUNE_MEETINGS}
    probs = {}
    for name, meeting in meetings.items():
        feats = meeting["features"].astype(np.float32)
        started = time.time()
        logits = vad.logits_from_features(feats)
        elapsed = time.time() - started
        probs[name] = 1.0 / (1.0 + np.exp(-logits))
        print(f"{name}: {len(feats)} frames "
              f"({float(meeting['duration_s']) / 60:.1f} min audio) "
              f"inference {elapsed:.2f}s "
              f"({float(meeting['duration_s']) / max(elapsed, 1e-9):.0f}x realtime, "
              f"features pre-extracted)")

    post = vad._post_config()
    scores = score_probabilities(meetings, probs, vad.threshold, post)
    print(json.dumps({
        "model": vad.version,
        "threshold": vad.threshold,
        "post_processing": {
            "min_silence_s": post.min_silence_s,
            "min_speech_s": post.min_speech_s,
            "pad_s": post.pad_s,
        },
        "scoring": "union-speech reference, collar 0.25s, overlap scored",
        **scores,
    }, indent=2))

    if args.sweep:
        print("threshold sweep (pooled tune, chosen post-processing):")
        for threshold in np.arange(0.2, 0.81, 0.05):
            pooled = score_probabilities(
                meetings, probs, float(threshold), post
            )["pooled"]
            print(f"  {threshold:.2f}  missed {pooled['missed_rate']:.3f}  "
                  f"false-alarm {pooled['false_alarm_rate']:.3f}  "
                  f"error {pooled['vad_error_rate']:.3f}")


if __name__ == "__main__":
    main()
