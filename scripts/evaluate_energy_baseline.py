#!/usr/bin/env python3
"""Score the energy-threshold VAD baseline on validation meeting(s).

This measures *speech detection only*: reference segments are collapsed
to a single "speech" label (union), so the DER decomposition reduces to
missed speech + false alarm. Speaker confusion is meaningless until
clustering exists, so it is not reported here.

Memory notes: the parquet has one row group, and pyarrow may decompress
the whole audio column chunk even for batch_size=1, so expect a peak of
roughly the uncompressed audio size. Meetings are processed one at a
time and freed before the next. Use --limit-seconds for a quick subset.

Requires pyarrow (requirements-data.txt). Never point this at the test
file for tuning.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pyarrow.parquet as pq  # noqa: E402

from au3.audio import decode_wav_bytes  # noqa: E402
from au3.der import diarization_error_rate  # noqa: E402
from au3.types import Segment  # noqa: E402
from au3.vad import VadConfig, energy_vad  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "data/ami/sdm/validation/0000.parquet",
    )
    parser.add_argument("--meeting", help="substring of the audio path, e.g. ES2011c")
    parser.add_argument("--max-meetings", type=int, default=1)
    parser.add_argument("--limit-seconds", type=float, default=None,
                        help="only score the first N seconds of each meeting")
    parser.add_argument("--offset-db", type=float, nargs="+", default=[6.0],
                        help="VAD threshold offset(s) above the noise floor")
    parser.add_argument("--noise-percentile", type=float, default=10.0)
    args = parser.parse_args()

    if "test" in {part.casefold() for part in args.parquet.parts}:
        raise SystemExit("refusing to tune the energy baseline on the test parquet")
    pf = pq.ParquetFile(args.parquet, memory_map=True, pre_buffer=False)
    done = 0
    for batch in pf.iter_batches(batch_size=1):
        if done >= args.max_meetings:
            break
        row = batch.to_pylist()[0]
        del batch
        path = row["audio"]["path"]
        if args.meeting and args.meeting not in path:
            del row
            gc.collect()
            continue

        waveform, sample_rate = decode_wav_bytes(
            row["audio"]["bytes"], max_duration_s=4 * 3600
        )
        reference = [
            Segment(speaker="speech", start=float(s), end=float(e))
            for s, e, _ in zip(
                row["timestamps_start"], row["timestamps_end"], row["speakers"]
            )
        ]
        del row
        gc.collect()

        duration_s = waveform.size / sample_rate
        if args.limit_seconds:
            keep = int(args.limit_seconds * sample_rate)
            waveform = waveform[:keep]
            reference = [
                Segment("speech", s.start, min(s.end, args.limit_seconds))
                for s in reference
                if s.start < args.limit_seconds
            ]
            duration_s = min(duration_s, args.limit_seconds)

        for offset in args.offset_db:
            config = VadConfig(
                offset_db=offset, noise_percentile=args.noise_percentile
            )
            hypothesis = energy_vad(waveform, sample_rate, config)
            for collar in (0.0, 0.25):
                result = diarization_error_rate(reference, hypothesis, collar=collar)
                print(json.dumps({
                    "meeting": path,
                    "scored_seconds": round(duration_s, 1),
                    "sample_rate": sample_rate,
                    "vad": {
                        "offset_db": offset,
                        "noise_percentile": config.noise_percentile,
                        "frame_ms": config.frame_ms,
                        "hop_ms": config.hop_ms,
                        "min_speech_s": config.min_speech_s,
                        "min_silence_s": config.min_silence_s,
                        "pad_s": config.pad_s,
                    },
                    "hypothesis_segments": len(hypothesis),
                    "reference_segments_collapsed": len(reference),
                    "collar_s": collar,
                    "score_overlap": True,
                    "missed_rate": round(result.missed_rate, 4),
                    "false_alarm_rate": round(result.false_alarm_rate, 4),
                    "vad_error_rate": round(result.der, 4),
                    "total_ref_speech_union_s": round(result.total_ref_s, 1),
                }))
        del waveform, reference
        gc.collect()
        done += 1

    if done == 0:
        raise SystemExit("no meeting matched (check --meeting / --parquet)")


if __name__ == "__main__":
    main()
