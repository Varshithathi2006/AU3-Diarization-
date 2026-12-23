#!/usr/bin/env python3
"""Score the energy-threshold VAD baseline on validation meeting(s).

This measures *speech detection only*: reference segments are collapsed
to a single "speech" label (union), so the shared interval scorer reports
missed speech + false alarm, not speaker diarization DER. Speaker confusion
is not part of this metric.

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
from au3.der import speech_activity_error_rate  # noqa: E402
from au3.types import Segment  # noqa: E402
from au3.vad import VadConfig, energy_vad  # noqa: E402


DEFAULT_OFFSET_DB = 5.0


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=root / "data/ami/sdm/validation/0000.parquet",
    )
    parser.add_argument(
        "--meeting",
        action="append",
        dest="meetings",
        help="meeting-path substring; repeat to select multiple meetings",
    )
    parser.add_argument("--max-meetings", type=int, default=1)
    parser.add_argument("--limit-seconds", type=float, default=None,
                        help="only score the first N seconds of each meeting")
    parser.add_argument("--offset-db", type=float, nargs="+",
                        default=[DEFAULT_OFFSET_DB],
                        help="VAD threshold offset(s) above the noise floor")
    parser.add_argument("--noise-percentile", type=float, default=10.0)
    parser.add_argument(
        "--output",
        type=Path,
        help="write per-meeting and pooled validation metrics as JSON",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if "test" in {part.casefold() for part in args.parquet.parts}:
        raise SystemExit("refusing to tune the energy baseline on the test parquet")
    pf = pq.ParquetFile(args.parquet, memory_map=True, pre_buffer=False)
    done = 0
    pooled: dict[tuple[float, float], dict[str, float]] = {}
    per_meeting: dict[float, dict[str, dict[str, float | int]]] = {
        offset: {} for offset in args.offset_db
    }
    for batch in pf.iter_batches(batch_size=1):
        if done >= args.max_meetings:
            break
        row = batch.to_pylist()[0]
        del batch
        path = row["audio"]["path"]
        if args.meetings and not any(meeting in path for meeting in args.meetings):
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
                pooled_result = speech_activity_error_rate(
                    reference, hypothesis, collar=collar
                )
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
                    "missed_rate": round(pooled_result.missed_rate, 4),
                    "false_alarm_rate": round(pooled_result.false_alarm_rate, 4),
                    "vad_error_rate": round(pooled_result.der, 4),
                    "total_ref_s_after_collar": round(pooled_result.total_ref_s, 1),
                }))
                if collar == 0.25:
                    per_meeting[offset][path] = {
                        "missed_s": pooled_result.missed_s,
                        "false_alarm_s": pooled_result.false_alarm_s,
                        "total_ref_s_after_collar": pooled_result.total_ref_s,
                        "missed_rate": pooled_result.missed_rate,
                        "false_alarm_rate": pooled_result.false_alarm_rate,
                        "vad_error_rate": pooled_result.der,
                    }
                totals = pooled.setdefault(
                    (offset, collar),
                    {"missed_s": 0.0, "false_alarm_s": 0.0, "total_ref_s": 0.0},
                )
                totals["missed_s"] += pooled_result.missed_s
                totals["false_alarm_s"] += pooled_result.false_alarm_s
                totals["total_ref_s"] += pooled_result.total_ref_s
        del waveform, reference
        gc.collect()
        done += 1

    if done == 0:
        raise SystemExit("no meeting matched (check --meeting / --parquet)")
    pooled_output: dict[str, dict[str, dict[str, float | int | bool]]] = {}
    for (offset, collar), totals in sorted(pooled.items()):
        total_ref = float(totals["total_ref_s"])
        missed = float(totals["missed_s"])
        false_alarm = float(totals["false_alarm_s"])
        pooled_metrics: dict[str, float | int | bool] = {
            "meetings_scored": done,
            "offset_db": offset,
            "collar_s": collar,
            "score_overlap": True,
            "missed_s": round(missed, 3),
            "false_alarm_s": round(false_alarm, 3),
            "total_ref_s_after_collar": round(total_ref, 3),
            "missed_rate": round(missed / total_ref, 4),
            "false_alarm_rate": round(false_alarm / total_ref, 4),
            "vad_error_rate": round((missed + false_alarm) / total_ref, 4),
        }
        pooled_output.setdefault(str(offset), {})[str(collar)] = pooled_metrics
        print(json.dumps({
            "pooled": pooled_metrics
        }))
    if args.output:
        report = {
            "dataset": "diarizers-community/ami sdm validation",
            "configuration": {
                "offset_db": args.offset_db,
                "noise_percentile": args.noise_percentile,
                "frame_ms": VadConfig.frame_ms,
                "hop_ms": VadConfig.hop_ms,
                "min_speech_s": VadConfig.min_speech_s,
                "min_silence_s": VadConfig.min_silence_s,
                "pad_s": VadConfig.pad_s,
                "scored_meetings": done,
                "limit_seconds": args.limit_seconds,
            },
            "scoring": {
                "metric": (
                    "(missed_s + false_alarm_s) / total_ref_s_after_collar"
                ),
                "reference": "all reference turns collapsed to one speech label",
                "collars_s": [0.0, 0.25],
                "score_overlap": True,
            },
            "per_meeting": {
                str(offset): entries for offset, entries in per_meeting.items()
            },
            "pooled": pooled_output,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
