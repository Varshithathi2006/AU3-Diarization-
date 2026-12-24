#!/usr/bin/env python3
"""Compare original and overlap-aware diarization on AMI annotations.

Example:
    python scripts/evaluate_overlap_diarization.py \
        --parquet data/ami/sdm/test/0000.parquet --first-meetings 1 \
        --output results/overlap_test.json

This script only scores the supplied parquet; it never tunes model settings.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pyarrow.parquet as pq

from au3.audio import decode_wav_bytes
from au3.der import diarization_error_rate, overlap_detection_metrics
from au3.overlap import load_overlap_detector, restrict_overlaps
from au3.speaker import ECAPAEmbedder, diarize, speaker_settings
from au3.trained_vad import load_trained_vad
from au3.types import Segment

DER_COLLAR_S = 0.25


def reference_from_row(row: dict) -> list[Segment]:
    return [
        Segment(str(speaker), float(start), float(end))
        for start, end, speaker in zip(
            row["timestamps_start"], row["timestamps_end"], row["speakers"]
        )
    ]


def clip_reference(reference: list[Segment], duration_s: float) -> list[Segment]:
    clipped = []
    for segment in reference:
        start = max(0.0, segment.start)
        end = min(duration_s, segment.end)
        if end > start:
            clipped.append(Segment(segment.speaker, start, end))
    return clipped


def score(
    reference: list[Segment],
    hypothesis: list[Segment],
    *,
    overlap_only: bool = False,
    non_overlap_only: bool = False,
) -> dict[str, float]:
    result = diarization_error_rate(
        reference,
        hypothesis,
        collar=DER_COLLAR_S,
        score_overlap=not non_overlap_only,
        overlap_only=overlap_only,
    )
    return {
        "der": result.der,
        "missed_rate": result.missed_rate,
        "false_alarm_rate": result.false_alarm_rate,
        "confusion_rate": result.confusion_rate,
        "missed_s": result.missed_s,
        "false_alarm_s": result.false_alarm_s,
        "confusion_s": result.confusion_s,
        "total_ref_s": result.total_ref_s,
        "speaker_count_estimate": len({segment.speaker for segment in hypothesis}),
    }


def _pool_der(scores: list[dict[str, float]]) -> dict[str, float]:
    totals = {
        key: sum(result[key] for result in scores)
        for key in ("missed_s", "false_alarm_s", "confusion_s", "total_ref_s")
    }
    denominator = totals["total_ref_s"]
    return {
        "der": (
            (totals["missed_s"] + totals["false_alarm_s"] + totals["confusion_s"])
            / denominator
            if denominator
            else 0.0
        ),
        "missed_rate": totals["missed_s"] / denominator if denominator else 0.0,
        "false_alarm_rate": (
            totals["false_alarm_s"] / denominator if denominator else 0.0
        ),
        "confusion_rate": (
            totals["confusion_s"] / denominator if denominator else 0.0
        ),
        **totals,
    }


def _pool_overlap(metrics: list[dict[str, float]]) -> dict[str, float]:
    totals = {
        key: sum(result[key] for result in metrics)
        for key in ("true_positive_s", "false_positive_s", "false_negative_s")
    }
    precision_denominator = totals["true_positive_s"] + totals["false_positive_s"]
    recall_denominator = totals["true_positive_s"] + totals["false_negative_s"]
    precision = (
        totals["true_positive_s"] / precision_denominator
        if precision_denominator
        else 0.0
    )
    recall = (
        totals["true_positive_s"] / recall_denominator
        if recall_denominator
        else 0.0
    )
    return {
        **totals,
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
    }


def iter_meetings(parquet: Path, first_n: int | None = None):
    parquet_file = pq.ParquetFile(parquet, memory_map=True, pre_buffer=False)
    for index, batch in enumerate(parquet_file.iter_batches(batch_size=1)):
        row = batch.to_pylist()[0]
        del batch
        yield f"meeting-{index + 1}", row
        del row
        gc.collect()
        if first_n is not None and index + 1 >= first_n:
            return


def evaluate(
    parquet: Path,
    first_n: int | None = None,
    max_duration_s: float = 180.0,
) -> dict:
    if max_duration_s <= 0:
        raise ValueError("max_duration_s must be positive")
    vad = load_trained_vad()
    overlap_detector = load_overlap_detector()
    embedder = ECAPAEmbedder()
    window_s, hop_s, distance_threshold = speaker_settings()
    per_meeting: dict[str, dict] = {}

    for name, row in iter_meetings(parquet, first_n):
        waveform, sample_rate = decode_wav_bytes(
            row["audio"]["bytes"], max_duration_s=4 * 3600
        )
        audio_path = row["audio"]["path"]
        waveform = waveform[: int(round(max_duration_s * sample_rate))]
        duration_s = waveform.size / sample_rate
        reference = clip_reference(reference_from_row(row), duration_s)
        del row
        speech = vad.segments(waveform, sample_rate)
        overlap_regions = restrict_overlaps(overlap_detector.regions(waveform, sample_rate), speech)
        baseline = diarize(
            waveform,
            sample_rate,
            speech,
            embedder=embedder,
            window_s=window_s,
            hop_s=hop_s,
            distance_threshold=distance_threshold,
        )
        overlap_aware = diarize(
            waveform,
            sample_rate,
            speech,
            embedder=embedder,
            window_s=window_s,
            hop_s=hop_s,
            distance_threshold=distance_threshold,
            overlap_regions=overlap_regions,
        )
        reference_overlap_metrics = overlap_detection_metrics(
            reference,
            [region.as_segment() for region in overlap_regions],
            collar=DER_COLLAR_S,
        )
        per_meeting[name] = {
            "audio_path": audio_path,
            "duration_s": duration_s,
            "evaluation_duration_s": duration_s,
            "reference_overlap_regions": len(_reference_overlap_regions(reference)),
            "detected_overlap_regions": len(overlap_regions),
            "overlap_detection": reference_overlap_metrics,
            "baseline": {
                "all_speech": score(reference, baseline),
                "non_overlap_speech": score(
                    reference, baseline, non_overlap_only=True
                ),
                "overlap_speech": score(reference, baseline, overlap_only=True),
            },
            "overlap_aware": {
                "all_speech": score(reference, overlap_aware),
                "non_overlap_speech": score(
                    reference, overlap_aware, non_overlap_only=True
                ),
                "overlap_speech": score(
                    reference, overlap_aware, overlap_only=True
                ),
            },
        }
        print(
            f"{name} ({audio_path}): baseline DER="
            f"{per_meeting[name]['baseline']['all_speech']['der']:.3f}, "
            f"overlap-aware DER="
            f"{per_meeting[name]['overlap_aware']['all_speech']['der']:.3f}, "
            f"overlap F1={reference_overlap_metrics['f1']:.3f}",
            flush=True,
        )
        del waveform, reference, speech, baseline, overlap_aware
        gc.collect()

    return {
        "parquet": str(parquet),
        "scoring": {
            "collar_s": DER_COLLAR_S,
            "all_speech": "overlap scored",
            "non_overlap_speech": "reference-overlap intervals excluded",
            "overlap_speech": "only reference-overlap intervals scored",
            "overlap_detection": "duration precision/recall outside reference collars",
            "max_duration_s_per_meeting": max_duration_s,
        },
        "configuration": {
            "window_s": window_s,
            "hop_s": hop_s,
            "distance_threshold": distance_threshold,
            "overlap_threshold": overlap_detector.threshold,
        },
        "meetings": per_meeting,
        "pooled": {
            "baseline": {
                region: _pool_der(
                    [meeting["baseline"][region] for meeting in per_meeting.values()]
                )
                for region in ("all_speech", "non_overlap_speech", "overlap_speech")
            },
            "overlap_aware": {
                region: _pool_der(
                    [
                        meeting["overlap_aware"][region]
                        for meeting in per_meeting.values()
                    ]
                )
                for region in ("all_speech", "non_overlap_speech", "overlap_speech")
            },
            "overlap_detection": _pool_overlap(
                [meeting["overlap_detection"] for meeting in per_meeting.values()]
            ),
        },
    }


def _reference_overlap_regions(reference: list[Segment]):
    """Return contiguous spans with at least two distinct reference speakers."""
    events: dict[float, list[tuple[str, int]]] = {}
    for segment in reference:
        events.setdefault(segment.start, []).append((segment.speaker, 1))
        events.setdefault(segment.end, []).append((segment.speaker, -1))
    boundaries = sorted(events)
    active: Counter[str] = Counter()
    regions: list[Segment] = []
    for index, start in enumerate(boundaries[:-1]):
        for speaker, delta in events[start]:
            active[speaker] += delta
            if active[speaker] <= 0:
                del active[speaker]
        end = boundaries[index + 1]
        if len(active) >= 2 and end > start:
            if regions and regions[-1].end == start:
                previous = regions.pop()
                regions.append(Segment("overlap", previous.start, end))
            else:
                regions.append(Segment("overlap", start, end))
    return regions


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        required=True,
        help="AMI validation or held-out test parquet; no tuning is performed",
    )
    parser.add_argument("--first-meetings", type=int)
    parser.add_argument("--max-duration-s", type=float, default=180.0)
    parser.add_argument(
        "--output", type=Path, default=root / "results" / "overlap_evaluation.json"
    )
    args = parser.parse_args()
    if args.first_meetings is not None and args.first_meetings <= 0:
        parser.error("--first-meetings must be positive")
    if args.max_duration_s <= 0:
        parser.error("--max-duration-s must be positive")
    result = evaluate(
        args.parquet,
        first_n=args.first_meetings,
        max_duration_s=args.max_duration_s,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
