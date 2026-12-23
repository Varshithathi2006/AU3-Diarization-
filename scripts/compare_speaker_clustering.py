#!/usr/bin/env python3
"""Run a small speaker-clustering comparison on the two validation tune meetings.

Example:
    python scripts/compare_speaker_clustering.py \
        --parquet data/ami/sdm/validation/0000.parquet

This script is deliberately restricted to the fixed validation meeting IDs.
It never reads the held-out test parquet.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from au3.audio import decode_wav_bytes
from au3.der import diarization_error_rate
from au3.speaker import (
    MODEL_VERSION,
    ECAPAEmbedder,
    SpeakerWindow,
    cluster_embeddings_many,
    make_windows,
    windows_to_segments,
)
from au3.trained_vad import load_trained_vad
from au3.types import Segment
from evaluate_diarization import (
    DER_COLLAR_S,
    TUNE_MEETINGS,
    _collar_intervals,
    clip_segments,
    iter_meetings,
    oracle_speech_regions,
    reference_from_row,
    score,
    tune_ranges,
)

WINDOW_S = 2.0
HOP_S = 2.0
DISTANCE_THRESHOLDS = (0.85, 0.9, 0.925)
LINKAGE_METHODS = ("average", "complete")
MINIMUM_REGION_DURATIONS_S = (0.0, 0.5)
SPEECH_SOURCES = ("trained_vad", "oracle_union")


def _filter_short_regions(
    segments: list[Segment], minimum_duration_s: float
) -> tuple[list[Segment], float]:
    kept = [
        segment for segment in segments
        if segment.duration + 1e-12 >= minimum_duration_s
    ]
    discarded_duration_s = sum(
        segment.duration for segment in segments
        if segment.duration + 1e-12 < minimum_duration_s
    )
    return kept, discarded_duration_s


def _reference_overlap_regions(reference: list[Segment]) -> list[tuple[float, float]]:
    events: dict[float, list[tuple[str, int]]] = defaultdict(list)
    points: set[float] = set()
    for segment in reference:
        points.update((segment.start, segment.end))
        events[segment.start].append((segment.speaker, 1))
        events[segment.end].append((segment.speaker, -1))

    active: dict[str, int] = {}
    overlaps: list[tuple[float, float]] = []
    ordered = sorted(points)
    for start, end in zip(ordered, ordered[1:]):
        for speaker, delta in events[start]:
            active[speaker] = active.get(speaker, 0) + delta
            if active[speaker] <= 0:
                del active[speaker]
        if end - start > 1e-12 and len(active) > 1:
            if overlaps and start <= overlaps[-1][1]:
                overlaps[-1] = (overlaps[-1][0], end)
            else:
                overlaps.append((start, end))
    return overlaps


def _window_diagnostics(
    windows: list[SpeakerWindow],
    reference: list[Segment],
    overlap_regions: list[tuple[float, float]],
) -> dict[str, int]:
    return {
        "window_count": len(windows),
        "shorter_than_window_s_count": sum(
            window.end - window.start < WINDOW_S - 1e-9
            for window in windows
        ),
        "windows_intersecting_multiple_reference_speakers": sum(
            len({
                segment.speaker for segment in reference
                if segment.start < window.end and segment.end > window.start
            }) > 1
            for window in windows
        ),
        "windows_intersecting_simultaneous_reference_overlap": sum(
            any(
                start < window.end and end > window.start
                for start, end in overlap_regions
            )
            for window in windows
        ),
    }


def _error_components_by_overlap(
    reference: list[Segment], hypothesis: list[Segment]
) -> dict[str, float]:
    """Split official missed/confusion speaker-time without changing DER scoring."""
    result = diarization_error_rate(
        reference,
        hypothesis,
        collar=DER_COLLAR_S,
        score_overlap=True,
    )
    events: dict[float, list[tuple[bool, str, int]]] = defaultdict(list)
    points = {0.0}
    for is_reference, segments in ((True, reference), (False, hypothesis)):
        for segment in segments:
            points.update((segment.start, segment.end))
            events[segment.start].append((is_reference, segment.speaker, 1))
            events[segment.end].append((is_reference, segment.speaker, -1))
    collars = _collar_intervals(reference, DER_COLLAR_S)
    points.update(time for interval in collars for time in interval)

    ref_counts: dict[str, int] = {}
    hyp_counts: dict[str, int] = {}
    collar_index = 0
    totals = {
        "missed_speaker_time_non_overlap_s": 0.0,
        "missed_speaker_time_overlap_s": 0.0,
        "speaker_confusion_non_overlap_s": 0.0,
        "speaker_confusion_overlap_s": 0.0,
    }
    ordered = sorted(points)
    for start, end in zip(ordered, ordered[1:]):
        for is_reference, speaker, delta in events[start]:
            counts = ref_counts if is_reference else hyp_counts
            counts[speaker] = counts.get(speaker, 0) + delta
            if counts[speaker] <= 0:
                del counts[speaker]
        duration = end - start
        if duration <= 1e-12:
            continue
        midpoint = (start + end) / 2
        while collar_index < len(collars) and collars[collar_index][1] <= midpoint:
            collar_index += 1
        if (
            collar_index < len(collars)
            and collars[collar_index][0] <= midpoint < collars[collar_index][1]
        ):
            continue

        ref_speakers = set(ref_counts)
        if not ref_speakers:
            continue
        hyp_speakers = set(hyp_counts)
        is_overlap = len(ref_speakers) > 1
        category = "overlap" if is_overlap else "non_overlap"
        missed = max(0, len(ref_speakers) - len(hyp_speakers)) * duration
        correct = sum(
            result.mapping.get(speaker) in hyp_speakers
            for speaker in ref_speakers
        )
        confusion = (
            min(len(ref_speakers), len(hyp_speakers)) - correct
        ) * duration
        totals[f"missed_speaker_time_{category}_s"] += missed
        totals[f"speaker_confusion_{category}_s"] += confusion

    if not math.isclose(
        totals["missed_speaker_time_non_overlap_s"]
        + totals["missed_speaker_time_overlap_s"],
        result.missed_s,
        rel_tol=1e-9,
        abs_tol=1e-7,
    ):
        raise AssertionError("overlap missed-time split disagrees with official DER")
    if not math.isclose(
        totals["speaker_confusion_non_overlap_s"]
        + totals["speaker_confusion_overlap_s"],
        result.confusion_s,
        rel_tol=1e-9,
        abs_tol=1e-7,
    ):
        raise AssertionError("overlap confusion split disagrees with official DER")
    return totals


def _pooled_results(records: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        key = (
            record["speech_source"],
            record["minimum_speech_region_s"],
            record["linkage_method"],
            record["distance_threshold"],
        )
        grouped[key].append(record)

    pooled = []
    for (source, minimum_s, method, threshold), meetings in grouped.items():
        totals = {
            name: sum(meeting["der"][name] for meeting in meetings)
            for name in ("missed_s", "false_alarm_s", "confusion_s", "total_ref_s")
        }
        denominator = totals["total_ref_s"]
        missed_by_overlap = {
            name: sum(meeting["overlap_diagnostics"][name] for meeting in meetings)
            for name in (
                "missed_speaker_time_non_overlap_s",
                "missed_speaker_time_overlap_s",
                "speaker_confusion_non_overlap_s",
                "speaker_confusion_overlap_s",
            )
        }
        count_errors = [
            abs(meeting["speaker_count_estimate"]
                - meeting["reference_speaker_count"])
            for meeting in meetings
        ]
        pooled.append({
            "speech_source": source,
            "minimum_speech_region_s": minimum_s,
            "linkage_method": method,
            "distance_threshold": threshold,
            "meeting_speaker_count_estimates": {
                meeting["meeting"]: meeting["speaker_count_estimate"]
                for meeting in meetings
            },
            "sum_absolute_speaker_count_error": sum(count_errors),
            "pooled_der": {
                **totals,
                "missed_rate": totals["missed_s"] / denominator,
                "false_alarm_rate": totals["false_alarm_s"] / denominator,
                "confusion_rate": totals["confusion_s"] / denominator,
                "der": sum(
                    totals[name]
                    for name in ("missed_s", "false_alarm_s", "confusion_s")
                ) / denominator,
            },
            "overlap_diagnostics": missed_by_overlap,
        })
    return sorted(
        pooled,
        key=lambda row: (
            row["speech_source"],
            row["minimum_speech_region_s"],
            row["linkage_method"],
            row["distance_threshold"],
        ),
    )


def run_experiment(parquet: Path, output: Path) -> dict:
    if any("test" in part.casefold() for part in parquet.parts):
        raise ValueError("the clustering comparison is restricted to validation data")
    config_path = Path(__file__).resolve().parents[1] / "models" / "speaker_config.json"
    frozen_config = json.loads(config_path.read_text(encoding="utf-8"))
    window_s = float(frozen_config["window_s"])
    hop_s = float(frozen_config["hop_s"])
    if not math.isclose(window_s, WINDOW_S) or not math.isclose(hop_s, HOP_S):
        raise ValueError("experiment window/hop must match this script's declared grid")
    if float(frozen_config["distance_threshold"]) not in DISTANCE_THRESHOLDS:
        raise ValueError("the frozen threshold must be included in the tested range")

    vad = load_trained_vad()
    embedder = ECAPAEmbedder()
    if not embedder.ensure_ready():
        raise RuntimeError(
            "ECAPA model is unavailable: "
            f"{embedder.dependency_error or embedder.load_error}"
        )

    records: list[dict] = []
    seen_meetings: list[str] = []
    for meeting, audio_path, row in iter_meetings(parquet, list(TUNE_MEETINGS)):
        print(f"loading validation meeting: {meeting}", flush=True)
        waveform, sample_rate = decode_wav_bytes(
            row["audio"]["bytes"], max_duration_s=4 * 3600
        )
        reference = reference_from_row(row)
        del row
        duration_s = waveform.size / sample_rate
        ranges = tune_ranges(duration_s)
        detected_speech = vad.segments(waveform, sample_rate)
        print(
            f"VAD ready: {meeting}, sampled_audio_s="
            f"{sum(end - start for start, end in ranges):.0f}, "
            f"speech_regions={len(detected_speech)}",
            flush=True,
        )
        overlap_regions = _reference_overlap_regions(reference)
        sampled_reference: list[Segment] = []
        for start_s, end_s in ranges:
            sampled_reference.extend(clip_segments(reference, start_s, end_s))
        reference_speaker_count = len(
            {segment.speaker for segment in sampled_reference}
        )

        for source in SPEECH_SOURCES:
            source_regions = (
                detected_speech
                if source == "trained_vad"
                else oracle_speech_regions(reference)
            )
            for minimum_region_s in MINIMUM_REGION_DURATIONS_S:
                windows: list[SpeakerWindow] = []
                sampled_speech: list[Segment] = []
                discarded_region_duration_s = 0.0
                for start_s, end_s in ranges:
                    start_sample = int(round(start_s * sample_rate))
                    end_sample = int(round(end_s * sample_rate))
                    chunk = waveform[start_sample:end_sample]
                    absolute_regions = clip_segments(
                        source_regions, start_s, end_s
                    )
                    filtered_regions, discarded_s = _filter_short_regions(
                        absolute_regions, minimum_region_s
                    )
                    discarded_region_duration_s += discarded_s
                    sampled_speech.extend(filtered_regions)
                    local_regions = [
                        Segment(
                            region.speaker,
                            region.start - start_s,
                            region.end - start_s,
                        )
                        for region in filtered_regions
                    ]
                    chunk_windows = make_windows(
                        chunk,
                        sample_rate,
                        local_regions,
                        embedder,
                        window_s,
                        hop_s,
                    )
                    windows.extend(
                        SpeakerWindow(
                            window.start + start_s,
                            window.end + start_s,
                            window.embedding,
                        )
                        for window in chunk_windows
                    )

                context = _window_diagnostics(
                    windows, sampled_reference, overlap_regions
                )
                for method in LINKAGE_METHODS:
                    labels_by_threshold = (
                        cluster_embeddings_many(
                            np.stack([window.embedding for window in windows]),
                            DISTANCE_THRESHOLDS,
                            linkage_method=method,
                        )
                        if windows
                        else {}
                    )
                    for threshold in DISTANCE_THRESHOLDS:
                        hypothesis = windows_to_segments(
                            windows,
                            sampled_speech,
                            distance_threshold=threshold,
                            labels=labels_by_threshold.get(threshold),
                        )
                        result = score(sampled_reference, hypothesis)
                        records.append({
                            "meeting": meeting,
                            "audio_path": audio_path,
                            "sampled_audio_s": sum(
                                end - start for start, end in ranges
                            ),
                            "speech_source": source,
                            "minimum_speech_region_s": minimum_region_s,
                            "discarded_speech_region_duration_s":
                                discarded_region_duration_s,
                            "window_s": window_s,
                            "hop_s": hop_s,
                            "linkage_method": method,
                            "distance_threshold": threshold,
                            "reference_speaker_count": reference_speaker_count,
                            "speaker_count_estimate":
                                result["speaker_count_estimate"],
                            "der": result,
                            "overlap_diagnostics": _error_components_by_overlap(
                                sampled_reference, hypothesis
                            ),
                            "embedding_window_diagnostics": context,
                        })
                print(
                    f"validation embeddings ready: {meeting}, source={source}, "
                    f"min_region={minimum_region_s:.1f}s, "
                    f"windows={len(windows)}",
                    flush=True,
                )

        seen_meetings.append(meeting)
        del waveform, reference, detected_speech, source_regions, windows
        gc.collect()

    if set(seen_meetings) != set(TUNE_MEETINGS):
        raise RuntimeError(
            f"expected validation meetings {TUNE_MEETINGS}, got {seen_meetings}"
        )
    pooled = _pooled_results(records)
    full_system = [row for row in pooled if row["speech_source"] == "trained_vad"]
    recommended = min(
        full_system,
        key=lambda row: (
            row["sum_absolute_speaker_count_error"],
            row["pooled_der"]["der"],
        ),
    )
    result = {
        "data_split": "validation",
        "validation_meetings": seen_meetings,
        "tuning_sample_seconds_per_meeting":
            records[0]["sampled_audio_s"] if records else 0.0,
        "speaker_model": MODEL_VERSION,
        "scoring": {"collar_s": DER_COLLAR_S, "score_overlap": True},
        "baseline_config": frozen_config,
        "tested_configuration_grid": {
            "window_s": window_s,
            "hop_s": hop_s,
            "minimum_speech_region_s": list(MINIMUM_REGION_DURATIONS_S),
            "linkage_methods": list(LINKAGE_METHODS),
            "distance_thresholds": list(DISTANCE_THRESHOLDS),
            "speech_sources": list(SPEECH_SOURCES),
        },
        "selection_rule": (
            "Among trained-VAD configurations, minimize the sum of absolute "
            "speaker-count errors on validation, then pooled DER."
        ),
        "recommended_validation_configuration": recommended,
        "per_meeting_results": records,
        "pooled_results": pooled,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/ami/sdm/validation/0000.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/speaker_clustering_validation.json"),
    )
    args = parser.parse_args()
    if any("test" in part.casefold() for part in args.parquet.parts):
        parser.error("this validation experiment refuses test-set paths")
    if not args.parquet.is_file():
        parser.error(f"validation parquet not found: {args.parquet}")
    result = run_experiment(args.parquet, args.output)
    for row in result["pooled_results"]:
        print(
            f"{row['speech_source']:11s} min={row['minimum_speech_region_s']:.1f}s "
            f"{row['linkage_method']:8s} d={row['distance_threshold']:.3f} "
            f"DER={row['pooled_der']['der']:.4f} "
            f"counts={row['meeting_speaker_count_estimates']}",
            flush=True,
        )
    print(
        "recommended validation config:",
        json.dumps(result["recommended_validation_configuration"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
