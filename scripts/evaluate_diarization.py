#!/usr/bin/env python3
"""Tune on validation or score a frozen system on held-out AMI meetings.

Examples:
    python scripts/evaluate_diarization.py --tune
    python scripts/evaluate_diarization.py --parquet data/ami/sdm/test/0000.parquet \
        --first-meetings 3 --config models/speaker_config.json \
        --output results/test.json --timeline results/test_timeline.svg

Never use --tune with the test parquet.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from au3.audio import decode_wav_bytes  # noqa: E402
from au3.der import DerResult, diarization_error_rate  # noqa: E402
from au3.features import labels_for_frames  # noqa: E402
from au3.speaker import (
    ECAPAEmbedder,
    SpeakerWindow,
    cluster_embeddings_many,
    diarize,
    make_windows,
    windows_to_segments,
)  # noqa: E402
from au3.trained_vad import load_trained_vad  # noqa: E402
from au3.types import Segment  # noqa: E402

TUNE_MEETINGS = ("TS3004d", "ES2011c")
WINDOW_GRID = (1.0, 1.5, 2.0)
DISTANCE_GRID = (0.8, 0.85, 0.9, 0.925, 0.95, 0.975)
TUNE_CLIP_S = 180.0


def reference_from_row(row: dict) -> list[Segment]:
    return [
        Segment(str(speaker), float(start), float(end))
        for start, end, speaker in zip(
            row["timestamps_start"], row["timestamps_end"], row["speakers"]
        )
    ]


def tune_ranges(duration_s: float) -> list[tuple[float, float]]:
    """Choose up to two deterministic, separated three-minute tune excerpts."""
    if duration_s <= 2 * TUNE_CLIP_S:
        return [(0.0, duration_s)]
    starts = sorted(
        max(0.0, min(duration_s - TUNE_CLIP_S, duration_s * fraction))
        for fraction in (0.15, 0.65)
    )
    return [(start, min(duration_s, start + TUNE_CLIP_S)) for start in starts]


def clip_segments(
    segments: list[Segment], start_s: float, end_s: float
) -> list[Segment]:
    clipped = []
    for segment in segments:
        start = max(segment.start, start_s)
        end = min(segment.end, end_s)
        if end > start:
            clipped.append(Segment(segment.speaker, start, end))
    return clipped


def rates(result: DerResult) -> dict[str, float]:
    return {
        "missed_rate": result.missed_rate,
        "false_alarm_rate": result.false_alarm_rate,
        "confusion_rate": result.confusion_rate,
        "der": result.der,
    }


def pool(results: dict[str, dict]) -> dict[str, float]:
    totals = {
        key: sum(value[key] for value in results.values())
        for key in ("missed_s", "false_alarm_s", "confusion_s", "total_ref_s")
    }
    denominator = totals["total_ref_s"]
    return {
        "missed_rate": totals["missed_s"] / denominator,
        "false_alarm_rate": totals["false_alarm_s"] / denominator,
        "confusion_rate": totals["confusion_s"] / denominator,
        "der": (
            totals["missed_s"] + totals["false_alarm_s"] + totals["confusion_s"]
        ) / denominator,
        **totals,
    }


def score(
    reference: list[Segment], hypothesis: list[Segment]
) -> dict[str, float | int]:
    result = diarization_error_rate(reference, hypothesis, collar=0.25)
    return {
        **rates(result),
        "missed_s": result.missed_s,
        "false_alarm_s": result.false_alarm_s,
        "confusion_s": result.confusion_s,
        "total_ref_s": result.total_ref_s,
        "speaker_count_estimate": len({s.speaker for s in hypothesis}),
    }


def iter_meetings(parquet: Path, names: list[str], first_n: int | None = None):
    """Yield only requested rows; no test labels are read during tuning."""
    parquet_file = pq.ParquetFile(parquet, memory_map=True, pre_buffer=False)
    found: set[str] = set()
    for batch in parquet_file.iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        del batch
        audio_path = row["audio"]["path"]
        if names:
            meeting = next((name for name in names if name in audio_path), None)
        elif first_n is not None and len(found) < first_n:
            meeting = f"test-meeting-{len(found) + 1}"
        else:
            meeting = None
        if meeting is None or meeting in found:
            del row
            gc.collect()
            continue
        found.add(meeting)
        yield meeting, audio_path, row
        del row
        gc.collect()
        if first_n is not None and len(found) >= first_n:
            return
    missing = set(names) - found
    if missing:
        raise SystemExit(f"meetings not found in {parquet}: {sorted(missing)}")
    if first_n is not None and len(found) < first_n:
        raise SystemExit(f"requested {first_n} meetings, found only {len(found)}")


def evaluate(
    parquet: Path,
    names: list[str],
    window_s: float,
    hop_s: float,
    distance_threshold: float,
    *,
    include_oracle: bool,
    first_n: int | None = None,
) -> dict:
    vad = load_trained_vad()
    embedder = ECAPAEmbedder()
    per_meeting: dict[str, dict] = {}
    for name, audio_path, row in iter_meetings(parquet, names, first_n):
        waveform, sample_rate = decode_wav_bytes(
            row["audio"]["bytes"], max_duration_s=4 * 3600
        )
        reference = reference_from_row(row)
        del row
        speech = vad.segments(waveform, sample_rate)
        full = diarize(
            waveform, sample_rate, speech, embedder=embedder,
            window_s=window_s, hop_s=hop_s,
            distance_threshold=distance_threshold,
        )
        full_score = score(reference, full)
        meeting_result: dict[str, object] = {
            "audio_path": audio_path,
            "duration_s": waveform.size / sample_rate,
            "full_system": full_score,
        }
        if include_oracle:
            oracle = diarize(
                waveform, sample_rate, reference, embedder=embedder,
                window_s=window_s, hop_s=hop_s,
                distance_threshold=distance_threshold,
            )
            meeting_result["perfect_speech_boundaries"] = score(reference, oracle)
        per_meeting[name] = meeting_result
        print(
            f"{name}: full DER={full_score['der']:.3f}, "
            f"speakers={full_score['speaker_count_estimate']}",
            flush=True,
        )
        del waveform, reference, speech, full
        gc.collect()

    full_results = {
        name: entry["full_system"] for name, entry in per_meeting.items()
    }
    output = {
        "parquet": str(parquet),
        "meetings": per_meeting,
        "pooled_full_system": pool(full_results),
        "scoring": {"collar_s": 0.25, "score_overlap": True},
        "configuration": {
            "window_s": window_s,
            "hop_s": hop_s,
            "distance_threshold": distance_threshold,
        },
    }
    if include_oracle:
        oracle_results = {
            name: entry["perfect_speech_boundaries"]
            for name, entry in per_meeting.items()
        }
        output["pooled_perfect_speech_boundaries"] = pool(oracle_results)
    return output


def tune(parquet: Path, names: list[str]) -> list[dict]:
    """Tune full-system windows and clustering on the validation meetings."""
    vad = load_trained_vad()
    embedder = ECAPAEmbedder()
    results: dict[tuple[float, float], dict[str, dict]] = {
        (window_s, distance): {}
        for window_s in WINDOW_GRID
        for distance in DISTANCE_GRID
    }
    for window_s in WINDOW_GRID:
        for name, audio_path, row in iter_meetings(parquet, names):
            waveform, sample_rate = decode_wav_bytes(
                row["audio"]["bytes"], max_duration_s=4 * 3600
            )
            reference = reference_from_row(row)
            del row
            duration_s = waveform.size / sample_rate
            full_windows: list[SpeakerWindow] = []
            sample_speech: list[Segment] = []
            sample_reference: list[Segment] = []
            ranges = tune_ranges(duration_s)
            detected_speech = vad.segments(waveform, sample_rate)
            for start_s, end_s in ranges:
                start_sample = int(round(start_s * sample_rate))
                end_sample = int(round(end_s * sample_rate))
                chunk = waveform[start_sample:end_sample]
                chunk_reference = clip_segments(reference, start_s, end_s)
                absolute_speech = clip_segments(
                    detected_speech, start_s, end_s
                )
                local_speech = [
                    Segment(
                        segment.speaker,
                        segment.start - start_s,
                        segment.end - start_s,
                    )
                    for segment in absolute_speech
                ]
                sample_speech.extend(absolute_speech)
                sample_reference.extend(chunk_reference)
                chunk_windows = make_windows(
                    chunk, sample_rate, local_speech,
                    embedder, window_s, window_s,
                )
                full_windows.extend(
                    SpeakerWindow(
                        window.start + start_s,
                        window.end + start_s,
                        window.embedding,
                    )
                    for window in chunk_windows
                )
            sampled_s = sum(end - start for start, end in ranges)
            full_labels = (
                cluster_embeddings_many(
                    np.stack([window.embedding for window in full_windows]),
                    DISTANCE_GRID,
                )
                if full_windows
                else {}
            )
            for distance in DISTANCE_GRID:
                full = windows_to_segments(
                    full_windows, sample_speech, distance_threshold=distance,
                    labels=full_labels.get(distance),
                )
                results[(window_s, distance)][name] = {
                    "audio_path": audio_path,
                    "duration_s": duration_s,
                    "tuning_sample_s": sampled_s,
                    "reference_speaker_count": len(
                        {segment.speaker for segment in sample_reference}
                    ),
                    "full_system": score(sample_reference, full),
                }
            print(
                f"validation embeddings ready: {name}, window={window_s:.1f}s, "
                f"sample={sampled_s:.0f}s, windows={len(full_windows)}",
                flush=True,
            )
            del waveform, reference, sample_reference, sample_speech, full_windows
            gc.collect()

    trials = []
    for (window_s, distance), meetings in results.items():
        full = {name: value["full_system"] for name, value in meetings.items()}
        trials.append({
            "window_s": window_s,
            "hop_s": window_s,
            "distance_threshold": distance,
            "per_meeting": meetings,
            "pooled_full_system": pool(full),
        })
    return trials


def write_timeline(
    path: Path,
    meeting: str,
    row: dict,
    window_s: float,
    hop_s: float,
    distance_threshold: float,
) -> None:
    waveform, sample_rate = decode_wav_bytes(
        row["audio"]["bytes"], max_duration_s=4 * 3600
    )
    duration = min(waveform.size / sample_rate, 60.0)
    reference = reference_from_row(row)
    speech = load_trained_vad().segments(waveform, sample_rate)
    hypothesis = diarize(
        waveform, sample_rate, speech,
        window_s=window_s, hop_s=hop_s,
        distance_threshold=distance_threshold,
    )
    palette = ("#4e79a7", "#f28e2b", "#59a14f", "#e15759",
               "#b07aa1", "#76b7b2", "#edc949", "#af7aa1")
    speakers = sorted({s.speaker for s in reference + hypothesis})
    width, label_width, row_height = 1100, 130, 28
    height = 100 + 2 * row_height * (len(speakers) + 1)
    chart_width = width - label_width - 20
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="12" y="22" font-family="sans-serif" font-size="16">'
        f'{meeting}: truth vs output, first {duration:.0f}s</text>',
    ]
    ticks = list(np.arange(0.0, duration, 10.0))
    if not ticks or duration - ticks[-1] > 1.0:
        ticks.append(duration)
    for second in ticks:
        x = label_width + second / duration * chart_width
        pieces.append(
            f'<line x1="{x:.1f}" y1="44" x2="{x:.1f}" y2="{height - 8}" '
            f'stroke="#e5e5e5"/>'
        )
        pieces.append(
            f'<text x="{x:.1f}" y="39" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10">{second:.0f}s</text>'
        )
    for group_i, (title, segments) in enumerate(
        (("Truth", reference), ("Output", hypothesis))
    ):
        top = 48 + group_i * row_height * (len(speakers) + 1)
        pieces.append(
            f'<text x="12" y="{top + 18}" font-family="sans-serif" '
            f'font-size="14" font-weight="bold">{title}</text>'
        )
        for index, speaker in enumerate(speakers):
            y = top + row_height * (index + 1)
            pieces.append(
                f'<text x="12" y="{y + 17}" font-family="sans-serif" '
                f'font-size="12">{speaker}</text>'
            )
            pieces.append(
                f'<line x1="{label_width}" y1="{y + 20}" x2="{width - 10}" '
                f'y2="{y + 20}" stroke="#ddd"/>'
            )
            for segment in segments:
                if segment.speaker != speaker or segment.start >= duration:
                    continue
                start = max(0.0, segment.start)
                end = min(duration, segment.end)
                x = label_width + start / duration * chart_width
                w = max(1.0, (end - start) / duration * chart_width)
                pieces.append(
                    f'<rect x="{x:.1f}" y="{y + 4}" width="{w:.1f}" height="16" '
                    f'rx="3" fill="{palette[index % len(palette)]}"/>'
                )
    pieces.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(pieces), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=root / "data/ami/sdm/validation/0000.parquet",
    )
    parser.add_argument("--meetings", nargs="+")
    parser.add_argument(
        "--first-meetings",
        type=int,
        help="evaluate the first N parquet rows as a fixed final-only sample",
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeline", type=Path)
    args = parser.parse_args()

    if args.tune:
        if args.first_meetings is not None:
            raise SystemExit("--first-meetings cannot be used for tuning")
        names = list(args.meetings or TUNE_MEETINGS)
        if any(part.casefold() == "test" for part in args.parquet.parts):
            raise SystemExit("refusing to tune on the held-out test parquet")
        trials = tune(args.parquet, names)
        for trial in trials:
            print(json.dumps(trial), flush=True)
        best = min(
            trials,
            key=lambda trial: (
                sum(
                    abs(
                        meeting["full_system"]["speaker_count_estimate"]
                        - meeting["reference_speaker_count"]
                    )
                    for meeting in trial["per_meeting"].values()
                ),
                trial["pooled_full_system"]["der"],
            ),
        )
        config_path = args.config or root / "models/speaker_config.json"
        config_path.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
        tuning_path = args.output or root / "models/speaker_tuning.json"
        tuning_path.write_text(
            json.dumps({"trials": trials, "selected": best}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"selected validation configuration: {best}")
        print(f"wrote {config_path}")
        print(f"wrote {tuning_path}")
        return

    config_path = args.config or root / "models/speaker_config.json"
    if not config_path.is_file():
        raise SystemExit(
            f"missing frozen speaker config {config_path}; run validation tuning first"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    names = args.meetings or []
    if bool(names) == (args.first_meetings is not None):
        raise SystemExit("pass --meetings or --first-meetings (not both)")
    if args.first_meetings is not None and args.first_meetings <= 0:
        raise SystemExit("--first-meetings must be a positive integer")
    if args.first_meetings is not None and not any(
        part.casefold() == "test" for part in args.parquet.parts
    ):
        raise SystemExit("--first-meetings is reserved for the held-out test parquet")
    result = evaluate(
        args.parquet,
        names,
        float(config["window_s"]),
        float(config.get("hop_s", float(config["window_s"]) / 2)),
        float(config["distance_threshold"]),
        include_oracle=True,
        first_n=args.first_meetings,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.timeline:
        for meeting, _, row in iter_meetings(
            args.parquet, names[:1], 1 if args.first_meetings else None
        ):
            write_timeline(
                args.timeline,
                meeting,
                row,
                float(config["window_s"]),
                float(config.get("hop_s", float(config["window_s"]) / 2)),
                float(config["distance_threshold"]),
            )
            break
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
