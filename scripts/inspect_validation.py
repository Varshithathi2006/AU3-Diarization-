#!/usr/bin/env python3
"""Inspect the AMI sdm validation parquet without loading audio.

Reads only the label columns (and audio paths), so it is cheap in memory.
Reports per-meeting speakers/durations/overlap, then proposes a
speaker-disjoint train/tune split: meetings that share a speaker code
must stay on the same side of the split, so meetings are grouped into
connected components by shared speakers first.

Requires pyarrow (requirements-data.txt).
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import pyarrow.parquet as pq


def union_and_overlap(segments: list[tuple[float, float]]) -> tuple[float, float]:
    """Return (union speech seconds, seconds with >=2 speakers)."""
    events: list[tuple[float, int]] = []
    for start, end in segments:
        events.append((start, 1))
        events.append((end, -1))
    events.sort()
    union = overlap = 0.0
    active = 0
    previous: float | None = None
    for time, delta in events:
        if previous is not None and time > previous:
            if active >= 1:
                union += time - previous
            if active >= 2:
                overlap += time - previous
        active += delta
        previous = time
    return union, overlap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "data/ami/sdm/validation/0000.parquet",
    )
    args = parser.parse_args()

    if "test" in {part.casefold() for part in args.parquet.parts}:
        raise SystemExit("this inspection script is restricted to validation data")
    pf = pq.ParquetFile(args.parquet, memory_map=True, pre_buffer=False)
    print(f"file: {args.parquet} ({args.parquet.stat().st_size / 1e6:.1f} MB)")
    print(f"rows (meetings): {pf.metadata.num_rows}, row groups: {pf.metadata.num_row_groups}")
    print("schema:")
    print(pf.schema_arrow)

    table = pf.read(columns=["audio.path", "timestamps_start", "timestamps_end", "speakers"])
    paths = [row["path"] for row in table.column(0).to_pylist()]
    starts = table.column("timestamps_start").to_pylist()
    ends = table.column("timestamps_end").to_pylist()
    speakers = table.column("speakers").to_pylist()

    meetings = []
    for path, seg_starts, seg_ends, seg_speakers in zip(paths, starts, ends, speakers):
        assert len(seg_starts) == len(seg_ends) == len(seg_speakers)
        union, overlap = union_and_overlap(list(zip(seg_starts, seg_ends)))
        meetings.append(
            {
                "path": path,
                "speakers": sorted(set(seg_speakers)),
                "segments": len(seg_starts),
                "last_end": max(seg_ends),
                "speaker_time": sum(e - s for s, e in zip(seg_starts, seg_ends)),
                "union": union,
                "overlap": overlap,
            }
        )
        m = meetings[-1]
        print(
            f"\n{path}: {m['segments']} segments, speakers {m['speakers']}\n"
            f"  last label ends {m['last_end'] / 60:.1f} min, "
            f"speaker-time {m['speaker_time'] / 60:.1f} min, "
            f"union speech {m['union'] / 60:.1f} min, "
            f"overlap {m['overlap'] / 60:.1f} min "
            f"({100 * m['overlap'] / m['union']:.1f}% of union speech)"
        )
        print(f"  segment counts: {dict(collections.Counter(seg_speakers))}")

    # Connected components of meetings linked by a shared speaker code.
    parent = list(range(len(meetings)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(meetings)):
        for j in range(i + 1, len(meetings)):
            if set(meetings[i]["speakers"]) & set(meetings[j]["speakers"]):
                parent[find(i)] = find(j)
    components: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(len(meetings)):
        components[find(i)].append(i)

    print("\nSpeaker-sharing components (must not be split across train/tune):")
    for members in components.values():
        codes = sorted({c for i in members for c in meetings[i]["speakers"]})
        print(f"  {[meetings[i]['path'] for i in members]} speakers={codes}")

    # Largest component trains; the rest tune. With the validation file
    # as downloaded this is speaker-disjoint by construction.
    ordered = sorted(components.values(), key=len, reverse=True)
    train = ordered[0]
    tune = [i for members in ordered[1:] for i in members]
    train_codes = {c for i in train for c in meetings[i]["speakers"]}
    tune_codes = {c for i in tune for c in meetings[i]["speakers"]}
    print("\nProposed speaker-disjoint split:")
    print(f"  train: {[meetings[i]['path'] for i in train]}")
    print(f"  tune:  {[meetings[i]['path'] for i in tune]}")
    overlap = sorted(train_codes & tune_codes)
    print(f"  speaker overlap train/tune: {overlap} (must be [])")
    if overlap:
        raise SystemExit("validation split is not speaker-disjoint")


if __name__ == "__main__":
    main()
