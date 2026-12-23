"""Diarization error rate (DER) scoring.

Scoring choices (stated here so the numbers are reproducible):

* **Collar:** time within ``collar`` seconds of a reference segment boundary
  (``[boundary - collar, boundary + collar)``) is not scored. The default
  collar is 0.25 s, a common choice for AMI-style scoring. Pass
  ``collar=0`` to score every instant.
* **Overlap:** overlapping speech is scored by default
  (``score_overlap=True``). The denominator is total reference
  *speaker-time*, so two people talking at once for one second contribute
  two seconds. Pass ``score_overlap=False`` to exclude reference-overlap
  regions entirely.
* **Speaker mapping:** hypothesis speakers are matched to reference
  speakers by the assignment that maximises correctly attributed
  speaker-time (Hungarian algorithm on the co-occurrence durations).
  Speaker labels themselves therefore do not need to match.
* **Decomposition:** for each scored instant, with ``R`` the set of
  reference speakers, ``H`` the set of hypothesis speakers and ``C`` the
  number of mapped pairs present in both::

      missed    = max(0, |R| - |H|)
      false_alarm = max(0, |H| - |R|)
      confusion = min(|R|, |H|) - C

  multiplied by the duration of the instant. This is the usual
  decomposition: speech with nobody hypothesised is missed, extra
  hypothesised speakers are false alarms, and speech attributed to the
  wrong (mapped) speaker is confusion.
* **Exact intervals, not frames:** the timeline is cut at every segment
  and collar boundary, so each elementary interval has constant ``R`` and
  ``H``. There is no frame-quantisation error to argue about.

If there is no scored reference speech, the DER is 0 when the hypothesis
is also silent and ``inf`` otherwise (false alarms with nothing to
normalise by).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .types import Segment

SegmentLike = Segment | tuple[str, float, float] | Mapping[str, object]


@dataclass(frozen=True)
class DerResult:
    """DER components, in seconds of speaker-time and as rates."""

    missed_s: float
    false_alarm_s: float
    confusion_s: float
    total_ref_s: float
    collar_s: float
    score_overlap: bool
    mapping: dict[str, str] = field(default_factory=dict)
    """Optimal reference-speaker -> hypothesis-speaker mapping."""

    @property
    def error_s(self) -> float:
        return self.missed_s + self.false_alarm_s + self.confusion_s

    def _rate(self, numerator: float) -> float:
        if self.total_ref_s == 0:
            return 0.0 if numerator == 0 else math.inf
        return numerator / self.total_ref_s

    @property
    def der(self) -> float:
        return self._rate(self.error_s)

    @property
    def missed_rate(self) -> float:
        return self._rate(self.missed_s)

    @property
    def false_alarm_rate(self) -> float:
        return self._rate(self.false_alarm_s)

    @property
    def confusion_rate(self) -> float:
        return self._rate(self.confusion_s)

    def as_dict(self) -> dict[str, object]:
        return {
            "der": self.der,
            "missed_rate": self.missed_rate,
            "false_alarm_rate": self.false_alarm_rate,
            "confusion_rate": self.confusion_rate,
            "missed_s": self.missed_s,
            "false_alarm_s": self.false_alarm_s,
            "confusion_s": self.confusion_s,
            "total_ref_s": self.total_ref_s,
            "collar_s": self.collar_s,
            "score_overlap": self.score_overlap,
            "mapping": dict(self.mapping),
        }


def _coerce(segment: SegmentLike) -> Segment:
    if isinstance(segment, Segment):
        return segment
    if isinstance(segment, Mapping):
        return Segment(
            speaker=str(segment["speaker"]),
            start=float(segment["start"]),  # type: ignore[arg-type]
            end=float(segment["end"]),  # type: ignore[arg-type]
        )
    speaker, start, end = segment
    return Segment(speaker=str(speaker), start=float(start), end=float(end))


def _hungarian_max(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Return (row, col) pairs maximising total weight.

    Classic O(n^3) Hungarian algorithm (potentials form) on the square
    matrix obtained by zero-padding, with costs ``max_weight - weight``.
    Implemented here so the scorer needs no scipy.
    """
    n_rows = len(weights)
    n_cols = len(weights[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []
    n = max(n_rows, n_cols)
    max_w = max(max(row) for row in weights)
    # 1-indexed cost matrix, padded with max_w (i.e. weight 0).
    cost = [[max_w] * (n + 1) for _ in range(n + 1)]
    for i in range(n_rows):
        for j in range(n_cols):
            cost[i + 1][j + 1] = max_w - weights[i][j]

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)  # p[j] = row assigned to column j
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0][j] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    pairs = []
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= n_rows and j <= n_cols:
            pairs.append((i - 1, j - 1))
    return pairs


def diarization_error_rate(
    reference: Iterable[SegmentLike],
    hypothesis: Iterable[SegmentLike],
    collar: float = 0.25,
    score_overlap: bool = True,
    overlap_only: bool = False,
) -> DerResult:
    """Score ``hypothesis`` against ``reference``; see module docstring."""
    if not math.isfinite(collar) or collar < 0:
        raise ValueError("collar must be a finite number >= 0")
    if overlap_only and not score_overlap:
        raise ValueError("overlap_only cannot be combined with score_overlap=False")
    ref = [_coerce(s) for s in reference]
    hyp = [_coerce(s) for s in hypothesis]

    boundaries = [t for s in ref for t in (s.start, s.end)]
    points = {0.0}
    for s in ref + hyp:
        points.add(s.start)
        points.add(s.end)
    if collar > 0:
        for b in boundaries:
            points.add(max(0.0, b - collar))
            points.add(b + collar)
    ordered = sorted(points)

    # Sweep line over elementary intervals with constant speaker sets.
    # (The naive version rescanned every segment for every interval,
    # which made threshold sweeps over long meetings far too slow;
    # semantics are identical and covered by the same tests.)
    events: dict[float, list[tuple[bool, str, int]]] = {}
    for is_ref, segments in ((True, ref), (False, hyp)):
        for s in segments:
            events.setdefault(s.start, []).append((is_ref, s.speaker, 1))
            events.setdefault(s.end, []).append((is_ref, s.speaker, -1))
    collar_intervals: list[list[float]] = []
    if collar > 0:
        for start, end in sorted(
            (max(0.0, b - collar), b + collar) for b in boundaries
        ):
            if collar_intervals and start <= collar_intervals[-1][1]:
                collar_intervals[-1][1] = max(collar_intervals[-1][1], end)
            else:
                collar_intervals.append([start, end])

    intervals: list[tuple[float, frozenset[str], frozenset[str]]] = []
    cooccurrence: dict[tuple[str, str], float] = {}
    total_ref = 0.0
    ref_counts: dict[str, int] = {}
    hyp_counts: dict[str, int] = {}
    collar_idx = 0
    for start, end in zip(ordered, ordered[1:]):
        for is_ref, speaker, delta in events.get(start, ()):  # apply at start
            counts = ref_counts if is_ref else hyp_counts
            counts[speaker] = counts.get(speaker, 0) + delta
            if counts[speaker] <= 0:
                del counts[speaker]
        duration = end - start
        if duration <= 1e-12:
            continue
        mid = (start + end) / 2.0
        while (collar_idx < len(collar_intervals)
               and collar_intervals[collar_idx][1] <= mid):
            collar_idx += 1
        if (collar_idx < len(collar_intervals)
                and collar_intervals[collar_idx][0] <= mid
                < collar_intervals[collar_idx][1]):
            continue
        ref_speakers = frozenset(ref_counts)
        if not score_overlap and len(ref_speakers) > 1:
            continue
        if overlap_only and len(ref_speakers) < 2:
            continue
        hyp_speakers = frozenset(hyp_counts)
        intervals.append((duration, ref_speakers, hyp_speakers))
        total_ref += len(ref_speakers) * duration
        for r in ref_speakers:
            for h in hyp_speakers:
                cooccurrence[(r, h)] = cooccurrence.get((r, h), 0.0) + duration

    ref_labels = sorted({s.speaker for s in ref})
    hyp_labels = sorted({s.speaker for s in hyp})
    mapping: dict[str, str] = {}
    if ref_labels and hyp_labels:
        weights = [
            [cooccurrence.get((r, h), 0.0) for h in hyp_labels] for r in ref_labels
        ]
        for i, j in _hungarian_max(weights):
            if weights[i][j] > 0:
                mapping[ref_labels[i]] = hyp_labels[j]

    missed = false_alarm = confusion = 0.0
    for duration, ref_speakers, hyp_speakers in intervals:
        correct = sum(
            1 for r in ref_speakers if mapping.get(r) in hyp_speakers
        )
        missed += max(0, len(ref_speakers) - len(hyp_speakers)) * duration
        false_alarm += max(0, len(hyp_speakers) - len(ref_speakers)) * duration
        confusion += (min(len(ref_speakers), len(hyp_speakers)) - correct) * duration

    return DerResult(
        missed_s=missed,
        false_alarm_s=false_alarm,
        confusion_s=confusion,
        total_ref_s=total_ref,
        collar_s=collar,
        score_overlap=score_overlap,
        mapping=mapping,
    )


def overlap_detection_metrics(
    reference: Iterable[SegmentLike],
    hypothesis: Iterable[SegmentLike],
    collar: float = 0.25,
) -> dict[str, float]:
    """Measure overlap-region precision/recall by duration outside collars."""
    if not math.isfinite(collar) or collar < 0:
        raise ValueError("collar must be a finite number >= 0")
    ref = [_coerce(segment) for segment in reference]
    hyp = [_coerce(segment) for segment in hypothesis]
    ref_boundaries = [time for segment in ref for time in (segment.start, segment.end)]
    points = {0.0}
    for segment in ref + hyp:
        points.update((segment.start, segment.end))
    if collar > 0:
        for boundary in ref_boundaries:
            points.add(max(0.0, boundary - collar))
            points.add(boundary + collar)

    events: dict[float, list[tuple[bool, str, int]]] = {}
    for is_ref, segments in ((True, ref), (False, hyp)):
        for segment in segments:
            events.setdefault(segment.start, []).append((is_ref, segment.speaker, 1))
            events.setdefault(segment.end, []).append((is_ref, segment.speaker, -1))
    collars: list[list[float]] = []
    if collar > 0:
        for start, end in sorted(
            (max(0.0, boundary - collar), boundary + collar)
            for boundary in ref_boundaries
        ):
            if collars and start <= collars[-1][1]:
                collars[-1][1] = max(collars[-1][1], end)
            else:
                collars.append([start, end])

    ref_counts: dict[str, int] = {}
    hyp_counts: dict[str, int] = {}
    collar_index = 0
    true_positive = false_positive = false_negative = 0.0
    ordered = sorted(points)
    for start, end in zip(ordered, ordered[1:]):
        for is_ref, speaker, delta in events.get(start, ()):
            counts = ref_counts if is_ref else hyp_counts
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
        ref_overlap = len(ref_counts) >= 2
        hyp_overlap = bool(hyp_counts)
        if ref_overlap and hyp_overlap:
            true_positive += duration
        elif hyp_overlap:
            false_positive += duration
        elif ref_overlap:
            false_negative += duration

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive_s": true_positive,
        "false_positive_s": false_positive,
        "false_negative_s": false_negative,
    }


def speech_activity_error_rate(
    reference: Iterable[SegmentLike],
    hypothesis: Iterable[SegmentLike],
    collar: float = 0.25,
) -> DerResult:
    """Score references already collapsed to one speech label."""
    return diarization_error_rate(
        reference, hypothesis, collar=collar, score_overlap=True
    )
