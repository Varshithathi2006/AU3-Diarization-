"""Frame-level overlap detection using a small AMI-trained TCN.

The exported model is NumPy-only at inference time. It shares the
project's 40-band log-mel features and CPU-friendly TCN design; training
uses PyTorch in ``scripts/train_overlap.py``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FeatureConfig, frame_centre_times, log_mel
from .trained_vad import _conv1d_same, _resample_to_16k
from .types import Segment
from .vad import _median_smooth

MODEL_NAME = "overlap-tcn-v1"
CHANNELS = 16
KERNEL = 5
DILATIONS = (1, 2, 4, 8)
CLASS_COUNT = 4
FRAME_CHUNK = 20000
FRAME_HALO = 64


@dataclass(frozen=True)
class OverlapRegion:
    """A detected interval with an estimated number of active speakers."""

    start: float
    end: float
    speaker_count: int = 2

    def __post_init__(self) -> None:
        if not np.isfinite(self.start) or not np.isfinite(self.end):
            raise ValueError("overlap start/end must be finite")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("overlap end must be greater than start")
        if self.speaker_count < 2:
            raise ValueError("overlap regions must contain at least two speakers")

    def as_segment(self) -> Segment:
        return Segment("overlap", self.start, self.end)


def restrict_overlaps(regions, speech):
    """Intersect predicted counts with sorted, disjoint activity intervals."""
    result = []
    first = 0
    for region in regions:
        while first < len(speech) and speech[first].end <= region.start:
            first += 1
        for i in range(first, len(speech)):
            turn = speech[i]
            if turn.start >= region.end:
                break
            start = max(region.start, turn.start)
            end = min(region.end, turn.end)
            if start < end:
                result.append(OverlapRegion(start, end, region.speaker_count))
    return result


def speaker_count_labels(
    n_frames: int,
    segments: list[Segment],
    config: FeatureConfig | None = None,
) -> np.ndarray:
    """Return 10 ms frame labels: 0, 1, 2, or 3 (three-or-more speakers)."""
    if n_frames < 0:
        raise ValueError("n_frames must be >= 0")
    centres = frame_centre_times(n_frames, config)
    events: dict[float, list[tuple[str, int]]] = {}
    for segment in segments:
        events.setdefault(segment.start, []).append((segment.speaker, 1))
        events.setdefault(segment.end, []).append((segment.speaker, -1))

    labels = np.zeros(n_frames, dtype=np.uint8)
    active: dict[str, int] = {}
    ordered_events = sorted(
        (time, speaker, delta)
        for time, changes in events.items()
        for speaker, delta in changes
    )
    event_index = 0
    for frame, centre in enumerate(centres):
        while (
            event_index < len(ordered_events)
            and ordered_events[event_index][0] <= centre
        ):
            _, speaker, delta = ordered_events[event_index]
            active[speaker] = active.get(speaker, 0) + delta
            if active[speaker] <= 0:
                del active[speaker]
            event_index += 1
        labels[frame] = min(3, len(active))
    return labels


def overlapping_intervals(segments: list[Segment]) -> list[OverlapRegion]:
    """Return contiguous intervals where >= 2 distinct speakers are active."""
    if not segments:
        return []
    events: list[tuple[float, str, int]] = []
    for seg in segments:
        if seg.end > seg.start:
            events.append((seg.start, seg.speaker, 1))
            events.append((seg.end, seg.speaker, -1))
    if not events:
        return []
    events.sort(key=lambda item: (item[0], item[2]))

    active: dict[str, int] = {}
    regions: list[OverlapRegion] = []
    index = 0
    prev_time = events[0][0]
    while index < len(events):
        time = events[index][0]
        if time > prev_time and len(active) >= 2:
            count = len(active)
            if (
                regions
                and regions[-1].end == prev_time
                and regions[-1].speaker_count == count
            ):
                regions[-1] = OverlapRegion(regions[-1].start, time, count)
            else:
                regions.append(OverlapRegion(prev_time, time, count))
        while index < len(events) and events[index][0] == time:
            _, speaker, delta = events[index]
            active[speaker] = active.get(speaker, 0) + delta
            if active[speaker] <= 0:
                del active[speaker]
            index += 1
        prev_time = time
    return regions


def subtract_overlap_regions(
    speech_segments: list[Segment],
    overlap_regions: list[OverlapRegion] | tuple[OverlapRegion, ...],
) -> list[Segment]:
    """Clip speech regions around detected overlaps for clean embeddings."""
    overlaps = sorted(overlap_regions, key=lambda region: (region.start, region.end))
    clean: list[Segment] = []
    for speech in speech_segments:
        cursor = speech.start
        for overlap in overlaps:
            if overlap.end <= cursor:
                continue
            if overlap.start >= speech.end:
                break
            if overlap.start > cursor:
                clean.append(
                    Segment(speech.speaker, cursor, min(overlap.start, speech.end))
                )
            cursor = max(cursor, overlap.end)
            if cursor >= speech.end:
                break
        if cursor < speech.end:
            clean.append(Segment(speech.speaker, cursor, speech.end))
    return clean


class OverlapDetector:
    """Numpy inference wrapper for the exported four-class overlap TCN."""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        metadata: dict[str, object],
        feature_config: FeatureConfig = FeatureConfig(),
    ) -> None:
        expected = {
            *(f"w{i}" for i in range(len(DILATIONS))),
            *(f"b{i}" for i in range(len(DILATIONS))),
            "head_w",
            "head_b",
        }
        missing = expected - weights.keys()
        if missing:
            raise ValueError(f"overlap weights are missing {sorted(missing)}")
        expected_shapes = {
            **{
                f"w{index}": (
                    CHANNELS,
                    40 if index == 0 else CHANNELS,
                    KERNEL,
                )
                for index in range(len(DILATIONS))
            },
            **{f"b{index}": (CHANNELS,) for index in range(len(DILATIONS))},
            "head_w": (CLASS_COUNT, CHANNELS, 1),
            "head_b": (CLASS_COUNT,),
        }
        invalid = {
            name: (weights[name].shape, shape)
            for name, shape in expected_shapes.items()
            if weights[name].shape != shape
        }
        if invalid:
            raise ValueError(f"overlap weights have invalid shapes: {invalid}")
        self.weights = weights
        self.metadata = metadata
        self.feature_config = feature_config
        self.threshold = float(metadata.get("threshold", 0.5))
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("overlap threshold must be between 0 and 1")
        self.version = str(metadata.get("version", MODEL_NAME))

    def logits_from_features(self, features: np.ndarray) -> np.ndarray:
        """Map (frames, mel bands) to (classes, frames) logits."""
        if features.size == 0:
            return np.empty((CLASS_COUNT, 0), dtype=np.float32)
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.weights["w0"].shape[1]:
            raise ValueError("features must have shape (frames, mel bands)")
        x = values.T
        if x.shape[1] <= FRAME_CHUNK:
            return self._forward(x)
        pieces = []
        for first in range(0, x.shape[1], FRAME_CHUNK):
            last = min(x.shape[1], first + FRAME_CHUNK)
            lo = max(0, first - FRAME_HALO)
            hi = min(x.shape[1], last + FRAME_HALO)
            logits = self._forward(x[:, lo:hi])
            offset = first - lo
            pieces.append(logits[:, offset : offset + last - first])
        return np.concatenate(pieces, axis=1)

    def _forward(self, features: np.ndarray) -> np.ndarray:
        weights = self.weights
        hidden = np.maximum(
            _conv1d_same(features, weights["w0"], weights["b0"], DILATIONS[0]),
            0.0,
        )
        for index, dilation in enumerate(DILATIONS[1:], start=1):
            residual = hidden
            hidden = np.maximum(
                _conv1d_same(
                    hidden,
                    weights[f"w{index}"],
                    weights[f"b{index}"],
                    dilation,
                ),
                0.0,
            )
            hidden = hidden + residual
        return _conv1d_same(
            hidden, weights["head_w"], weights["head_b"], 1
        ).astype(np.float32)

    def probabilities(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Return per-frame probabilities ordered as 0, 1, 2, and 3+ speakers."""
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        audio = _resample_to_16k(waveform, sample_rate)
        if audio.size == 0:
            return np.empty((0, CLASS_COUNT), dtype=np.float32)
        if not np.any(audio):
            features = log_mel(audio, self.feature_config.sample_rate, self.feature_config)
            probabilities = np.zeros((len(features), CLASS_COUNT), dtype=np.float32)
            probabilities[:, 0] = 1.0
            return probabilities
        features = log_mel(audio, self.feature_config.sample_rate, self.feature_config)
        logits = self.logits_from_features(features).T
        logits -= np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(logits)
        return (exponentials / exponentials.sum(axis=1, keepdims=True)).astype(
            np.float32
        )

    def regions(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        *,
        threshold: float | None = None,
        min_duration_s: float = 0.08,
        min_gap_s: float = 0.04,
    ) -> list[OverlapRegion]:
        """Detect contiguous intervals with at least two active speakers."""
        probabilities = self.probabilities(waveform, sample_rate)
        return probabilities_to_regions(
            probabilities,
            waveform_duration(waveform, sample_rate),
            threshold=self.threshold if threshold is None else threshold,
            min_duration_s=min_duration_s,
            min_gap_s=min_gap_s,
            hop_s=self.feature_config.hop_s,
        )


def waveform_duration(waveform: np.ndarray, sample_rate: int) -> float:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    audio = np.asarray(waveform)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError("waveform must be 1-D mono or 2-D (samples, channels)")
    return audio.size / sample_rate


def probabilities_to_regions(
    probabilities: np.ndarray,
    duration_s: float,
    *,
    threshold: float = 0.5,
    min_duration_s: float = 0.08,
    min_gap_s: float = 0.04,
    hop_s: float = 0.01,
) -> list[OverlapRegion]:
    """Convert frame posteriors into overlap regions, retaining 3+ estimates."""
    values = np.asarray(probabilities, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != CLASS_COUNT:
        raise ValueError("probabilities must have shape (frames, 4)")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("probabilities must be finite and non-negative")
    if not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError("duration_s must be finite and >= 0")
    if not 0.0 < threshold < 1.0 or hop_s <= 0:
        raise ValueError("threshold must be between 0 and 1 and hop_s positive")
    if min_duration_s < 0 or min_gap_s < 0:
        raise ValueError("minimum durations must be >= 0")
    if values.shape[0] == 0 or duration_s == 0:
        return []

    overlap_probability = _median_smooth(values[:, 2:].sum(axis=1), 5)
    active = overlap_probability >= threshold
    edges = np.diff(np.concatenate(([0], active.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1).tolist()
    ends = np.flatnonzero(edges == -1).tolist()
    runs: list[list[int]] = []
    for start, end in zip(starts, ends):
        if runs and (start - runs[-1][1]) * hop_s <= min_gap_s:
            runs[-1][1] = end
        else:
            runs.append([start, end])

    output: list[OverlapRegion] = []
    for start, end in runs:
        region_start = max(0.0, start * hop_s)
        region_end = min(duration_s, end * hop_s)
        if region_end - region_start < min_duration_s:
            continue
        local_probabilities = values[start:end, 1:]
        estimated_class = int(np.argmax(local_probabilities.mean(axis=0))) + 1
        output.append(
            OverlapRegion(
                region_start,
                region_end,
                max(2, estimated_class),
            )
        )
    return output


def load_overlap_detector(path: Path | str | None = None) -> OverlapDetector:
    """Load the committed model or the path selected by AU3_OVERLAP_WEIGHTS."""
    if path is not None:
        candidates = [Path(path)]
    else:
        env_path = os.environ.get("AU3_OVERLAP_WEIGHTS")
        candidates = [Path(env_path)] if env_path else []
        candidates.extend(
            (
                Path.cwd() / "models" / "overlap_tcn.npz",
                Path(__file__).resolve().parents[2] / "models" / "overlap_tcn.npz",
            )
        )
    resolved = next((candidate for candidate in candidates if candidate.is_file()), None)
    if resolved is None:
        expected = candidates[0] if candidates else Path("models/overlap_tcn.npz")
        raise FileNotFoundError(
            f"overlap detector weights not found (expected {expected}; "
            "run scripts/train_overlap.py or set AU3_OVERLAP_WEIGHTS)"
        )
    with np.load(resolved, allow_pickle=False) as data:
        weights = {
            key: data[key].astype(np.float32)
            for key in data.files
            if key != "metadata"
        }
        metadata = (
            json.loads(str(data["metadata"]))
            if "metadata" in data.files
            else {}
        )
    return OverlapDetector(weights, metadata)
