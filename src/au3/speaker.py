"""Speaker embeddings and validation-tunable agglomerative diarization."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .types import Segment
from .trained_vad import _resample_to_16k
from .overlap import OverlapRegion, subtract_overlap_regions

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
MODEL_VERSION = f"{MODEL_SOURCE}@{MODEL_REVISION[:12]}"
SAMPLE_RATE = 16000
TORCH_CPU_THREADS = 4
EMBEDDING_BATCH_SIZE = 64
MAX_EMBEDDING_OVERLAP_FRACTION = 0.15


def speaker_settings() -> tuple[float, float, float]:
    """Load frozen validation settings, with environment overrides for runs."""
    config_path = Path(__file__).resolve().parents[2] / "models" / "speaker_config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )
    window_s = float(
        os.environ.get("AU3_SPEAKER_WINDOW_S", config.get("window_s", 1.5))
    )
    hop_s = float(
        os.environ.get("AU3_SPEAKER_HOP_S", config.get("hop_s", window_s))
    )
    distance_threshold = float(
        os.environ.get(
            "AU3_SPEAKER_DISTANCE_THRESHOLD",
            config.get("distance_threshold", 0.45),
        )
    )
    if (
        not all(np.isfinite(value) for value in (window_s, hop_s, distance_threshold))
        or window_s <= 0
        or hop_s <= 0
        or not 0 < distance_threshold < 2
    ):
        raise ValueError("invalid speaker window, hop, or clustering threshold")
    return window_s, hop_s, distance_threshold


@dataclass(frozen=True)
class SpeakerWindow:
    start: float
    end: float
    embedding: np.ndarray


def _ensure_torchaudio_compat() -> None:
    """Provide torchaudio.list_audio_backends on torchaudio >= 2.9 for SpeechBrain."""
    import torchaudio

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]


class ECAPAEmbedder:
    """Lazy CPU-only inference wrapper for SpeechBrain's pretrained ECAPA."""

    def __init__(self) -> None:
        self._classifier = None
        self._lock = threading.Lock()
        self.dependency_error: str | None = None
        self.load_error: str | None = None
        try:
            _ensure_torchaudio_compat()
            from speechbrain.inference.speaker import EncoderClassifier  # noqa: F401
        except (ImportError, AttributeError, OSError) as exc:
            self.dependency_error = str(exc)

    def ensure_ready(self) -> bool:
        if self.dependency_error:
            return False
        try:
            self._load()
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            return False
        self.load_error = None
        return True

    def _load(self):
        if self._classifier is None:
            with self._lock:
                if self._classifier is None:
                    import torch

                    _ensure_torchaudio_compat()
                    from speechbrain.inference.speaker import EncoderClassifier

                    torch.set_num_threads(TORCH_CPU_THREADS)
                    model_dir = os.environ.get("AU3_SPEAKER_MODEL_DIR")
                    if model_dir and Path(model_dir, "hyperparams.yaml").is_file():
                        source = model_dir
                        savedir = model_dir
                    else:
                        source = MODEL_SOURCE
                        savedir = model_dir or str(
                            Path.home()
                            / ".cache"
                            / "speechbrain"
                            / "spkrec-ecapa-voxceleb"
                        )
                    model_options = (
                        {"revision": MODEL_REVISION}
                        if source == MODEL_SOURCE
                        else {}
                    )
                    self._classifier = EncoderClassifier.from_hparams(
                        source=source,
                        savedir=savedir,
                        run_opts={"device": "cpu"},
                        **model_options,
                    )
        return self._classifier

    def embed(self, audio: np.ndarray) -> np.ndarray:
        return self.embed_batch([audio])[0]

    def embed_batch(self, audios: list[np.ndarray]) -> np.ndarray:
        if not audios:
            return np.empty((0, 192), dtype=np.float32)
        import torch

        classifier = self._load()
        signals = [
            torch.from_numpy(np.asarray(audio, dtype=np.float32).copy())
            for audio in audios
        ]
        lengths = torch.tensor([signal.numel() for signal in signals])
        padded = torch.nn.utils.rnn.pad_sequence(signals, batch_first=True)
        relative_lengths = lengths.to(torch.float32) / padded.shape[1]
        with torch.inference_mode():
            embeddings = classifier.encode_batch(
                padded, wav_lens=relative_lengths
            ).squeeze(1)
        return np.asarray(embeddings.cpu().numpy(), dtype=np.float32)


def make_windows(
    waveform: np.ndarray,
    sample_rate: int,
    speech_segments: list[Segment],
    embedder: ECAPAEmbedder,
    window_s: float = 1.5,
    hop_s: float = 0.75,
    progress: Callable[[int, int], None] | None = None,
    excluded_regions: Sequence[OverlapRegion] = (),
) -> list[SpeakerWindow]:
    """Embed speech crops while excluding crops dominated by overlap."""
    if window_s <= 0 or hop_s <= 0:
        raise ValueError("window_s and hop_s must be positive")
    audio = _resample_to_16k(waveform, sample_rate)
    crops: list[tuple[int, int]] = []
    for segment in speech_segments:
        start_sample = max(0, int(round(segment.start * SAMPLE_RATE)))
        end_sample = min(len(audio), int(round(segment.end * SAMPLE_RATE)))
        if end_sample <= start_sample:
            continue
        region = audio[start_sample:end_sample]
        size = max(1, int(round(window_s * SAMPLE_RATE)))
        step = max(1, int(round(hop_s * SAMPLE_RATE)))
        if len(region) <= size:
            starts = [0]
        else:
            starts = list(range(0, len(region) - size + 1, step))
            tail = len(region) - size
            if starts[-1] != tail:
                starts.append(tail)
        for offset in starts:
            crop_start = start_sample + offset
            crop_end = min(end_sample, crop_start + size)
            if crop_end > crop_start:
                crop_start_s = crop_start / SAMPLE_RATE
                crop_end_s = crop_end / SAMPLE_RATE
                overlap_s = sum(
                    max(
                        0.0,
                        min(crop_end_s, region.end)
                        - max(crop_start_s, region.start),
                    )
                    for region in excluded_regions
                )
                if overlap_s / (crop_end_s - crop_start_s) > MAX_EMBEDDING_OVERLAP_FRACTION:
                    continue
                crops.append((crop_start, crop_end))
    windows: list[SpeakerWindow] = []
    batch_embed = getattr(embedder, "embed_batch", None)
    for batch_start in range(0, len(crops), EMBEDDING_BATCH_SIZE):
        batch_crops = crops[batch_start : batch_start + EMBEDDING_BATCH_SIZE]
        if callable(batch_embed):
            embeddings = batch_embed(
                [audio[start:end] for start, end in batch_crops]
            )
        else:
            embeddings = np.stack(
                [embedder.embed(audio[start:end]) for start, end in batch_crops]
            )
        for (start_sample, end_sample), embedding in zip(
            batch_crops, embeddings
        ):
            windows.append(
                SpeakerWindow(
                    start=start_sample / SAMPLE_RATE,
                    end=end_sample / SAMPLE_RATE,
                    embedding=embedding,
                )
            )
            if progress:
                progress(len(windows), len(crops))
    return windows


def cluster_embeddings(
    embeddings: np.ndarray,
    distance_threshold: float,
    *,
    linkage_method: str = "average",
) -> np.ndarray:
    """Estimate speaker count via agglomerative cosine clustering."""
    return cluster_embeddings_many(
        embeddings, [distance_threshold], linkage_method=linkage_method
    )[distance_threshold]


def cluster_embeddings_many(
    embeddings: np.ndarray,
    distance_thresholds: list[float] | tuple[float, ...],
    *,
    linkage_method: str = "average",
) -> dict[float, np.ndarray]:
    """Compute one cosine-linkage tree and cut it at several thresholds."""
    thresholds = tuple(dict.fromkeys(distance_thresholds))
    if not thresholds or any(not 0.0 < threshold < 2.0 for threshold in thresholds):
        raise ValueError("distance thresholds must be between 0 and 2")
    if linkage_method not in {"average", "complete"}:
        raise ValueError("linkage_method must be 'average' or 'complete'")
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty 2-D array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12) or not np.all(np.isfinite(values)):
        raise ValueError("embeddings must be finite and non-zero")
    normalized = values / norms
    if len(values) == 1:
        labels = np.zeros(1, dtype=np.int64)
        return {threshold: labels for threshold in thresholds}

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    distances = pdist(normalized, metric="cosine")
    hierarchy = linkage(distances, method=linkage_method)
    return {
        threshold: fcluster(
            hierarchy, t=threshold, criterion="distance"
        ).astype(np.int64) - 1
        for threshold in thresholds
    }


def diarize(
    waveform: np.ndarray,
    sample_rate: int,
    speech_segments: list[Segment],
    *,
    embedder: ECAPAEmbedder | None = None,
    window_s: float = 1.5,
    hop_s: float = 0.75,
    distance_threshold: float = 0.45,
    progress: Callable[[int, int], None] | None = None,
    overlap_regions: Sequence[OverlapRegion] = (),
) -> list[Segment]:
    """Return diarized segments, retaining simultaneous overlap tracks."""
    if not speech_segments:
        if not overlap_regions:
            return []
    embedder = embedder or ECAPAEmbedder()
    regions = list(overlap_regions)
    full_speech = _include_overlap_speech(speech_segments, regions)
    windows = make_windows(
        waveform,
        sample_rate,
        full_speech,
        embedder,
        window_s,
        hop_s,
        progress,
        excluded_regions=regions,
    )
    if regions and not windows:
        # If an entire clip is overlap, retain one mixed crop rather than
        # returning no speakers; no clean embedding is available in that case.
        windows = make_windows(
            waveform, sample_rate, full_speech, embedder, window_s, hop_s
        )
    segments = windows_to_segments(
        windows, full_speech, distance_threshold=distance_threshold
    )
    return _add_overlap_tracks(
        segments,
        regions,
        context_s=max(2.0, 2.0 * window_s),
    )


def _include_overlap_speech(
    speech_segments: list[Segment], overlap_regions: Sequence[OverlapRegion]
) -> list[Segment]:
    if not overlap_regions:
        return list(speech_segments)
    intervals = sorted(
        [(segment.start, segment.end) for segment in speech_segments]
        + [(region.start, region.end) for region in overlap_regions]
    )
    merged: list[list[float]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [Segment("speech", start, end) for start, end in merged]


def _add_overlap_tracks(
    segments: list[Segment],
    overlap_regions: Sequence[OverlapRegion],
    *,
    context_s: float,
) -> list[Segment]:
    """Use neighboring clean turns to preserve identities through overlap."""
    output = list(segments)
    for region in overlap_regions:
        already_active = {
            segment.speaker
            for segment in segments
            if segment.start <= region.start and segment.end >= region.end
        }
        needed = region.speaker_count - len(already_active)
        if needed <= 0:
            continue
        nearest: dict[str, float] = {}
        for segment in segments:
            if segment.speaker in already_active:
                continue
            distance = max(
                0.0,
                region.start - segment.end,
                segment.start - region.end,
            )
            if distance <= context_s:
                nearest[segment.speaker] = min(
                    distance, nearest.get(segment.speaker, float("inf"))
                )
        participants = sorted(nearest, key=lambda speaker: (nearest[speaker], speaker))
        output.extend(
            Segment(speaker, region.start, region.end)
            for speaker in participants[:needed]
        )
    return _merge_same_speaker(output)


def windows_to_segments(
    windows: list[SpeakerWindow],
    speech_segments: list[Segment],
    *,
    distance_threshold: float,
    labels: np.ndarray | None = None,
) -> list[Segment]:
    """Cluster already-computed windows and project labels onto speech."""
    if not windows:
        return []
    if labels is None:
        labels = cluster_embeddings(
            np.stack([window.embedding for window in windows]), distance_threshold
        )
    else:
        labels = np.asarray(labels, dtype=np.int64)
        if labels.shape != (len(windows),):
            raise ValueError("labels must contain one speaker ID per window")
    first_seen: dict[int, int] = {}
    for i, label in enumerate(labels):
        first_seen.setdefault(int(label), i)
    ordered_labels = sorted(first_seen, key=first_seen.__getitem__)
    speaker_names = {
        label: f"SPEAKER_{i:02d}" for i, label in enumerate(ordered_labels)
    }

    output: list[Segment] = []
    centers = [(window.start + window.end) / 2 for window in windows]
    for speech in speech_segments:
        relevant = [
            index
            for index, window in enumerate(windows)
            if window.end > speech.start and window.start < speech.end
        ]
        if not relevant:
            midpoint = (speech.start + speech.end) / 2
            nearest_index = min(
                range(len(windows)),
                key=lambda index: abs(centers[index] - midpoint),
            )
            output.append(
                Segment(
                    speaker_names[int(labels[nearest_index])],
                    speech.start,
                    speech.end,
                )
            )
            continue
        relevant.sort(key=lambda index: centers[index])
        for position, index in enumerate(relevant):
            center = centers[index]
            start = (
                speech.start
                if position == 0
                else (centers[relevant[position - 1]] + center) / 2
            )
            end = (
                speech.end
                if position == len(relevant) - 1
                else (center + centers[relevant[position + 1]]) / 2
            )
            start = max(start, speech.start)
            end = min(end, speech.end)
            if end > start:
                output.append(
                    Segment(speaker_names[int(labels[index])], start, end)
                )
    return _merge_same_speaker(output)


def _merge_same_speaker(segments: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    for speaker in sorted({segment.speaker for segment in segments}):
        ordered = sorted(
            (segment for segment in segments if segment.speaker == speaker),
            key=lambda segment: (segment.start, segment.end),
        )
        for segment in ordered:
            if merged and merged[-1].speaker == speaker and segment.start <= merged[-1].end:
                previous = merged[-1]
                merged[-1] = Segment(
                    speaker, previous.start, max(previous.end, segment.end)
                )
            else:
                merged.append(segment)
    return sorted(merged, key=lambda segment: (segment.start, segment.speaker))
