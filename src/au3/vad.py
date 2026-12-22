"""Energy-threshold voice activity detection (the Day 1 baseline).

The trained speech detector has to beat (or honestly compare against)
this. It is deliberately simple:

1. Split the waveform into short frames and compute each frame's energy
   in dBFS.
2. Estimate the noise floor as a low percentile of frame energies and put
   the threshold a fixed offset above it (capped so a quiet recording
   still triggers). An absolute threshold can be forced instead.
3. Smooth the frame decisions, then post-process segments: pad a little,
   merge across short silences, and drop very short blips.

The waveform is expected to be mono float samples normalised to roughly
[-1, 1] (see ``au3.audio.decode_wav_bytes``); stereo input shaped
``(samples, channels)`` is averaged to mono.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Segment

_EPS = 1e-12


@dataclass(frozen=True)
class VadConfig:
    frame_ms: float = 30.0
    hop_ms: float = 10.0
    noise_percentile: float = 10.0
    # Tuned on the two speaker-disjoint validation tune meetings
    # (ES2011c + TS3004d) on Day 1: 12 dB missed ~42-50% of speech on
    # distant-microphone AMI; 5-6 dB pooled VAD error was ~24%.
    offset_db: float = 6.0
    threshold_db: float | None = None  # absolute dBFS threshold override
    min_speech_s: float = 0.20
    min_silence_s: float = 0.30
    pad_s: float = 0.05
    smooth_frames: int = 5  # median smoothing window over frame energies

    def __post_init__(self) -> None:
        if self.frame_ms <= 0 or self.hop_ms <= 0:
            raise ValueError("frame_ms and hop_ms must be positive")
        if not 0 <= self.noise_percentile <= 100:
            raise ValueError("noise_percentile must be in [0, 100]")
        if self.min_speech_s < 0 or self.min_silence_s < 0 or self.pad_s < 0:
            raise ValueError("min_speech_s/min_silence_s/pad_s must be >= 0")
        if self.smooth_frames < 1 or self.smooth_frames % 2 == 0:
            raise ValueError("smooth_frames must be a positive odd number")


def _as_mono_float32(waveform: np.ndarray) -> np.ndarray:
    x = np.asarray(waveform)
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError("waveform must be 1-D mono or 2-D (samples, channels)")
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float32, copy=False)
    if x.size and not np.all(np.isfinite(x)):
        raise ValueError("waveform contains non-finite samples")
    return x


def frame_energies_db(
    waveform: np.ndarray, sample_rate: int, config: VadConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame start times in seconds, frame energies in dBFS)."""
    config = config or VadConfig()
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    x = _as_mono_float32(waveform)
    frame_len = max(1, int(round(config.frame_ms * sample_rate / 1000.0)))
    hop = max(1, int(round(config.hop_ms * sample_rate / 1000.0)))
    if x.size == 0:
        return np.empty(0), np.empty(0)
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    n_frames = 1 + (x.size - frame_len) // hop
    starts = np.arange(n_frames, dtype=np.float64) * hop / sample_rate

    # Chunked so a long meeting does not blow up memory: the strided view
    # is free, but the mean-square reduction is done a block at a time.
    energies = np.empty(n_frames, dtype=np.float64)
    block = 2000
    for first in range(0, n_frames, block):
        last = min(n_frames, first + block)
        idx = (
            np.arange(first, last)[:, None] * hop
            + np.arange(frame_len)[None, :]
        )
        frames = x[idx]
        mean_square = np.mean(frames.astype(np.float64) ** 2, axis=1)
        energies[first:last] = 10.0 * np.log10(mean_square + _EPS)
    return starts, energies


def _median_smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size == 0:
        return values
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(windows, axis=1)


def estimate_threshold_db(energies_db: np.ndarray, config: VadConfig) -> float:
    """Adaptive threshold: noise floor + offset, capped below the peak."""
    if config.threshold_db is not None:
        return float(config.threshold_db)
    noise_floor = float(np.percentile(energies_db, config.noise_percentile))
    peak = float(np.max(energies_db))
    # Cap at peak-6 dB so a quiet-but-clean recording (small dynamic
    # range) still triggers; with a normal dynamic range the cap does
    # not bind and the threshold is simply noise floor + offset.
    return min(noise_floor + config.offset_db, peak - 6.0)


def post_process_segments(
    raw: list[tuple[float, float]], duration_s: float, config: VadConfig
) -> list[Segment]:
    """Pad, merge across short silences, drop very short segments.

    Shared by the energy baseline and the trained detector so their
    comparison is about frame decisions, not segment cleanup.
    """
    padded = [
        (max(0.0, s - config.pad_s), min(duration_s, e + config.pad_s))
        for s, e in raw
    ]
    merged: list[list[float]] = []
    for start, end in padded:
        if merged and start - merged[-1][1] <= config.min_silence_s:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [
        Segment(speaker="speech", start=start, end=end)
        for start, end in merged
        if end - start >= config.min_speech_s
    ]


def energy_vad(
    waveform: np.ndarray, sample_rate: int, config: VadConfig | None = None
) -> list[Segment]:
    """Detect speech segments with an energy threshold.

    Returned segments carry the placeholder speaker label ``"speech"``;
    speaker grouping is a later stage.
    """
    config = config or VadConfig()
    x = _as_mono_float32(waveform)
    if x.size == 0:
        return []
    duration_s = x.size / sample_rate
    starts, energies = frame_energies_db(x, sample_rate, config)
    if energies.size == 0 or float(np.max(energies)) < -60.0:
        return []  # digital silence / nothing above -60 dBFS
    smoothed = _median_smooth(energies, config.smooth_frames)
    threshold = estimate_threshold_db(smoothed, config)
    active = smoothed >= threshold

    frame_len_s = config.frame_ms / 1000.0
    raw: list[tuple[float, float]] = []
    run_start: int | None = None
    for i, is_active in enumerate(active):
        if is_active and run_start is None:
            run_start = i
        elif not is_active and run_start is not None:
            raw.append((float(starts[run_start]), float(starts[i - 1]) + frame_len_s))
            run_start = None
    if run_start is not None:
        raw.append((float(starts[run_start]), float(starts[-1]) + frame_len_s))
    return post_process_segments(raw, duration_s, config)
