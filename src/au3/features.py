"""Log-mel features for the trained speech detector (numpy only).

One feature vector every 10 ms, matching the energy baseline's hop so
the two detectors are directly comparable frame by frame:

* 25 ms Hann window, 10 ms hop, 512-point FFT (16 kHz audio; other
  sample rates are handled by scaling the window/hop/FFT, but the model
  was trained at 16 kHz and the product resamples nothing yet -- see
  ``trained_vad`` for the sample-rate guard).
* 40 triangular mel filters from 50 Hz to Nyquist, log of filterbank
  energy (floor 1e-10).
* Per-recording cepstral mean/variance normalisation (CMVN): each mel
  band is centred and scaled using the whole recording. The product is
  offline (upload up to 3 minutes, then process), so using the whole
  file's statistics is legitimate and removes most microphone/gain
  differences between recordings. It would need revisiting for live
  streaming, where only past audio is available.

No librosa/torchaudio: the filterbank is ~30 lines and easy to explain
and test, which matters more here than squeezing the last feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    window_ms: float = 25.0
    hop_ms: float = 10.0
    n_mels: int = 40
    fmin_hz: float = 50.0
    # fmax defaults to Nyquist.
    log_floor: float = 1e-10

    @property
    def window_samples(self) -> int:
        return int(round(self.window_ms * self.sample_rate / 1000.0))

    @property
    def hop_samples(self) -> int:
        return int(round(self.hop_ms * self.sample_rate / 1000.0))

    @property
    def n_fft(self) -> int:
        # Next power of two >= window (400 -> 512 at 16 kHz).
        n = 1
        while n < self.window_samples:
            n *= 2
        return n

    @property
    def hop_s(self) -> float:
        return self.hop_ms / 1000.0


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(config: FeatureConfig) -> np.ndarray:
    """Triangular mel filters, shape (n_mels, n_fft // 2 + 1), float32."""
    fmax = config.sample_rate / 2.0
    mel_points = np.linspace(
        _hz_to_mel(config.fmin_hz), _hz_to_mel(fmax), config.n_mels + 2
    )
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor(
        (config.n_fft + 1) * hz_points / config.sample_rate
    ).astype(int)
    bin_points = np.clip(bin_points, 0, config.n_fft // 2)

    filters = np.zeros((config.n_mels, config.n_fft // 2 + 1), dtype=np.float64)
    for m in range(config.n_mels):
        left, centre, right = bin_points[m], bin_points[m + 1], bin_points[m + 2]
        if centre > left:
            filters[m, left:centre] = (np.arange(left, centre) - left) / (
                centre - left
            )
        if right > centre:
            filters[m, centre:right] = (right - np.arange(centre, right)) / (
                right - centre
            )
        if filters[m].sum() == 0:  # degenerate narrow filter: keep centre bin
            filters[m, centre] = 1.0
    return filters.astype(np.float32)


def log_mel(
    waveform: np.ndarray,
    sample_rate: int,
    config: FeatureConfig | None = None,
    *,
    normalise: bool = True,
) -> np.ndarray:
    """Return log-mel features, shape (n_frames, n_mels), float32.

    Frame ``i`` covers ``[i*hop, i*hop + window)``; its centre time is
    ``i*hop_s + window_ms/2000``. Audio shorter than one window is
    zero-padded to a single frame; empty audio gives shape (0, n_mels).
    """
    config = config or FeatureConfig()
    if sample_rate != config.sample_rate:
        raise ValueError(
            f"features are configured for {config.sample_rate} Hz, "
            f"got {sample_rate} Hz"
        )
    x = np.asarray(waveform)
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError("waveform must be 1-D mono or 2-D (samples, channels)")
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float32, copy=False)
    if x.size == 0:
        return np.empty((0, config.n_mels), dtype=np.float32)
    if not np.all(np.isfinite(x)):
        raise ValueError("waveform contains non-finite samples")

    window, hop, n_fft = config.window_samples, config.hop_samples, config.n_fft
    if x.size < window:
        x = np.pad(x, (0, window - x.size))
    n_frames = 1 + (x.size - window) // hop
    hann = np.hanning(window).astype(np.float32)
    filters = mel_filterbank(config)  # (n_mels, n_bins)

    # Chunked framing + FFT so a 45-minute meeting stays memory-light:
    # each block is (block, window) float32, ~2000*400*4 = 3.2 MB.
    out = np.empty((n_frames, config.n_mels), dtype=np.float32)
    block = 2000
    for first in range(0, n_frames, block):
        last = min(n_frames, first + block)
        idx = np.arange(first, last)[:, None] * hop + np.arange(window)[None, :]
        frames = x[idx] * hann
        spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
        power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
        out[first:last] = np.log(power @ filters.T + config.log_floor)

    if normalise and n_frames > 1:
        mean = out.mean(axis=0, keepdims=True)
        std = out.std(axis=0, keepdims=True)
        out = (out - mean) / np.maximum(std, 1e-5)
    return out.astype(np.float32, copy=False)


def frame_centre_times(n_frames: int, config: FeatureConfig | None = None) -> np.ndarray:
    config = config or FeatureConfig()
    return np.arange(n_frames) * config.hop_s + config.window_ms / 2000.0


def labels_for_frames(
    n_frames: int,
    segments: list[tuple[float, float]],
    config: FeatureConfig | None = None,
) -> np.ndarray:
    """Binary speech label per frame: 1 if any segment covers its centre.

    Overlapping speakers still give label 1 (this detector finds speech,
    not speakers). Segments are (start_s, end_s) pairs.
    """
    centres = frame_centre_times(n_frames, config)
    labels = np.zeros(n_frames, dtype=np.float32)
    for start, end in segments:
        labels[(centres >= start) & (centres < end)] = 1.0
    return labels
