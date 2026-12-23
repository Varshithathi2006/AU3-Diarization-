"""Audio input handling for the model service.

Day 1 supports PCM WAV only (standard library ``wave`` module), which is
what the AMI sample inputs and most recorders produce. Other formats
should fail with a clear message rather than a crash; adding a decoder
(e.g. soundfile/ffmpeg in the Docker image) is a later step.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from email.parser import BytesParser
from email.policy import default as email_policy

import numpy as np

MAX_DURATION_S = 180.0  # brief: upload a recording of up to three minutes
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_UPLOAD_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024


class AudioError(ValueError):
    """Bad input that should be shown to the user as-is."""


def _decode_ieee_float_wav(
    data: bytes, max_duration_s: float
) -> tuple[np.ndarray, int] | None:
    """Decode IEEE float WAV (format tag 3, 32/64-bit) if present; else None."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    offset = 12
    fmt_info: tuple[int, int, int, int] | None = None
    audio_data: bytes | None = None
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        payload_start = offset + 8
        payload_end = payload_start + chunk_size
        if payload_end > len(data):
            if chunk_id == b"data":
                raise AudioError(
                    "That WAV file is incomplete or truncated. "
                    "Please upload a complete PCM WAV recording."
                )
            break
        if chunk_id == b"fmt " and chunk_size >= 16:
            audio_format, channels, sample_rate, _, _, bits_per_sample = (
                struct.unpack_from("<HHIIHH", data, payload_start)
            )
            fmt_info = (audio_format, channels, sample_rate, bits_per_sample)
        elif chunk_id == b"data":
            audio_data = data[payload_start:payload_end]
        offset = payload_end + (chunk_size & 1)

    if fmt_info is None or fmt_info[0] != 3:
        return None
    _, channels, sample_rate, bits_per_sample = fmt_info
    if audio_data is None or sample_rate <= 0 or channels <= 0 or len(audio_data) == 0:
        raise AudioError("That WAV file contains no audio samples.")
    if bits_per_sample not in (32, 64):
        raise AudioError(
            f"Unsupported IEEE float WAV bit depth: {bits_per_sample} bits."
        )
    sample_width = bits_per_sample // 8
    frame_bytes = channels * sample_width
    if len(audio_data) % frame_bytes != 0:
        raise AudioError(
            "That WAV file is incomplete or truncated. "
            "Please upload a complete PCM WAV recording."
        )
    n_frames = len(audio_data) // frame_bytes
    duration_s = n_frames / sample_rate
    if duration_s > max_duration_s:
        shown_s = math.ceil(duration_s) if duration_s < max_duration_s + 1 else round(duration_s)
        raise AudioError(
            f"That recording is {shown_s} seconds long; "
            f"the limit is {max_duration_s:.0f} seconds (3 minutes)."
        )
    dtype = "<f4" if bits_per_sample == 32 else "<f8"
    samples = np.frombuffer(audio_data, dtype=dtype).astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32), sample_rate


def decode_wav_bytes(
    data: bytes, max_duration_s: float = MAX_DURATION_S
) -> tuple[np.ndarray, int]:
    """Decode PCM or IEEE-float WAV bytes to (mono float32 waveform in [-1, 1], rate)."""
    if not data:
        raise AudioError("The uploaded file is empty.")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            n_frames = wav.getnframes()
            raw = wav.readframes(n_frames)
    except (wave.Error, EOFError) as exc:
        float_decoded = _decode_ieee_float_wav(data, max_duration_s)
        if float_decoded is not None:
            return float_decoded
        raise AudioError(
            "Could not read that file as a WAV recording. "
            "Please upload a PCM .wav file (up to 3 minutes)."
        ) from exc

    if sample_rate <= 0 or channels <= 0 or n_frames == 0:
        raise AudioError("That WAV file contains no audio samples.")
    frame_bytes = channels * sample_width
    if len(raw) == 0:
        raise AudioError("That WAV file contains no audio samples.")
    if len(raw) % frame_bytes != 0:
        raise AudioError(
            "That WAV file is incomplete or truncated. "
            "Please upload a complete PCM WAV recording."
        )
    actual_frames = len(raw) // frame_bytes
    duration_s = actual_frames / sample_rate
    if duration_s > max_duration_s:
        shown_s = math.ceil(duration_s) if duration_s < max_duration_s + 1 else round(duration_s)
        raise AudioError(
            f"That recording is {shown_s} seconds long; "
            f"the limit is {max_duration_s:.0f} seconds (3 minutes)."
        )

    if sample_width == 1:  # 8-bit WAV is unsigned
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif sample_width == 3:  # 24-bit little-endian, no native dtype
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        values = np.where(values >= 2**23, values - 2**24, values)
        samples = values.astype(np.float32) / 2**23
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2**31
    else:
        raise AudioError(f"Unsupported WAV sample width: {sample_width} bytes.")

    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32), sample_rate


def extract_multipart_file(body: bytes, content_type: str) -> tuple[str, bytes]:
    """Pull the uploaded file out of a multipart/form-data body.

    Accepts the usual browser/curl form (field name ``file``) and falls
    back to the first part that carries a filename.
    """
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    try:
        message = BytesParser(policy=email_policy).parsebytes(header + body)
    except Exception as exc:  # malformed multipart from the client
        raise AudioError("Could not parse the upload. Please try again.") from exc
    fallback: tuple[str, bytes] | None = None
    for part in message.walk():
        if part.get_content_maintype() == "multipart":
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        if part.get_param("name", header="content-disposition") == "file":
            return filename or "upload.wav", payload
        if filename and fallback is None:
            fallback = (filename, payload)
    if fallback is not None:
        return fallback
    raise AudioError("No audio file was attached to the upload.")
