"""Model service: owns the diarization pipeline behind a job API.

Endpoints (kept exactly as the brief specifies):
    POST /diarize            audio file -> {"job_id": ...}
    GET  /diarize/{job_id}   progress, then segments
    GET  /health             model versions and readiness

Speech detection uses the trained TCN detector (``models/vad_tcn.npz``,
numpy inference) when its weights are present, with the energy-threshold
VAD as fallback. Short speech windows are embedded with the pretrained
SpeechBrain ECAPA model and clustered by average-linkage cosine distance.
Set ``AU3_VAD`` to ``trained``, ``energy`` or ``auto`` (default) to choose.

Standard library HTTP only, so the Docker image stays small and there is
no web-framework magic to explain in the review call. Jobs run on a
worker thread so a long file never blocks the page; job state is
in-memory, which is fine for a single local user.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .audio import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_REQUEST_BYTES,
    AudioError,
    decode_wav_bytes,
    extract_multipart_file,
)
from .speaker import ECAPAEmbedder, MODEL_VERSION, diarize, speaker_settings
from .overlap import (
    restrict_overlaps,
    OverlapDetector,
    OverlapRegion,
    load_overlap_detector,
    overlapping_intervals,
)
from .trained_vad import UPLOAD_THRESHOLD, TrainedVad, load_trained_vad
from .types import Segment
from .vad import energy_vad


class Detector:
    """Chooses trained vs energy speech detection (AU3_VAD env var)."""

    def __init__(self) -> None:
        self.mode = os.environ.get("AU3_VAD", "auto").lower()
        self.trained: TrainedVad | None = None
        self.embedder = ECAPAEmbedder()
        self.overlap_detector: OverlapDetector | None = None
        self.overlap_load_error: str | None = None
        try:
            self.overlap_detector = load_overlap_detector()
        except Exception as exc:
            self.overlap_load_error = f"{type(exc).__name__}: {exc}"
        (
            self.speaker_window_s,
            self.speaker_hop_s,
            self.distance_threshold,
        ) = speaker_settings()
        self.load_error: str | None = None
        if self.mode in ("auto", "trained"):
            try:
                self.trained = load_trained_vad()
            except Exception as exc:  # missing/corrupt weights
                self.load_error = str(exc)
        elif self.mode != "energy":
            self.load_error = f"unknown AU3_VAD={self.mode!r} (use auto/trained/energy)"

    @property
    def ready(self) -> bool:
        vad_ready = (
            self.mode == "energy"
            or self.trained is not None
            or self.mode == "auto"
        )
        speaker_ready = self.embedder.dependency_error is None and all(
            importlib.util.find_spec(module) is not None
            for module in ("scipy", "torch", "torchaudio")
        )
        return (
            vad_ready
            and self.overlap_detector is not None
            and speaker_ready
            and self.embedder.ensure_ready()
        )

    @property
    def using_trained(self) -> bool:
        return self.trained is not None and self.mode != "energy"

    def detect(self, waveform, sample_rate: int) -> list[Segment]:
        if self.using_trained:
            assert self.trained is not None
            return self.trained.segments(waveform, sample_rate)
        if self.mode == "trained":
            raise RuntimeError(
                f"trained speech detector requested but unavailable: {self.load_error}"
            )
        return energy_vad(waveform, sample_rate)

    def detect_overlaps(
        self, waveform, sample_rate: int
    ) -> list[OverlapRegion]:
        if self.overlap_detector is None:
            raise RuntimeError(
                f"overlap detector unavailable: {self.overlap_load_error}"
            )
        return self.overlap_detector.regions(waveform, sample_rate)

    def health_models(self) -> dict[str, object]:
        models: dict[str, object] = {
            "speech_detector": (
                self.trained.version if self.using_trained and self.trained
                else "energy-threshold-baseline-v0"
            ),
            "speech_detector_mode": self.mode,
            "speaker_embedding": MODEL_VERSION,
            "speaker_embedding_ready": (
                self.embedder.dependency_error is None
                and self.embedder._classifier is not None
            ),
            "speaker_embedding_loaded": self.embedder._classifier is not None,
            "clustering": "average-linkage-cosine-v1",
            "overlap_detector": (
                self.overlap_detector.version
                if self.overlap_detector is not None
                else "unavailable"
            ),
            "overlap_detector_ready": self.overlap_detector is not None,
            "speaker_window_s": self.speaker_window_s,
            "speaker_hop_s": self.speaker_hop_s,
            "speaker_distance_threshold": self.distance_threshold,
        }
        if self.using_trained and self.trained:
            models["speech_detector_threshold"] = UPLOAD_THRESHOLD
        if self.load_error and not self.using_trained:
            models["speech_detector_fallback_reason"] = self.load_error
        if self.overlap_detector is not None:
            models["overlap_threshold"] = self.overlap_detector.threshold
        if self.overlap_load_error:
            models["overlap_detector_error"] = self.overlap_load_error
        if self.embedder.dependency_error:
            models["speaker_embedding_error"] = self.embedder.dependency_error
        if self.embedder.load_error:
            models["speaker_embedding_error"] = self.embedder.load_error
        return models


_DETECTOR: Detector | None = None
_DETECTOR_LOCK = threading.Lock()


def get_detector() -> Detector:
    global _DETECTOR
    with _DETECTOR_LOCK:
        if _DETECTOR is None:
            _DETECTOR = Detector()
        return _DETECTOR


@dataclass
class Job:
    job_id: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    segments: list[dict[str, object]] = field(default_factory=list)
    overlaps: list[dict[str, object]] = field(default_factory=list)
    error: str | None = None

    finished_at: float | None = None

    def as_dict(self) -> dict[str, object]:
        body: dict[str, object] = {
            "job_id": self.job_id,
            "status": self.status,
            "progress": self.progress,
        }
        if self.status == "done":
            body["segments"] = self.segments
            body["overlaps"] = self.overlaps
        if self.error:
            body["error"] = self.error
        return body


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def _prune(self) -> None:
        cutoff = time.monotonic() - 3600
        self._jobs = {
            key: job for key, job in self._jobs.items()
            if job.finished_at is None or job.finished_at > cutoff
        }

    def create(self) -> Job | None:
        job = Job(job_id=uuid.uuid4().hex[:12])
        with self._lock:
            self._prune()
            # Bound CPU and model memory on the target laptop.
            if any(item.status in ("queued", "running") for item in self._jobs.values()):
                return None
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._prune()
            return self._jobs.get(job_id)


def run_pipeline(job: Job, audio_bytes: bytes) -> None:
    """Run the pipeline for one job, updating progress."""
    try:
        job.status = "running"
        job.progress = 0.1
        waveform, sample_rate = decode_wav_bytes(audio_bytes)
        job.progress = 0.4
        detector = get_detector()
        speech = detector.detect(waveform, sample_rate)
        job.progress = 0.55
        overlaps = restrict_overlaps(detector.detect_overlaps(waveform, sample_rate), speech)
        job.progress = 0.65

        def update_embedding_progress(completed: int, total: int) -> None:
            job.progress = 0.65 + 0.30 * completed / total

        speakers = diarize(
            waveform,
            sample_rate,
            speech,
            embedder=detector.embedder,
            window_s=detector.speaker_window_s,
            hop_s=detector.speaker_hop_s,
            distance_threshold=detector.distance_threshold,
            progress=update_embedding_progress,
            overlap_regions=overlaps,
        )
        job.progress = 0.95
        job.segments = [
            {"speaker": s.speaker, "start": round(s.start, 3), "end": round(s.end, 3)}
            for s in speakers
        ]
        job.overlaps = [
            {
                "start": round(region.start, 3),
                "end": round(region.end, 3),
                "speaker_count": region.speaker_count,
            }
            for region in overlapping_intervals(speakers)
        ]
        job.progress = 1.0
        job.status = "done"
    except AudioError as exc:
        job.status = "error"
        job.error = str(exc)
    except Exception as exc:  # keep the service alive; report plainly
        job.status = "error"
        job.error = f"Processing failed: {exc}"
    finally:
        job.finished_at = time.monotonic()


def make_handler(store: JobStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass  # quiet; the gateway is the user-facing surface

        def _send_json(self, status: int, body: dict[str, object]) -> None:
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "ready": get_detector().ready,
                        "service": "au3-model",
                        "version": __version__,
                        "models": get_detector().health_models(),
                    },
                )
            elif self.path.startswith("/diarize/"):
                job = store.get(self.path.removeprefix("/diarize/").strip("/"))
                if job is None:
                    self._send_json(404, {"error": "Unknown job ID."})
                else:
                    self._send_json(200, job.as_dict())
            else:
                self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if self.path != "/diarize":
                self._send_json(404, {"error": "Not found."})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                self._send_json(400, {"error": "No audio file was uploaded."})
                return
            if length > MAX_UPLOAD_REQUEST_BYTES:
                self._send_json(413, {"error": "That file is too large (limit 64 MB)."})
                return
            body = self.rfile.read(length)
            content_type = self.headers.get("Content-Type", "")
            try:
                if content_type.startswith("multipart/form-data"):
                    _, audio_bytes = extract_multipart_file(body, content_type)
                else:  # raw audio bytes, e.g. curl --data-binary @file.wav
                    audio_bytes = body
                if len(audio_bytes) > MAX_UPLOAD_BYTES:
                    self._send_json(
                        413, {"error": "That file is too large (limit 64 MB)."}
                    )
                    return
                # Validate up front so bad input fails fast and clearly,
                # instead of as an asynchronous job error.
                decode_wav_bytes(audio_bytes)
            except AudioError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            job = store.create()
            if job is None:
                self._send_json(429, {"error": "A recording is processing. Please retry when it finishes."})
                return
            threading.Thread(
                target=run_pipeline, args=(job, audio_bytes), daemon=True
            ).start()
            self._send_json(202, {"job_id": job.job_id, "status": job.status})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="AU-3 model service")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("MODEL_PORT", "8001"))
    )
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(JobStore()))
    print(f"au3 model service on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
