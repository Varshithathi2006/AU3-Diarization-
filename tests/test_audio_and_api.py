import io
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
import wave
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import numpy as np

import au3.model_service as model_service
from au3.audio import AudioError, decode_wav_bytes, extract_multipart_file
from au3.gateway import make_handler as gateway_handler
from au3.model_service import JobStore, make_handler as model_handler
from au3.types import Segment

SR = 16000


def wav_bytes(bursts=((0.5, 1.5),), duration_s=2.0, sample_rate=SR):
    t = np.arange(int(duration_s * sample_rate)) / sample_rate
    x = np.zeros_like(t)
    for start, end in bursts:
        mask = (t >= start) & (t < end)
        x[mask] = 0.5 * np.sin(2 * np.pi * 200 * t[mask])
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes((x * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def multipart_body(filename: str, payload: bytes) -> tuple[bytes, str]:
    boundary = "----au3test" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


class TestAudio(unittest.TestCase):
    def test_decode_wav(self):
        waveform, rate = decode_wav_bytes(wav_bytes())
        self.assertEqual(rate, SR)
        self.assertEqual(waveform.size, 2 * SR)
        self.assertLessEqual(float(np.max(np.abs(waveform))), 1.0)

    def test_bad_input_message(self):
        with self.assertRaises(AudioError):
            decode_wav_bytes(b"this is not audio at all")

    def test_too_long_message(self):
        with self.assertRaises(AudioError):
            decode_wav_bytes(wav_bytes(duration_s=4.0), max_duration_s=3.0)

    def test_multipart_extraction(self):
        payload = wav_bytes()
        body, content_type = multipart_body("meeting.wav", payload)
        filename, extracted = extract_multipart_file(body, content_type)
        self.assertEqual(filename, "meeting.wav")
        self.assertEqual(extracted, payload)


class TestApiEndToEnd(unittest.TestCase):
    """Gateway -> model service, over real HTTP on ephemeral ports."""

    @classmethod
    def setUpClass(cls):
        class FakeEmbedder:
            def embed(self, audio):
                return np.array([1.0, 0.0], dtype=np.float32)

        class FakeDetector:
            ready = True
            embedder = FakeEmbedder()
            speaker_window_s = 1.5
            speaker_hop_s = 0.75
            distance_threshold = 0.45

            def detect(self, waveform, sample_rate):
                return [Segment("speech", 0.5, 1.5)]

            def health_models(self):
                return {"speech_detector": "test", "speaker_embedding": "test"}

        cls.detector_patch = patch.object(
            model_service, "get_detector", return_value=FakeDetector()
        )
        cls.detector_patch.start()
        cls.model = ThreadingHTTPServer(("127.0.0.1", 0), model_handler(JobStore()))
        threading.Thread(target=cls.model.serve_forever, daemon=True).start()
        model_url = f"http://127.0.0.1:{cls.model.server_address[1]}"
        cls.gateway = ThreadingHTTPServer(("127.0.0.1", 0), gateway_handler(model_url))
        threading.Thread(target=cls.gateway.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.gateway.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.gateway.shutdown()
        cls.model.shutdown()
        cls.detector_patch.stop()

    def _get_json(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as response:
            return response.status, json.loads(response.read())

    def test_health_and_page(self):
        status, body = self._get_json("/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ready"])
        self.assertIn("speech_detector", body["models"])
        with urllib.request.urlopen(self.base + "/", timeout=5) as response:
            self.assertIn(b"Who spoke when?", response.read())

    def test_diarize_job_flow(self):
        body, content_type = multipart_body("sample.wav", wav_bytes())
        request = urllib.request.Request(
            self.base + "/diarize",
            data=body,
            method="POST",
            headers={"Content-Type": content_type},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            self.assertEqual(response.status, 202)
            job_id = json.loads(response.read())["job_id"]
        deadline = time.time() + 10
        while time.time() < deadline:
            _, job = self._get_json(f"/diarize/{job_id}")
            if job["status"] == "done":
                break
            time.sleep(0.05)
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["progress"], 1.0)
        self.assertEqual(len(job["segments"]), 1)
        self.assertAlmostEqual(job["segments"][0]["start"], 0.5, delta=0.25)

    def test_bad_input_is_a_clear_400(self):
        body, content_type = multipart_body("notes.txt", b"hello, not audio")
        request = urllib.request.Request(
            self.base + "/diarize",
            data=body,
            method="POST",
            headers={"Content-Type": content_type},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("WAV", json.loads(ctx.exception.read())["error"])


if __name__ == "__main__":
    unittest.main()
