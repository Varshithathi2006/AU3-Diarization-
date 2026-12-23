"""Local API gateway: one address that serves the page and proxies the API.

The browser only ever talks to the gateway (port 8000). ``/diarize``,
``/diarize/{job_id}`` and ``/health`` are forwarded to the model service,
so the model can later move or scale without the page changing.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .audio import MAX_UPLOAD_REQUEST_BYTES

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def make_handler(model_url: str) -> type[BaseHTTPRequestHandler]:
    model_url = model_url.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def _send_json_error(self, status: int, message: str) -> None:
            payload = json.dumps({"error": message}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _proxy(self, method: str, body: bytes | None = None) -> None:
            request = urllib.request.Request(
                model_url + self.path,
                data=body,
                method=method,
                headers={
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() in ("content-type", "content-length")
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = response.read()
                    status = response.status
                    content_type = response.headers.get(
                        "Content-Type", "application/json"
                    )
            except urllib.error.HTTPError as exc:  # model said no: pass it on
                payload = exc.read()
                status = exc.code
                content_type = exc.headers.get("Content-Type", "application/json")
            except (urllib.error.URLError, TimeoutError):
                payload = b'{"error": "The model service is not reachable yet. Try again in a few seconds."}'
                status = 502
                content_type = "application/json"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                payload = STATIC_INDEX.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/health" or self.path.startswith("/diarize/"):
                self._proxy("GET")
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/diarize":
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    self._send_json_error(400, "Invalid Content-Length header.")
                    self.close_connection = True
                    return
                if length < 0:
                    self._send_json_error(400, "Invalid Content-Length header.")
                    self.close_connection = True
                    return
                if length > MAX_UPLOAD_REQUEST_BYTES:
                    self._send_json_error(
                        413, "That file is too large (limit 64 MB)."
                    )
                    self.close_connection = True
                    return
                self._proxy("POST", self.rfile.read(length) if length else b"")
            else:
                self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="AU-3 API gateway")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("GATEWAY_PORT", "8000"))
    )
    parser.add_argument(
        "--model-url",
        default=os.environ.get("MODEL_URL", "http://127.0.0.1:8001"),
    )
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.model_url))
    print(f"au3 gateway on http://{args.host}:{args.port} -> {args.model_url}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
