"""Read-only browser preview for SSH use. No motor or configuration commands."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np


class PreviewServer:
    def __init__(self, host="0.0.0.0", port=8081):
        self._lock = threading.Lock()
        self._state = {"status": "starting", "target_name": "", "live_source": False}
        self._images = {}
        self._frame = None
        self._updated = time.monotonic()
        owner = self
        page = Path(__file__).with_name("viewer.html").read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == "/":
                    self.respond(200, "text/html; charset=utf-8", page)
                    return
                if url.path == "/status.json":
                    state = owner.snapshot()
                    self.respond(200, "application/json", json.dumps(state, allow_nan=False).encode())
                    return
                if url.path == "/sample":
                    try:
                        query = parse_qs(url.query)
                        x, y = float(query["x"][0]), float(query["y"][0])
                        sample = owner.sample(x, y)
                        self.respond(200, "application/json", json.dumps(sample).encode())
                    except (ValueError, KeyError, IndexError) as exc:
                        self.respond(400, "text/plain; charset=utf-8", str(exc).encode())
                    return
                with owner._lock:
                    jpeg = owner._images.get(url.path)
                if jpeg is None:
                    self.respond(404, "text/plain", b"No image available yet")
                else:
                    self.respond(200, "image/jpeg", jpeg)

            def respond(self, status, content_type, content):
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-store, max-age=0")
                    self.send_header("Content-Length", str(len(content)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(content)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       name="vision-preview", daemon=True)
        self.thread.start()

    def update(self, state, frame=None, overlay=None, mask=None):
        images = {}
        for route, image in (("/preview.jpg", overlay), ("/mask.jpg", mask)):
            if image is not None:
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise OSError("Could not encode browser preview")
                images[route] = encoded.tobytes()
        with self._lock:
            self._state = deepcopy(state)
            self._updated = time.monotonic()
            if frame is not None:
                self._frame = frame.copy()
                self._images = images

    def snapshot(self):
        with self._lock:
            state = deepcopy(self._state)
            state["viewer_age_s"] = round(time.monotonic() - self._updated, 3)
            state["preview_available"] = "/preview.jpg" in self._images
            state["mask_available"] = "/mask.jpg" in self._images
            return state

    def sample(self, x, y):
        if not np.isfinite([x, y]).all() or not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Sample coordinates must be between 0 and 1")
        with self._lock:
            if self._frame is None:
                raise ValueError("No camera frame yet")
            frame = self._frame
            px = min(frame.shape[1] - 1, round(x * (frame.shape[1] - 1)))
            py = min(frame.shape[0] - 1, round(y * (frame.shape[0] - 1)))
            patch = frame[max(0, py - 2):py + 3, max(0, px - 2):px + 3].copy()
        # Circular hue mean handles red near 0/179. S/V use the patch median.
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        radians = hsv[:, 0].astype(float) * (2 * np.pi / 180)
        hue = int(round(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean())
                        * 180 / (2 * np.pi))) % 180
        return {"pixel": [px, py], "hsv": [hue, int(np.median(hsv[:, 1])),
                                            int(np.median(hsv[:, 2]))],
                "note": "Sample from the latest original frame; thresholds still need testing."}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=1)
