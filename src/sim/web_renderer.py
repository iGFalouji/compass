"""Flask-based web renderer for remote/headless episode streaming.

Goal
----
Stream live CompassEnv episode frames to a browser via MJPEG over HTTP.
Useful on headless servers (e.g. HPC, cloud VMs) where a display is
not available.  Runs a background Flask server on a configurable port
and simultaneously records an MP4 (reusing the same frame pipeline as
CompassRenderer).

Classes
-------
CompassWebRenderer
    Wraps CompassRenderer in headless mode and adds an MJPEG streaming
    endpoint.  The browser shows a live view at ``http://host:port/``.

Usage
-----
    renderer = CompassWebRenderer(grid_size=50, port=5000)
    env = CompassEnv(cfg, spec)
    env.reset()
    while not env.is_done:
        env.step()
        renderer.render_frame(env)
    renderer.close()

References
----------
outlines_2.tex §6 (experiment design), sim/renderer.py (CompassRenderer).
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pygame
from flask import Flask, Response, render_template_string

from sim.renderer import CompassRenderer

logger = logging.getLogger(__name__)

_HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
  <title>COMPASS — Live Episode Viewer</title>
  <style>
    body {
      margin: 0; padding: 20px;
      background: #1e1e1e;
      display: flex; flex-direction: column; align-items: center;
      font-family: "DejaVu Sans Mono", monospace;
      color: #eee;
    }
    h1 { margin-bottom: 10px; }
    #frame {
      border: 2px solid #444; border-radius: 4px;
      max-width: 100%; height: auto;
    }
    .info { margin-top: 8px; color: #999; font-size: 0.85rem; }
  </style>
</head>
<body>
  <h1>COMPASS Episode Viewer</h1>
  <img id="frame" src="/video_feed" />
  <div class="info">Real-time simulation rendering (MJPEG stream)</div>
  <script>
    document.getElementById('frame').onerror = function() {
      setTimeout(() => {
        this.src = this.src.split('?')[0] + '?t=' + Date.now();
      }, 1000);
    };
  </script>
</body>
</html>
"""


class CompassWebRenderer:
    """Stream CompassEnv frames to a browser via MJPEG."""

    def __init__(
        self,
        grid_size: int = 50,
        port: int = 5000,
        output_path: Optional[str | Path] = None,
        fps: float = 10.0,
        cell_px: int = 24,
        save_video: bool = True,
    ):
        self.port = port

        # Underlying headless renderer (does the actual drawing + MP4)
        self._renderer = CompassRenderer(
            grid_size=grid_size,
            output_path=output_path,
            fps=fps,
            cell_px=cell_px,
            save_video=save_video,
            show=False,
        )

        # Latest JPEG frame for MJPEG streaming
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()

        self._start_web_server()

    # ── public API (delegates to CompassRenderer) ──────────────────────────

    def render_frame(self, env) -> None:
        """Draw one frame and update the MJPEG stream."""
        self._renderer.render_frame(env)

        # Grab the surface as a numpy array for streaming
        frame = pygame.surfarray.array3d(self._renderer.screen)
        frame = np.transpose(frame, (1, 0, 2))
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        with self._frame_lock:
            self._latest_frame = frame_bgr

    def set_metadata(self, meta: dict) -> None:
        self._renderer.set_metadata(meta)

    def close(self) -> None:
        self._renderer.close()

    # ── Flask MJPEG server ─────────────────────────────────────────────────

    def _start_web_server(self) -> None:
        app = Flask(__name__)
        # Suppress noisy werkzeug logs
        logging.getLogger("werkzeug").setLevel(logging.ERROR)

        @app.route("/")
        def index():
            return render_template_string(_HTML_TEMPLATE)

        @app.route("/video_feed")
        def video_feed():
            return Response(
                self._generate_frames(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )

        def _run():
            app.run(host="0.0.0.0", port=self.port,
                    debug=False, use_reloader=False, threaded=True)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        logger.info("Web viewer started at http://localhost:%d", self.port)
        print(f"Web viewer: http://localhost:{self.port}")

    def _generate_frames(self):
        while True:
            with self._frame_lock:
                if self._latest_frame is not None:
                    ok, buf = cv2.imencode(
                        ".jpg", self._latest_frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 85],
                    )
                    if ok:
                        yield (b"--frame\r\n"
                               b"Content-Type: image/jpeg\r\n\r\n"
                               + buf.tobytes() + b"\r\n")
            time.sleep(0.05)
