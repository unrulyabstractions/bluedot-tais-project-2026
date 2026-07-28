"""HTTP layer for the results dashboard.

Deliberately stdlib-only (http.server): the dashboard must launch from a single
command on any machine that can already run the pipeline, without adding a web
framework to a research repo's dependency set.

All data comes from `discovery`, which is re-read per request — a run that
finishes while the dashboard is open appears on the next refresh.

Routes
    GET /                      the single-page app
    GET /static/<file>         app assets
    GET /api/index             runs, phases, top-level results, figures
    GET /api/run/<run>         every phase summary + configs for one run
    GET /api/json?path=<rel>   any JSON under outputs/ (raw inspector)
    GET /api/table?path=<rel>&limit=&offset=&q=   CSV rows (response inspector)
    GET /api/figure?path=<rel> a PNG
"""

from __future__ import annotations

import json
import traceback
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import discovery

STATIC = Path(__file__).parent / "static"

_CONTENT_TYPES = {".html": "text/html; charset=utf-8",
                  ".js": "text/javascript; charset=utf-8",
                  ".css": "text/css; charset=utf-8",
                  ".png": "image/png"}


class DashboardHandler(BaseHTTPRequestHandler):
    """One handler per request; `outputs` is bound via functools.partial."""

    outputs: Path

    # --- plumbing -----------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        # BaseHTTPRequestHandler logs every request to stderr by default, which
        # buries the launcher's banner. Errors still surface via _fail.
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # results change under the dashboard's feet; never let a proxy cache them
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, code: int = 200) -> None:
        self._send(code, json.dumps(payload, default=str).encode(),
                   "application/json; charset=utf-8")

    def _fail(self, code: int, exc: Exception) -> None:
        """Surface the real error to the browser — this is a debugging tool, so
        a stack trace in the UI is the feature, not a leak."""
        self._json({"error": str(exc), "type": type(exc).__name__,
                    "traceback": traceback.format_exc()}, code)

    # --- routing ------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            self._route(u.path, q)
        except FileNotFoundError as e:
            self._fail(404, e)
        except ValueError as e:
            self._fail(400, e)
        except Exception as e:  # noqa: BLE001 — a dashboard must not die on one bad file
            self._fail(500, e)

    def do_POST(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if u.path == "/api/land":
                from . import live
                return self._json(live.land_prompt(
                    self.outputs, body["run"], body.get("prompt", ""),
                    system=body.get("system") or None,
                    max_new_tokens=int(body.get("max_new_tokens", 256))))
            raise FileNotFoundError(u.path)
        except FileNotFoundError as e:
            self._fail(404, e)
        except (ValueError, KeyError) as e:
            self._fail(400, e)
        except Exception as e:  # noqa: BLE001
            self._fail(500, e)

    def _route(self, path: str, q: dict) -> None:
        if path in ("/", "/index.html"):
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])

        if path == "/api/index":
            return self._json(discovery.build_index(self.outputs))
        if path.startswith("/api/run/"):
            return self._json(discovery.load_run(self.outputs, unquote(path[len("/api/run/"):])))
        if path == "/api/json":
            return self._json(discovery.load_json_file(self.outputs, q["path"]))
        if path == "/api/table":
            return self._json(discovery.load_table(
                self.outputs, q["path"], limit=int(q.get("limit", 500)),
                offset=int(q.get("offset", 0)), query=q.get("q", "")))
        if path == "/api/figure":
            return self._send(200, discovery.read_figure(self.outputs, q["path"]), "image/png")

        # --- deep-inspection (debug UI) ---
        if path == "/api/files":
            return self._json(discovery.list_run_files(self.outputs, q["run"]))
        if path == "/api/steps":
            return self._json(discovery.run_steps(self.outputs, q["run"]))
        if path == "/api/log":
            return self._json(discovery.read_log(
                self.outputs, q["path"], tail=int(q.get("tail", 400)),
                query=q.get("q", ""),
                strip_progress=q.get("progress", "0") != "1"))
        if path == "/api/pt":
            return self._json(discovery.inspect_tensor(self.outputs, q["path"]))
        if path == "/api/text":
            return self._json(discovery.read_text(self.outputs, q["path"]))
        if path == "/api/pca":
            layer = q.get("layer")
            return self._json(discovery.pca_projection(
                self.outputs, q["run"], layer=int(layer) if layer not in (None, "") else None))

        # --- guided walkthrough (the experiment told as its six-step arc) ---
        if path == "/api/story":
            return self._json(discovery.build_story(self.outputs, q["run"]))
        if path == "/api/panel":
            return self._json(discovery.build_panel(self.outputs))

        # --- summary + detailed tools ---
        if path == "/api/ranking":
            return self._json(discovery.build_ranking(self.outputs))
        if path == "/api/projections":
            return self._json(discovery.response_projections(self.outputs, q["run"]))
        if path == "/api/cap":
            return self._json(discovery.build_cap(self.outputs, q["run"]))
        if path == "/api/roles":
            return self._json(discovery.build_roles(self.outputs, q["run"]))
        if path == "/api/live_runs":
            from . import live
            return self._json(live.live_runs(self.outputs))

        raise FileNotFoundError(path)

    def _static(self, rel: str) -> None:
        p = (STATIC / rel).resolve()
        if not p.is_relative_to(STATIC.resolve()) or not p.exists():
            raise FileNotFoundError(rel)
        self._send(200, p.read_bytes(),
                   _CONTENT_TYPES.get(p.suffix, "application/octet-stream"))


def serve(outputs: Path, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Block, serving the dashboard for `outputs`."""
    handler = partial(DashboardHandler)
    handler.outputs = outputs  # bound as a class attr on the partial's func
    DashboardHandler.outputs = outputs

    srv = ThreadingHTTPServer((host, port), DashboardHandler)
    n_runs = len(discovery.discover_runs(outputs))
    n_figs = len(discovery.discover_figures(outputs))
    # flush: stdout is block-buffered when redirected to a log, which otherwise
    # swallows the banner until the server is killed.
    print("  persona-em dashboard", flush=True)
    print(f"  serving {outputs}  ({n_runs} runs, {n_figs} top-level figures)", flush=True)
    print(f"\n    http://{host}:{port}\n", flush=True)
    print("  Ctrl-C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")
        srv.server_close()
