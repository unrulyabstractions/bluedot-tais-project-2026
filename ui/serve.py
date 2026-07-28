#!/usr/bin/env python
"""Serve the persona-space explorer on a free local port.

  python ui/serve.py            # picks a free port, prints the URL
  python ui/serve.py 8300       # or force one

Rebuild the data first if vectors changed:  python ui/build_data.py
"""
import http.server, socketserver, os, sys, socket, functools

HERE = os.path.dirname(os.path.abspath(__file__))

def free_port(preferred=None):
    cands = ([preferred] if preferred else []) + [8300, 8311, 8322, 8344, 8355, 0]
    for p in cands:
        if p is None:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return s.getsockname()[1]
            except OSError:
                continue
    raise SystemExit("no free port")

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # data changes as runs land; never let the browser serve a stale cache
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    want = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if not os.path.isdir(os.path.join(HERE, "data")):
        raise SystemExit("ui/data missing — run: python ui/build_data.py")
    port = free_port(want)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port),
                                functools.partial(Handler, directory=HERE)) as httpd:
        print(f"persona-space explorer  ->  http://localhost:{port}/")
        print("ctrl-C to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
