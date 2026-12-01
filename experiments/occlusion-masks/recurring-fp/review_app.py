"""Review smoke origin annotations in the browser.

    uv run review_app.py data/origin-batch1     # then open http://127.0.0.1:8766
    uv run review_app.py data/alert-board --page alert_board.html

The folder holds `annotations.json`, a list of items, and the files they name:

- `image`: a crop around the detection, `region` being its (xmin, ymin, xmax,
  ymax) in the full frame and `box` the detection box, all normalised;
- `mask`: a transparent PNG of the same size with the proposed mask outline;
- `claude`: the proposal (`smoke`, `origin`, `origin_kind`, `sam`, `sure`,
  `note`);
- `human`: what the reviewer validated, null until then.

The page only changes `human`. Each validation rewrites `annotations.json`.
The server listens on this machine only. `--page` serves another page of this
folder on the same terms: it reads the files of the batch folder and saves its
state in `annotations.json` (see `alert_board.py`).
"""

import argparse
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("review_app.html")
SAVED = "/annotations.json"


class Handler(SimpleHTTPRequestHandler):
    page = PAGE

    def do_GET(self):
        if self.path != "/":
            return super().do_GET()
        body = self.page.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # A JSON content type cannot be sent by another site without a CORS
        # preflight, which this server never answers.
        if self.path != SAVED or self.headers.get("Content-Type") != "application/json":
            return self.send_error(403)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            json.loads(body)
        except ValueError:
            return self.send_error(400, "not JSON")
        # Write beside the file, then swap: a crash never leaves it half written.
        target = Path(self.directory) / SAVED[1:]
        draft = target.with_suffix(".tmp")
        draft.write_bytes(body)
        draft.replace(target)
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        # A rebuilt batch reuses its file names: never show the earlier image.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):  # noqa: A002 (name set by the base class)
        pass


def make_server(folder, port, page=PAGE):
    handler = type("PageHandler", (Handler,), {"page": page})
    return ThreadingHTTPServer(
        ("127.0.0.1", port), partial(handler, directory=str(folder))
    )


def main():
    parser = argparse.ArgumentParser(description="Review origin annotations")
    parser.add_argument("folder", type=Path, help="batch folder")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", 8766))
    parser.add_argument("--page", type=Path, default=PAGE, help="page to serve")
    args = parser.parse_args()
    if not (args.folder / SAVED[1:]).exists():
        raise SystemExit(f"No annotations.json in {args.folder}")
    page = args.page if args.page.exists() else PAGE.with_name(args.page.name)
    server = make_server(args.folder, args.port, page)
    print(f"http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
