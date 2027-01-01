"""Local, authenticated wish UI. Separate from the read-only run inspector."""

from __future__ import annotations

import json
import re
import secrets
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agentpilot.domain.common import canonical_json
from agentpilot.project.models import is_local
from agentpilot.project.wish import Wish

STATIC = Path(__file__).parent / "static"
FILES = {
    "/": ("studio.html", "text/html"),
    "/studio.js": ("studio.js", "text/javascript"),
    "/studio.css": ("studio.css", "text/css"),
}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
MAX_BODY = 256 * 1024


def _run(wish, revision):
    try:
        wish.run(revision)
    except Exception as exc:
        # The public record includes a category. Provider text belongs to the private run.
        print(f"Wish {wish.root.name} revision {revision}: {type(exc).__name__}", file=sys.stderr)


def serve(root, model, batches=2, port=0):
    root = Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not model.strip() or batches < 1 or not 0 <= port <= 65535:
        raise ValueError("Check the configured model, batch count and port")
    token = secrets.token_urlsafe(32)

    def existing(name):
        if not isinstance(name, str) or not NAME.fullmatch(name) or (root / name).is_symlink():
            raise ValueError("Invalid wish")
        wish = Wish(root / name)
        if wish.state()["model"] != model:
            raise ValueError("Incompatible workspace model")
        return wish

    def route(path, data):
        if path == "/api/list":
            items = []
            for directory in root.iterdir():
                if not directory.is_dir() or not NAME.fullmatch(directory.name):
                    continue
                try:
                    state = existing(directory.name).state()
                except (OSError, ValueError, KeyError):
                    continue
                items.append(dict(id=directory.name, title=state["title"] or state["goal"],
                                  phase=state["phase"], modified=directory.stat().st_mtime_ns))
            items.sort(key=lambda row: row["modified"], reverse=True)
            return {"items": items, "local": is_local(model), "model": model, "batches": batches}
        if path == "/api/new":
            wish = Wish(root / secrets.token_hex(12))
            state = wish.create(data["goal"], model, batches=batches)
        else:
            wish = existing(data["id"])
            if path == "/api/state":
                return wish.state()
            if path == "/api/try":
                return wish.try_input(data["index"], data["input"])
            if path == "/api/source":
                return {"source": wish.source(data["index"])}
            if path == "/api/ask":
                return {"answer": wish.explain(data["question"], data.get("index"))}
            if path != "/api/change":
                raise ValueError("Unknown action")
            state = wish.change(
                data["revision"], answer=data.get("answer"), delegate=data.get("delegate", False),
                instruction=data.get("instruction"), example=data.get("example"),
            )
        workers.submit(_run, wish, state["revision"])
        return {"id": wish.root.name, "revision": state["revision"]}

    class Studio(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            workers.shutdown(wait=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, value, mime="application/json"):
            body = value if isinstance(value, bytes) else canonical_json(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                             "object-src 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path not in FILES:
                self.send(404, {})
                return
            name, mime = FILES[self.path]
            self.send(200, (STATIC / name).read_bytes(), mime)

        def do_POST(self):
            host = self.headers.get("Host")
            if (
                host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
                or self.headers.get("Origin", f"http://{host}") != f"http://{host}"
                or not secrets.compare_digest(self.headers.get("X-Studio", "").encode(), token.encode())
            ):
                self.send(403, {})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY or self.headers.get_content_type() != "application/json":
                    self.send(400, {})
                    return
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError
                canonical_json(data).encode()
                result = route(self.path, data)
            except FileExistsError:
                self.send(409, {})
            except (ValueError, KeyError, TypeError, RecursionError):
                self.send(400, {})
            except Exception:
                self.send(500, {})
            else:
                self.send(200, result)

    # Leave room for an answer or a change while an earlier request is still in flight.
    workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="wish")
    server = Studio(("127.0.0.1", port), Handler)
    server.url = f"http://127.0.0.1:{server.server_port}/#{token}"
    return server


def launch(args):
    with serve(args.root, args.model, 2 if args.batches is None else args.batches, args.port) as server:
        print(f"Private Studio link (keep it local)  {server.url}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
