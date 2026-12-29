#!/usr/bin/env python3
"""Zero-dependency read-only LAN HTTP server for serving a Windows `adindex prep` handoff folder to Mac.

Usage (on Windows 10 Pro after `adindex prep` finishes):
    python scripts/windows_serve_handoff.py D:\\adindex_handoff --port 8765
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import socket
import socketserver
import urllib.parse
from pathlib import Path


def _guess_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "<WINDOWS_LAN_IP>"


def build_manifest(root: Path) -> list[dict[str, object]]:
    files: list[dict[str, object]] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in sorted(filenames):
            if fname.endswith(("-wal", "-shm", ".part")):
                continue
            fpath = Path(dirpath) / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            rel = fpath.relative_to(root).as_posix()
            files.append({"rel_path": rel, "size": st.st_size, "mtime": round(st.st_mtime, 2)})
    return files


def make_handler(root_dir: Path) -> type[http.server.BaseHTTPRequestHandler]:
    resolved_root = root_dir.resolve()

    class HandoffHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            # Keep terminal quiet for thousands of small proxy files; log only manifest & errors
            if args and "_manifest.json" in str(args[0]):
                super().log_message(format, *args)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            req_path = urllib.parse.unquote(parsed.path).lstrip("/")

            if req_path == "_manifest.json":
                payload = json.dumps(
                    {"root": str(resolved_root), "files": build_manifest(resolved_root)},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if not req_path:
                body = b"ad-footage-indexer handoff server ready. Fetch /_manifest.json.\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            target = (resolved_root / Path(*req_path.split("/"))).resolve()
            try:
                target.relative_to(resolved_root)
            except ValueError:
                self.send_error(403, "Forbidden")
                return
            if not target.is_file():
                self.send_error(404, "Not Found")
                return

            size = target.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with target.open("rb") as fh:
                while True:
                    chunk = fh.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

    return HandoffHandler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve portable adindex handoff folder over LAN HTTP (read-only).")
    parser.add_argument("handoff_dir", type=Path, help="Path to handoff directory created by `adindex prep`")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    root = args.handoff_dir.resolve()
    if not (root / "state.db").exists():
        raise SystemExit(f"ERROR: state.db not found in {root}. Run `adindex prep` first.")

    files = build_manifest(root)
    total_gb = sum(int(f["size"]) for f in files) / (1024**3)
    lan_ip = _guess_lan_ip()
    print(f"Serving {len(files):,} files ({total_gb:.2f} GB) from: {root}")
    print(f"Mac pull command:\n  python3 scripts/mac_pull_handoff.py http://{lan_ip}:{args.port} ~/adindex_handoff")
    print("Press Ctrl+C to stop after Mac finishes pulling.")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(root))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
