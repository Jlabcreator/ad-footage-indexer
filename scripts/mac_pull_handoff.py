#!/usr/bin/env python3
"""Zero-dependency resumable LAN HTTP puller on Mac for Windows `adindex prep` handoff packages.

Compatible with macOS system Python 3.9+ and Python 3.12+.

Usage (on Mac):
    python3 scripts/mac_pull_handoff.py http://<WINDOWS_LAN_IP>:8765 ~/adindex_handoff
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ALWAYS_REFRESH = {"state.db", "handoff_manifest.json"}


def _download_one(base_url: str, rel_path: str, expected_size: int, dst_root: Path) -> tuple[str, int, bool]:
    dst = dst_root / Path(*rel_path.split("/"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if rel_path not in ALWAYS_REFRESH and dst.exists() and dst.stat().st_size == expected_size:
        return rel_path, 0, True

    encoded = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
    url = f"{base_url.rstrip('/')}/{encoded}"
    tmp = dst.with_suffix(dst.suffix + ".part")

    # Bypass any system HTTP proxy for local LAN transfer!
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err = None
    for attempt in range(3):
        try:
            with opener.open(url, timeout=60) as resp, tmp.open("wb") as out:
                written = 0
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    written += len(buf)
            tmp.replace(dst)
            return rel_path, written, False
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {rel_path}: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull portable adindex handoff folder from Windows over LAN HTTP.")
    parser.add_argument("server_url", help="e.g. http://<WINDOWS_LAN_IP>:8765")
    parser.add_argument("dest_dir", type=Path, help="Local Mac destination directory, e.g. ~/adindex_handoff")
    parser.add_argument("--workers", type=int, default=8, help="Parallel HTTP download workers (default: 8)")
    args = parser.parse_args()

    base_url = args.server_url.rstrip("/")
    dst_root = args.dest_dir.expanduser().resolve()
    dst_root.mkdir(parents=True, exist_ok=True)

    # Explicitly bypass local HTTP proxy (Clash Verge 127.0.0.1:10808) for LAN IP!
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{base_url}/_manifest.json", timeout=30) as resp:
        manifest = json.loads(resp.read().decode("utf-8"))

    files = manifest.get("files") or []
    if not files:
        raise SystemExit("ERROR: Remote manifest is empty.")

    total_files = len(files)
    total_bytes = sum(int(f["size"]) for f in files)
    print(f"Remote handoff: {total_files:,} files ({total_bytes / (1024**3):.2f} GB) -> {dst_root}")

    t0 = time.time()
    done = 0
    skipped = 0
    downloaded_bytes = 0
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(_download_one, base_url, str(f["rel_path"]), int(f["size"]), dst_root)
            for f in files
        ]
        for fut in as_completed(futs):
            done += 1
            try:
                _rel, nbytes, was_skipped = fut.result()
                downloaded_bytes += nbytes
                if was_skipped:
                    skipped += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
            if done % 200 == 0 or done == total_files:
                elapsed = max(time.time() - t0, 0.01)
                mbps = (downloaded_bytes / (1024**2)) / elapsed
                print(
                    f"  Progress: {done:,}/{total_files:,} "
                    f"(skipped {skipped:,}, downloaded {downloaded_bytes / (1024**2):.1f} MB @ {mbps:.1f} MB/s)",
                    flush=True,
                )

    if errors:
        print(f"Completed with {len(errors)} errors (re-run command to resume):", file=sys.stderr)
        for e in errors[:10]:
            print("  -", e, file=sys.stderr)
        raise SystemExit(1)

    print(f"\nDone! Portable handoff ready at: {dst_root}")
    print("Next on Mac:")
    print(f'  adindex sample --work-dir "{dst_root}" --count 20')
    print(f'  adindex cloud --work-dir "{dst_root}" --output-dir ./adindex_output')


if __name__ == "__main__":
    main()
