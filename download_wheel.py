"""Download a large wheel with parallel HTTP ranges and resumable parts."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.request import Request, urlopen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--sha256")
    return parser.parse_args()


def remote_size(url: str) -> int:
    request = Request(
        url,
        method="HEAD",
        headers={"User-Agent": "Windows-DL-wheel-downloader/1.0"},
    )
    with urlopen(request, timeout=30) as response:
        value = response.headers.get("Content-Length")
    if not value:
        raise RuntimeError(f"Server did not provide Content-Length: {url}")
    return int(value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_part(
    url: str,
    part_path: Path,
    start: int,
    end: int,
    retries: int = 6,
) -> None:
    expected_size = end - start + 1
    existing_size = part_path.stat().st_size if part_path.exists() else 0
    if existing_size > expected_size:
        part_path.unlink()
        existing_size = 0
    if existing_size == expected_size:
        return

    for attempt in range(1, retries + 1):
        range_start = start + existing_size
        request = Request(
            url,
            headers={
                "Range": f"bytes={range_start}-{end}",
                "User-Agent": "Windows-DL-wheel-downloader/1.0",
            },
        )
        try:
            with urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise RuntimeError(
                        f"Expected HTTP 206, received {response.status}"
                    )
                with part_path.open("ab") as output:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        existing_size += len(block)
            if existing_size == expected_size:
                return
            raise RuntimeError(
                f"Incomplete range {start}-{end}: "
                f"{existing_size}/{expected_size} bytes"
            )
        except Exception:
            if part_path.exists():
                existing_size = part_path.stat().st_size
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 15))


def download(
    url: str,
    output: Path,
    workers: int,
    expected_hash: str | None,
) -> None:
    total_size = remote_size(url)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and output.stat().st_size == total_size:
        if expected_hash and sha256(output) != expected_hash.lower():
            output.unlink()
        else:
            print(f"Using cached wheel: {output}", flush=True)
            return

    if output.exists():
        output.unlink()

    part_dir = output.with_name(output.name + ".parts")
    part_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(workers, 64, total_size))
    chunk_size = (total_size + workers - 1) // workers
    ranges: list[tuple[int, Path, int, int]] = []

    for index in range(workers):
        start = index * chunk_size
        if start >= total_size:
            break
        end = min(start + chunk_size - 1, total_size - 1)
        ranges.append((index, part_dir / f"{index:03d}.part", start, end))

    print(
        f"Downloading {output.name}: {total_size / 1024 / 1024:.1f} MiB "
        f"with {len(ranges)} connections",
        flush=True,
    )
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(ranges)) as executor:
        pending = {
            executor.submit(download_part, url, part_path, start, end): index
            for index, part_path, start, end in ranges
        }
        while pending:
            done, pending = wait(
                pending,
                timeout=5,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                future.result()
            downloaded = sum(
                part_path.stat().st_size if part_path.exists() else 0
                for _, part_path, _, _ in ranges
            )
            elapsed = max(time.monotonic() - started, 0.001)
            print(
                f"  {100 * downloaded / total_size:6.2f}%  "
                f"{downloaded / 1024 / 1024 / elapsed:6.2f} MiB/s",
                flush=True,
            )

    assembling = output.with_name(output.name + ".assembling")
    with assembling.open("wb") as destination:
        for _, part_path, _, _ in ranges:
            with part_path.open("rb") as source:
                shutil.copyfileobj(
                    source,
                    destination,
                    length=8 * 1024 * 1024,
                )

    if assembling.stat().st_size != total_size:
        raise RuntimeError("Assembled file has the wrong size")
    if expected_hash and sha256(assembling) != expected_hash.lower():
        raise RuntimeError("SHA-256 verification failed")

    assembling.replace(output)
    shutil.rmtree(part_dir)
    elapsed = max(time.monotonic() - started, 0.001)
    print(
        f"Completed {output.name} in {elapsed:.1f}s "
        f"({total_size / 1024 / 1024 / elapsed:.2f} MiB/s)",
        flush=True,
    )


def main() -> int:
    args = parse_args()
    last_error: Exception | None = None
    for url in args.url:
        try:
            print(f"Source: {url}", flush=True)
            download(
                url,
                args.output,
                args.workers,
                args.sha256,
            )
            return 0
        except Exception as exc:
            last_error = exc
            print(f"Source failed: {exc}", file=sys.stderr, flush=True)
    raise RuntimeError(f"All download sources failed: {last_error}")


if __name__ == "__main__":
    raise SystemExit(main())

