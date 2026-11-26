"""Download a pinned public training artifact and verify its published SHA-256."""

import argparse
import hashlib
import re
from pathlib import Path

import httpx


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, output: Path, digest: str, size: int, chunk_size: int) -> None:
    if not url.startswith("https://") or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
        raise ValueError("Supply a public HTTPS URL and its 64-character SHA-256.")
    if size <= 0 or chunk_size <= 0:
        raise ValueError("The artifact size and chunk size must be positive.")
    if output.exists():
        if sha256(output) != digest.lower():
            raise ValueError(f"Existing artifact does not match its expected hash: {output}")
        print(f"Verified existing {output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    with httpx.Client(follow_redirects=True, timeout=45) as client, partial.open("wb") as stream:
        for start in range(0, size, chunk_size):
            requested_end = min(start + chunk_size, size) - 1
            expected_range = f"bytes {start}-{requested_end}/{size}"
            for attempt in range(3):
                end = requested_end
                stream.seek(start)
                try:
                    with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as response:
                        response.raise_for_status()
                        if response.status_code == 200 and start == 0:
                            end = size - 1
                        elif response.headers.get("Content-Range") != expected_range:
                            raise ValueError(f"Unexpected response range for {output.name}")
                        position = start
                        for chunk in response.iter_bytes():
                            position += len(chunk)
                            if position > end + 1:
                                raise ValueError(f"Response exceeded the expected size for {output.name}")
                            stream.write(chunk)
                        if position != end + 1:
                            raise ValueError(f"Incomplete range for {output.name}")
                    break
                except (httpx.HTTPError, ValueError):
                    if attempt == 2:
                        raise
            print(f"{output.name} {end+1:,}/{size:,} bytes", flush=True)
            if end + 1 == size:
                break
    if partial.stat().st_size != size or sha256(partial) != digest.lower():
        raise ValueError(f"Downloaded artifact failed verification: {output.name}")
    partial.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    args = parser.parse_args()
    download(args.url, args.output, args.sha256, args.size, args.chunk_size)


if __name__ == "__main__":
    main()
