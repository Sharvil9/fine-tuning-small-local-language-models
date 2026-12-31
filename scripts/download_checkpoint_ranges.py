"""Resume-free fallback for the pinned public conversion; verify SHA before installing."""

import concurrent.futures
import glob
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path("models/gemma-3-text-4b-it-4bit")
PARTIAL = ROOT / ".cache/huggingface/download/resumed-ranges.incomplete"
LOG = Path("evidence/gemma-range-resume-20261106.jsonl")
FINAL = ROOT / "model.safetensors"
URL = ("https://huggingface.co/mlx-community/gemma-3-text-4b-it-4bit/resolve/"
       "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e/model.safetensors")
SIZE = 2_560_876_251
SHA = "4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6"
CHUNK = 8 * 1024 * 1024

if FINAL.exists() or PARTIAL.exists() or LOG.exists():
    raise SystemExit("Existing output detected; preserve it and investigate")
fd = os.open(PARTIAL, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
os.ftruncate(fd, SIZE)
sources = glob.glob(str(ROOT / ".cache/huggingface/download/*4992*.incomplete"))
if len(sources) != 1:
    raise SystemExit("Expected one preserved Hub partial")
prefix_size = (os.stat(sources[0]).st_size // CHUNK) * CHUNK
prefix_hash = hashlib.sha256()
with open(sources[0], "rb") as source:
    for offset in range(0, prefix_size, CHUNK):
        block = source.read(CHUNK)
        if len(block) != CHUNK or os.pwrite(fd, block, offset) != CHUNK:
            raise OSError("prefix copy failed")
        prefix_hash.update(block)
print(f"Copied {prefix_size} bytes from preserved Hub partial", flush=True)


def fetch(bounds):
    start, end = bounds
    for attempt in range(1, 5):
        try:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                expected = f"bytes {start}-{end}/{SIZE}"
                data = response.read()
                if (response.status != 206 or response.headers.get("Content-Range") != expected
                        or len(data) != end - start + 1):
                    raise ValueError("unexpected range response")
            position = 0
            while position < len(data):
                written = os.pwrite(fd, data[position:], start + position)
                if written <= 0:
                    raise OSError("short write")
                position += written
            return {"start": start, "end": end, "attempt": attempt}
        except (urllib.error.URLError, ValueError, OSError):
            if attempt == 4:
                raise
            time.sleep(attempt)


try:
    chunks = [(start, min(start + CHUNK, SIZE) - 1) for start in range(prefix_size, SIZE, CHUNK)]
    with LOG.open("x", encoding="utf-8") as log, concurrent.futures.ThreadPoolExecutor(
        max_workers=16
    ) as pool:
        log.write(json.dumps({"copied_prefix_bytes": prefix_size,
                              "copied_prefix_sha256": prefix_hash.hexdigest(),
                              "source": sources[0]}) + "\n")
        log.flush()
        futures = [pool.submit(fetch, bounds) for bounds in chunks]
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            log.write(json.dumps(future.result()) + "\n")
            log.flush()
            if count % 16 == 0 or count == len(chunks):
                print(f"Verified ranges received: {count}/{len(chunks)}", flush=True)
    os.fsync(fd)
finally:
    os.close(fd)

with PARTIAL.open("rb") as handle:
    actual = hashlib.file_digest(handle, "sha256").hexdigest()
if actual != SHA:
    raise SystemExit(f"Weight hash mismatch: {actual}; partial preserved")
os.link(PARTIAL, FINAL)
print(f"Verified SHA-256 {actual}; installed {FINAL}; partial preserved", flush=True)
