"""Verify and record the pinned local Gemma checkpoint without credentials in output."""

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

REPO = "mlx-community/gemma-3-text-4b-it-4bit"
REVISION = "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e"
WEIGHTS = "4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6"
MODEL = Path("models/gemma-3-text-4b-it-4bit").resolve(strict=True)
OUTPUT = Path("evidence/gemma-model-provenance-20261106.json")

if OUTPUT.exists():
    raise SystemExit("Evidence already exists; do not overwrite it")
command = ["hf", "cache", "verify", REPO, "--revision", REVISION, "--local-dir", str(MODEL),
           "--fail-on-missing-files", "--format", "json"]
check = subprocess.run(command, text=True, capture_output=True, check=False, timeout=600)
files = {}
for path in sorted(MODEL.rglob("*")):
    if path.is_file() and ".cache" not in path.relative_to(MODEL).parts:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        files[path.relative_to(MODEL).as_posix()] = {"size": path.stat().st_size, "sha256": digest}
ok = check.returncode == 0 and files.get("model.safetensors", {}).get("sha256") == WEIGHTS
result = {"recorded_at_utc": datetime.now(UTC).isoformat(), "repo": REPO, "revision": REVISION,
          "model_dir": str(MODEL), "expected_weights_sha256": WEIGHTS,
          "hub_verification": "passed" if ok else "failed", "verification_command": command,
          "verification_exit_code": check.returncode, "verification_stdout": check.stdout,
          "verification_stderr": check.stderr, "files": files}
with OUTPUT.open("x", encoding="utf-8") as handle:
    json.dump(result, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps({
    "status": result["hub_verification"], "files": len(files), "output": str(OUTPUT)
}))
if not ok:
    raise SystemExit(1)
