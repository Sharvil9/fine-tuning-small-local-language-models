"""Audit the authorized local Gemma tokenizer against training and validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from mlx_lm.utils import load_tokenizer

from project01.token_audit import audit_token_lengths

ROOT = Path(__file__).resolve().parents[1]
REPO = "mlx-community/gemma-3-text-4b-it-4bit"
REVISION = "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e"
EXPECTED_WEIGHT = "4992b5af91dcece8eb3911dd02c4196a7bb88c5379918f19a0b1e1be93f64ac6"


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; preserve old evidence and choose a new filename")
    started = time.monotonic()
    report = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "command_argv": [sys.executable, *sys.argv],
        "purpose": "real tokenizer and mask audit; no model inference or training",
        "max_seq_length": args.max_seq_length,
        "status": "failed",
    }
    try:
        model_dir = args.model_dir.resolve(strict=True)
        provenance = json.loads(args.model_manifest.read_text(encoding="utf-8"))
        if (
            provenance["repo"] != REPO
            or provenance["revision"] != REVISION
            or provenance["hub_verification"] != "passed"
            or Path(provenance["model_dir"]).resolve() != model_dir
            or provenance["files"]["model.safetensors"]["sha256"] != EXPECTED_WEIGHT
        ):
            raise ValueError("model provenance does not identify the approved checkpoint")
        required = (
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "tokenizer.model",
        )
        for name in required:
            path = (model_dir / name).resolve(strict=True)
            if (
                not path.is_relative_to(model_dir)
                or sha(path) != provenance["files"][name]["sha256"]
            ):
                raise ValueError(f"checkpoint artifact hash mismatch: {name}")
        data_dir = args.prepared_dir.resolve(strict=True)
        dataset_manifest = data_dir / "manifest.json"
        data = json.loads(dataset_manifest.read_text(encoding="utf-8"))
        report["model_manifest_sha256"] = sha(args.model_manifest)
        report["dataset_manifest_sha256"] = sha(dataset_manifest)
        report["model_dir"] = str(model_dir)
        report["dataset_files"] = {}
        tokenizer = load_tokenizer(
            model_dir, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True}
        )
        for split in ("train", "valid"):
            key = f"training/{split}.jsonl"
            path = (data_dir / key).resolve(strict=True)
            digest = sha(path)
            if not path.is_relative_to(data_dir) or digest != data["output_sha256"][key]:
                raise ValueError(f"prepared {split} hash mismatch")
            report["dataset_files"][key] = digest
            print(f"Auditing {split} tokenizer and prompt mask", flush=True)
            with path.open(encoding="utf-8") as handle:
                report["train" if split == "train" else "validation"] = audit_token_lengths(
                    tokenizer, (json.loads(line) for line in handle), args.max_seq_length
                )
        report["status"] = "completed"
        report["full_dataset_fits_limit"] = all(
            report[split]["ready_for_training"] for split in ("train", "validation")
        )
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "full_dataset_fits_limit": report.get("full_dataset_fits_limit"),
                "error": report.get("error"),
            }
        )
    )
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
