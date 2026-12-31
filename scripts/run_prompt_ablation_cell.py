#!/usr/bin/env python3
"""Generate exactly one preregistered M11 cell with the pinned local model.

The caller supplies the SHA-256 of preregistration.json and runs this process
under the existing resource watchdog. A cell directory is exclusive. Rows
are saved durably in cohort order, including length stops and actual failures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from pathlib import Path

from run_base_pilot import append, now, persist, sha
from run_frozen_cohort import GENERATION, ROOT, generate_response, prompt_tokens
from run_paired_cohort_evaluation import runtime_versions
from run_qlora_smoke import MEMORY_LIMIT, REPO, REVISION, WEIGHTS_SHA, event, peak, require

RUN_DIR = ROOT / "runs/prompt-ablation-297-20261110"
BASE_CONFIG = ROOT / "runs/base-cohort-210-20261109/config.json"
BASE_CONFIG_SHA = "d335a59ef6dc8e5125fa520288c5853bb26b74d9e8a7b98ea20aeed6cbac3388"
MODEL_MANIFEST = ROOT / "evidence/gemma-model-provenance-20261106.json"
MODEL_DIR = ROOT / "models/gemma-3-text-4b-it-4bit"
ADAPTER_DIR = ROOT / "runs/main-training-resume-20261110/checkpoints/step-01100"
ADAPTER_SHA = "0d4a5a050bdc5177d3158a1ea6197a7e6cd9ce7ff5efa417f1681d249b49bb93"
CHECKPOINT_SHA = "757eeff80f042bf14120f20e164813a1aebe23d2a57657ea15b04f602748505b"
CASE_COUNT = 297
CELLS = {
    "A": {"model": "base", "prompt": "original"},
    "B": {"model": "base", "prompt": "revised"},
    "C": {"model": "adapter", "prompt": "original"},
    "D": {"model": "adapter", "prompt": "revised"},
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_files(root, files):
    require(isinstance(files, dict) and files, "empty artifact inventory")
    for name, expected in files.items():
        relative = Path(name)
        require(
            not relative.is_absolute()
            and ".." not in relative.parts
            and "frozen_test" not in relative.parts
            and relative.name != "dev.json",
            f"unexpected artifact path: {name}",
        )
        path = (root / relative).resolve(strict=True)
        require(path.is_relative_to(root), f"artifact escaped its directory: {name}")
        require(path.is_file() and sha(path) == expected, f"artifact hash mismatch: {name}")


def locked_inputs(run_dir, cell, expected_sha):
    lock_path = run_dir / "preregistration.json"
    require(re.fullmatch("[0-9a-f]{64}", expected_sha), "invalid preregistration SHA-256")
    require(sha(lock_path) == expected_sha, "preregistration SHA-256 mismatch")
    lock = read_json(lock_path)
    require(
        lock["cells"] == CELLS
        and lock["generation"] == GENERATION
        and lock["base_revision"] == REVISION
        and lock["adapter_sha256"] == ADAPTER_SHA
        and lock["model_dir"] == MODEL_DIR.relative_to(ROOT).as_posix()
        and lock["adapter_dir"] == ADAPTER_DIR.relative_to(ROOT).as_posix(),
        "preregistration differs from fixed M11 conditions",
    )
    artifacts = lock["artifacts"]
    require(
        {
            "cohort.json",
            "prompts-original.jsonl",
            "prompts-revised.jsonl",
            "template-original.txt",
            "template-revised.txt",
            "preflight.json",
        }.issubset(artifacts),
        "required preflight artifacts are missing",
    )
    project_files = lock["project_files"]
    require(
        all(
            file.relative_to(ROOT).as_posix() in project_files
            for file in (BASE_CONFIG, MODEL_MANIFEST, Path(__file__).resolve())
        ),
        "required model, historical config or runner provenance missing",
    )
    verify_files(run_dir, artifacts)
    verify_files(ROOT, project_files)
    base = read_json(BASE_CONFIG)
    require(
        project_files[BASE_CONFIG.relative_to(ROOT).as_posix()] == BASE_CONFIG_SHA
        and project_files[MODEL_MANIFEST.relative_to(ROOT).as_posix()]
        == base["model_provenance_sha256"]
        and lock["base_shared"] == base["shared"]
        and lock["versions"] == base["versions"] == runtime_versions(),
        "historical model provenance, shared configuration or runtime differs",
    )

    provenance = read_json(MODEL_MANIFEST)
    model_files = {
        p.relative_to(MODEL_DIR).as_posix()
        for p in MODEL_DIR.rglob("*")
        if p.is_file() and p.relative_to(MODEL_DIR).parts[0] != ".cache"
    }
    require(
        provenance["repo"] == REPO
        and provenance["revision"] == REVISION
        and provenance["hub_verification"] == "passed"
        and provenance["expected_weights_sha256"] == WEIGHTS_SHA
        and provenance["files"]["model.safetensors"]["sha256"] == WEIGHTS_SHA
        and model_files == set(provenance["files"]),
        "local model provenance or inventory differs from the registered base",
    )
    for name, details in provenance["files"].items():
        require(
            project_files[(MODEL_DIR / name).relative_to(ROOT).as_posix()] == details["sha256"],
            f"model file not bound to registered digest: {name}",
        )
    checkpoint = read_json(ADAPTER_DIR / "checkpoint.json")
    require(
        checkpoint["step"] == 1100
        and checkpoint["adapter_sha256"] == ADAPTER_SHA
        and project_files[(ADAPTER_DIR / "adapters.safetensors").relative_to(ROOT).as_posix()]
        == ADAPTER_SHA
        and project_files[(ADAPTER_DIR / "adapter_config.json").relative_to(ROOT).as_posix()]
        == checkpoint["adapter_config_sha256"]
        and project_files[(ADAPTER_DIR / "checkpoint.json").relative_to(ROOT).as_posix()]
        == CHECKPOINT_SHA,
        "step-1100 checkpoint identity or adapter config differs",
    )
    require(
        base["shared"]["base_revision"] == REVISION
        and base["shared"]["model_weights_sha256"] == WEIGHTS_SHA
        and base["shared"]["decoding"] == GENERATION,
        "runtime or generation settings differ from the registered base",
    )

    condition = CELLS[cell]
    prompt_file = f"prompts-{condition['prompt']}.jsonl"
    cases = read_json(run_dir / "cohort.json")["cases"]
    with (run_dir / prompt_file).open(encoding="utf-8") as handle:
        prompts = [json.loads(line) for line in handle]
    ids = [(row["source_id"], row["db_id"]) for row in cases]
    require(
        len(ids) == len(set(ids)) == len({key for key, _ in ids}) == CASE_COUNT
        and [(row["source_id"], row["db_id"]) for row in prompts] == ids,
        "prompt IDs or order differ from the unique frozen cohort",
    )
    for row in prompts:
        tokens = row["prompt_token_ids"]
        require(
            len(row["messages"]) == 1
            and set(row["messages"][0]) == {"role", "content"}
            and row["messages"][0]["role"] == "user"
            and isinstance(row["messages"][0]["content"], str)
            and isinstance(tokens, list)
            and 0 < len(tokens) <= 3072 - GENERATION["max_tokens"]
            and all(type(token) is int and token >= 0 for token in tokens),
            f"invalid locked prompt: {row['source_id']}",
        )
    shared = {**base["shared"], "prompt_sha256": artifacts[prompt_file]}
    return lock, prompts, shared


def verify_adapter(model, mx):
    from mlx.utils import tree_flatten

    saved = mx.load(str(ADAPTER_DIR / "adapters.safetensors"))
    loaded = {
        name: value
        for name, value in tree_flatten(model.parameters())
        if name.rsplit(".", 1)[-1] in {"lora_a", "lora_b"}
    }
    require(
        len(saved) == 112 and set(saved) == set(loaded),
        "loaded adapter tensor names differ from the selected checkpoint",
    )
    require(
        all(saved[k].shape == loaded[k].shape and saved[k].dtype == loaded[k].dtype for k in saved),
        "loaded adapter shape or dtype differs from the selected checkpoint",
    )
    equal = mx.stack(
        [mx.all(loaded[k] == value) & mx.all(mx.isfinite(value)) for k, value in saved.items()]
    )
    require(bool(mx.all(equal).item()), "loaded adapter tensors differ from the saved tensors")
    return len(saved)


def run_cell(args, run_dir):
    condition = CELLS[args.cell]
    cell_dir = run_dir / args.cell
    cell_dir.mkdir()
    started = time.monotonic()
    output_file = cell_dir / "predictions.jsonl"
    config_file = cell_dir / "config.json"
    counts = Counter()
    status = "failed"
    failure = None
    received_signal = None
    peak_mlx = None

    def interrupt(signum, _frame):
        nonlocal received_signal
        received_signal = signum
        # The registered streaming helper preserves partial text on exceptions.
        raise InterruptedError(f"received {signal.Signals(signum).name}")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    event(cell_dir, "started", cell=args.cell, pid=os.getpid())
    try:
        lock, prompts, shared = locked_inputs(run_dir, args.cell, args.prereg_sha256)
        use_adapter = condition["model"] == "adapter"
        persist(
            config_file,
            {
                "cell": args.cell,
                **condition,
                "preregistration_sha256": args.prereg_sha256,
                "cohort_sha256": lock["artifacts"]["cohort.json"],
                "prompt_sha256": shared["prompt_sha256"],
                "base_revision": REVISION,
                "adapter_sha256": ADAPTER_SHA if use_adapter else None,
                "generation": GENERATION,
                "shared": shared,
                "versions": runtime_versions(),
                "batch_size": 1,
                "expected_case_count": CASE_COUNT,
                "command_argv": [sys.executable, *sys.argv],
                "script_sha256": sha(Path(__file__)),
                "pid": os.getpid(),
                "started_utc": now(),
            },
        )
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        mx.set_memory_limit(MEMORY_LIMIT)
        mx.reset_peak_memory()
        mx.random.seed(GENERATION["seed"])
        load_started = time.monotonic()
        model, tokenizer = load(
            str(MODEL_DIR),
            tokenizer_config={"local_files_only": True, "trust_remote_code": False},
            adapter_path=str(ADAPTER_DIR) if use_adapter else None,
            lazy=False,
            trust_remote_code=False,
        )
        model.eval()
        adapter_tensors = verify_adapter(model, mx) if use_adapter else 0
        peak_mlx = peak(mx)
        event(
            cell_dir,
            "model_loaded",
            load_seconds=time.monotonic() - load_started,
            peak_mlx_bytes=peak_mlx,
            adapter_tensors_verified=adapter_tensors,
        )
        template_sha = hashlib.sha256(
            json.dumps(tokenizer.chat_template, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        require(
            template_sha == shared["chat_template_sha256"],
            "loaded chat template differs from the registered template",
        )
        require(
            all(
                prompt_tokens(tokenizer, row["messages"][0]) == row["prompt_token_ids"]
                for row in prompts
            ),
            "loaded tokenizer does not reproduce the frozen prompt tokens",
        )
        event(cell_dir, "all_prompt_tokens_verified", count=CASE_COUNT)
        mx.random.seed(GENERATION["seed"])
        sampler = make_sampler(temp=GENERATION["temperature"])
        with output_file.open("x", encoding="utf-8") as output:
            for index, row in enumerate(prompts, 1):
                single = time.monotonic()
                timestamp = now()
                tokens = row["prompt_token_ids"]
                generated = generate_response(model, tokenizer, tokens, sampler)
                if received_signal is not None:
                    generated["finish_reason"] = "interrupted"
                append(
                    output,
                    {
                        "source_id": row["source_id"],
                        "db_id": row["db_id"],
                        "prompt_token_ids": tokens,
                        "prompt_tokens": len(tokens),
                        "started_utc": timestamp,
                        "finished_utc": now(),
                        "elapsed_seconds": time.monotonic() - single,
                        **generated,
                    },
                )
                counts[generated["finish_reason"]] += 1
                peak_mlx = mx.get_peak_memory()
                peak(mx)
                require(
                    generated["finish_reason"] in {"stop", "length"},
                    f"{row['source_id']}: {generated.get('error', generated['finish_reason'])}",
                )
                if index % 10 == 0 or index == CASE_COUNT:
                    event(cell_dir, "generation_progress", completed=index, peak_mlx_bytes=peak_mlx)
                    print(f"{args.cell}: {index}/{CASE_COUNT}", flush=True)
        require(sum(counts.values()) == CASE_COUNT, "incomplete prediction set")
        require(
            sha(run_dir / "preregistration.json") == args.prereg_sha256,
            "preregistration changed during generation",
        )
        verify_files(run_dir, lock["artifacts"])
        verify_files(ROOT, lock["project_files"])
        status = "completed"
    except Exception as exc:
        status = "interrupted" if received_signal is not None else "failed"
        failure = f"{type(exc).__name__}: {exc}"[:1000]
    event(cell_dir, "finished", status=status, error=failure, signal=received_signal)
    summary = {
        "status": status,
        "cell": args.cell,
        "case_count": sum(counts.values()),
        "expected_case_count": CASE_COUNT,
        "config_sha256": sha(config_file) if config_file.is_file() else None,
        "predictions_sha256": sha(output_file) if output_file.is_file() else None,
        "events_sha256": sha(cell_dir / "events.jsonl"),
        "preregistration_sha256": args.prereg_sha256,
        "finish_reason_counts": dict(counts),
        "peak_mlx_bytes": peak_mlx,
        "elapsed_seconds": time.monotonic() - started,
        "finished_utc": now(),
        "signal": received_signal,
        "error": failure,
    }
    persist(cell_dir / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if status == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--cell", required=True, choices=CELLS)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--verify-only", action="store_true", help="Verify locked inputs offline.")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve(strict=True)
    require(run_dir == RUN_DIR, "unexpected run directory")
    if args.verify_only:
        _, prompts, _ = locked_inputs(run_dir, args.cell, args.prereg_sha256)
        print(json.dumps({"status": "verified", "cell": args.cell, "case_count": len(prompts)}))
        return 0
    return run_cell(args, run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
