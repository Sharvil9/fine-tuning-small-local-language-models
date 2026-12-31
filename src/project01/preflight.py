"""Small, dependency-tolerant probes used before a local MLX experiment."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_preflight(project_root: Path) -> dict[str, Any]:
    """Return factual local-runtime information without downloading anything."""

    disk = shutil.disk_usage(project_root)
    facts: dict[str, Any] = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "command": "project01 preflight",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "macos": platform.mac_ver()[0],
            "executable": sys.executable,
        },
        "disk": {"path": str(project_root), "free_bytes": disk.free, "total_bytes": disk.total},
        "packages": {
            name: _package_version(name)
            for name in (
                "mlx",
                "mlx-lm",
                "torch",
                "transformers",
                "peft",
                "datasets",
                "huggingface-hub",
                "sqlglot",
                "pytest",
                "ruff",
            )
        },
        "mlx": None,
        "torch_mps": None,
        "model_operations": "not_attempted",
        "gemma_terms_acceptance": "owner_confirmation_required",
    }

    facts["hardware"] = {}
    if platform.system() == "Darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize")):
            result = subprocess.run(
                ["/usr/sbin/sysctl", "-n", name],
                capture_output=True,
                text=True,
                timeout=10,
            )
            facts["hardware"][key] = result.stdout.strip() if result.returncode == 0 else None

    # Native backends may abort on unsupported machines: keep probes in children.
    facts["mlx"] = _probe(
        "import mlx.core as m; import json; "
        "a=m.array([[1.,2.],[3.,4.]]); b=a@a; "
        "g=m.grad(lambda x:m.sum(x*x))(a); m.eval(b,g); "
        "print(json.dumps({'default_device':str(m.default_device()),"
        "'metal_available':m.metal.is_available(),'matmul':b.tolist(),"
        "'gradient':g.tolist(),'device_info':m.device_info()}))"
    )
    if _package_version("torch"):
        facts["torch_mps"] = _probe(
            "import torch as t; import json; "
            "ok=t.backends.mps.is_available(); "
            "print(json.dumps({'built':t.backends.mps.is_built(),'available':ok,"
            "'sum':t.ones((2,2),device='mps').sum().item() if ok else None}))"
        )
    else:
        facts["torch_mps"] = {"status": "not_installed_in_this_environment"}

    facts["huggingface"] = {"token_present": False, "authenticated": "not_checked"}
    try:
        from huggingface_hub import get_token

        facts["huggingface"]["token_present"] = bool(get_token())
    except ImportError:
        pass
    facts["native_mlx_ready"] = (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and facts["mlx"].get("metal_available") is True
        and facts["mlx"].get("matmul") == [[7.0, 10.0], [15.0, 22.0]]
        and facts["mlx"].get("gradient") == [[2.0, 4.0], [6.0, 8.0]]
        and _package_version("mlx-lm") is not None
    )
    return facts


def _probe(code: str) -> dict[str, Any]:
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            return {
                "error": "backend probe failed",
                "returncode": result.returncode,
                "stderr": result.stderr[-1000:],
            }
        return json.loads(result.stdout)
    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
