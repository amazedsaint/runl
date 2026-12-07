"""Bridge invoking the compiled Lean 4 `runl-verify` executable."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_LEAN_BIN = (
    Path(__file__).resolve().parents[2] / "lean" / ".lake" / "build" / "bin" / "runl-verify"
)


class LeanVerificationError(RuntimeError):
    """Raised when `runl-verify` fails to execute or rejects a trace when `raise_on_fail=True`."""


def verify_with_lean(
    payload: dict[str, Any],
    binary_path: Path | None = None,
    timeout_seconds: float = 30.0,
    raise_on_fail: bool = False,
) -> dict[str, Any]:
    """Send canonical exact-rational JSON payload to the compiled Lean 4 verifier binary.

    - Set `RUNL_VERIFY_BIN` env var or pass `binary_path` for non-editable installs.
    - Rejects non-finite JSON floats (`allow_nan=False`).
    - When `raise_on_fail=True`, raises `LeanVerificationError` if `verdict["ok"]` is `False`.
    """
    env_bin = os.environ.get("RUNL_VERIFY_BIN")
    exe = Path(binary_path) if binary_path is not None else (Path(env_bin) if env_bin else DEFAULT_LEAN_BIN)
    if not exe.exists():
        raise FileNotFoundError(
            f"Lean verifier binary not found at {exe}. Run `cd lean && lake build` "
            "or set RUNL_VERIFY_BIN."
        )
    encoded = json.dumps(payload, allow_nan=False)
    proc = subprocess.run(
        [str(exe)],
        input=encoded,
        text=True,
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0:
        raise LeanVerificationError(
            f"runl-verify exited {proc.returncode}: {proc.stdout.strip()} {proc.stderr.strip()}"
        )
    verdict: dict[str, Any] = json.loads(proc.stdout)
    if raise_on_fail and not verdict.get("ok", False):
        raise LeanVerificationError(
            f"runl-verify rejected payload: {verdict.get('reason', verdict)}"
        )
    return verdict
