"""Bridge invoking the compiled Lean 4 `runtime-learn-verify` executable."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_LEAN_BIN = (
    Path(__file__).resolve().parents[2] / "lean" / ".lake" / "build" / "bin" / "runtime-learn-verify"
)


class LeanVerificationError(RuntimeError):
    """Raised when the Lean 4 verifier binary fails or rejects a trace/receipt."""


def verify_with_lean(payload: dict[str, Any], binary_path: Path | None = None) -> dict[str, Any]:
    """Send canonical exact-rational JSON payload to the compiled Lean 4 verifier binary."""
    exe = Path(binary_path) if binary_path is not None else DEFAULT_LEAN_BIN
    if not exe.exists():
        raise FileNotFoundError(
            f"Lean verifier binary not found at {exe}. Run `cd lean && lake build` first."
        )
    proc = subprocess.run(
        [str(exe)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise LeanVerificationError(
            f"runtime-learn-verify exited {proc.returncode}: {proc.stdout.strip()} {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)
