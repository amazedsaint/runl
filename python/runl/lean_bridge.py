"""Bridge invoking the compiled Lean 4 `runl-verify` executable.

Uses thread-safe chunked big-integer JSON serialization/parsing so exact-rational
traces with >4,300-digit numerators or denominators work cleanly without mutating
process-global `sys.set_int_max_str_digits`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

DEFAULT_LEAN_BIN = (
    Path(__file__).resolve().parents[2] / "lean" / ".lake" / "build" / "bin" / "runl-verify"
)

_CHUNK_DIGITS = 9
_CHUNK_BASE = 10**_CHUNK_DIGITS


class LeanVerificationError(RuntimeError):
    """Raised when `runl-verify` fails to execute or rejects a trace when `raise_on_fail=True`."""


def _parse_big_int(s: str) -> int:
    """Thread-safe exact decimal integer parser bypassing Python's 4300-digit str->int cap."""
    if len(s) <= 4000:
        return int(s)
    neg = s.startswith("-")
    digits = s[1:] if neg else s
    if not digits.isdigit():
        raise ValueError(f"Invalid integer literal: {s[:32]!r}")
    acc = 0
    pos = 0
    rem = len(digits) % _CHUNK_DIGITS
    if rem:
        acc = int(digits[:rem])
        pos = rem
    while pos < len(digits):
        acc = acc * _CHUNK_BASE + int(digits[pos : pos + _CHUNK_DIGITS])
        pos += _CHUNK_DIGITS
    return -acc if neg else acc


def _format_big_int(n: int) -> str:
    """Thread-safe exact decimal integer formatter bypassing Python's 4300-digit int->str cap."""
    if n.bit_length() < 12_000:  # < ~3,600 decimal digits
        return str(n)
    neg = n < 0
    x = -n if neg else n
    # Divide-and-conquer formatting for O(M(N) log N) speed on huge rationals
    chunks: list[str] = []
    # Use larger chunk power 10^1800 to keep divmod count tiny
    big_digits = 1800
    big_base = 10**big_digits
    while x >= big_base:
        x, r = divmod(x, big_base)
        chunks.append(str(r).zfill(big_digits))
    chunks.append(str(x))
    chunks.reverse()
    out = "".join(chunks)
    return ("-" + out) if neg else out


def _dump_json_bigint(obj: Any) -> str:
    """Serialize JSON with ``allow_nan=False`` and arbitrary-precision integers."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return _format_big_int(obj)
    if isinstance(obj, float):
        return json.dumps(obj, allow_nan=False)
    if isinstance(obj, str):
        return json.dumps(obj, allow_nan=False)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_dump_json_bigint(x) for x in obj) + "]"
    if isinstance(obj, dict):
        items = []
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object keys must be str, got {type(k).__name__}")
            items.append(f"{json.dumps(k, allow_nan=False)}:{_dump_json_bigint(v)}")
        return "{" + ",".join(items) + "}"
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def verify_with_lean(
    payload: dict[str, Any],
    binary_path: Path | str | None = None,
    timeout_seconds: float = 30.0,
    raise_on_fail: bool = False,
) -> dict[str, Any]:
    """Send canonical exact-rational JSON payload to the compiled Lean 4 verifier binary.

    - Set `RUNL_VERIFY_BIN` env var or pass `binary_path` for non-editable installs.
    - Rejects non-finite JSON floats (`allow_nan=False`).
    - Thread-safe on >4,300-digit exact rationals without touching global interpreter state.
    - When `raise_on_fail=True`, raises `LeanVerificationError` if `verdict["ok"]` is `False`.
    """
    if binary_path is not None:
        if isinstance(binary_path, str) and not binary_path.strip():
            raise ValueError("binary_path must be a non-empty path")
        exe = Path(binary_path)
    else:
        env_bin = os.environ.get("RUNL_VERIFY_BIN")
        exe = Path(env_bin) if env_bin else DEFAULT_LEAN_BIN

    if not exe.exists() or not exe.is_file():
        raise FileNotFoundError(
            f"Lean verifier binary not found at {exe}. Run `cd lean && lake build` "
            "or set RUNL_VERIFY_BIN."
        )

    encoded = _dump_json_bigint(payload)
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
    try:
        verdict = json.loads(proc.stdout, parse_int=_parse_big_int)
    except (json.JSONDecodeError, ValueError) as exc:
        raise LeanVerificationError(f"Malformed JSON from runl-verify: {exc}") from exc
    if not isinstance(verdict, dict):
        raise LeanVerificationError(
            f"Expected JSON object from runl-verify, got {type(verdict).__name__}"
        )
    if raise_on_fail and not verdict.get("ok", False):
        raise LeanVerificationError(
            f"runl-verify rejected payload: {verdict.get('reason', verdict)}"
        )
    return verdict
