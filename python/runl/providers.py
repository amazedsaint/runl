"""Plug-and-play LLM provider adapters for SafeFleetRouter (zero external deps).

Supports OpenAI-compatible HTTP servers (OpenAI, vLLM, SGLang, Ollama, LiteLLM,
Together, LM Studio), Anthropic Messages API, arbitrary Python callables (RAG,
prompt templates, HuggingFace pipelines), and thread-safe chaos simulators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import math
import queue
import random
import threading
import time
from typing import Any, Callable, Mapping, Protocol
import urllib.error
import urllib.request


_HTTP_FAIL_EXCS = (
    urllib.error.HTTPError,
    urllib.error.URLError,
    http.client.HTTPException,
    TimeoutError,
    OSError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    KeyError,
    TypeError,
    ValueError,
    AttributeError,
)


@dataclass(frozen=True)
class RouteResponse:
    """Normalized response from any LLM fleet route."""

    route_name: str
    text: str = ""
    ok: bool = True
    error: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    logprob: float | None = None
    confidence: float | None = None
    fallback_used: bool = False
    actual_route: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def served_by(self) -> str:
        return self.actual_route or self.route_name


class RouteProvider(Protocol):
    """Minimal interface implemented by every route in a SafeFleetRouter."""

    name: str

    def invoke(self, prompt: str, **kwargs: Any) -> RouteResponse: ...


class CallableRoute:
    """Wrap any Python callable as a named LLM fleet route.

    Exceptions are caught and surfaced as fail-closed ``RouteResponse(ok=False)``.
    """

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        cost_per_call_usd: float = 0.0,
    ) -> None:
        if not name:
            raise ValueError("Route name must be non-empty")
        self.name = name
        self._fn = fn
        self._cost_per_call_usd = float(cost_per_call_usd)

    def invoke(self, prompt: str, **kwargs: Any) -> RouteResponse:
        t0 = time.perf_counter()
        try:
            res = self._fn(prompt, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(res, RouteResponse):
                return RouteResponse(
                    route_name=self.name,
                    text=res.text,
                    ok=res.ok,
                    error=res.error,
                    latency_ms=res.latency_ms if res.latency_ms > 0 else elapsed_ms,
                    cost_usd=res.cost_usd,
                    logprob=res.logprob,
                    confidence=res.confidence,
                    fallback_used=res.fallback_used,
                    actual_route=res.actual_route or self.name,
                    metadata=dict(res.metadata),
                )
            if isinstance(res, dict):
                return RouteResponse(
                    route_name=self.name,
                    text="" if res.get("text") is None else str(res.get("text")),
                    ok=bool(res.get("ok", True)),
                    error=res.get("error"),
                    latency_ms=float(res.get("latency_ms", elapsed_ms)),
                    cost_usd=float(res.get("cost_usd", self._cost_per_call_usd)),
                    logprob=res.get("logprob"),
                    confidence=res.get("confidence"),
                    actual_route=self.name,
                    metadata=dict(res.get("metadata", {})),
                )
            return RouteResponse(
                route_name=self.name,
                text="" if res is None else str(res),
                ok=True,
                latency_ms=elapsed_ms,
                cost_usd=self._cost_per_call_usd,
                actual_route=self.name,
            )
        except Exception as exc:  # fail closed
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RouteResponse(
                route_name=self.name,
                text="",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=elapsed_ms,
                cost_usd=0.0,
                actual_route=self.name,
            )


class TimeoutProtectedRoute:
    """Wrap any ``RouteProvider`` with a strict wall-clock deadline using bounded daemon threads.

    Rejects non-finite/bool timeouts and bounds concurrent in-flight workers via a
    semaphore so hung providers cannot leak unbounded threads or block process exit.
    """

    def __init__(
        self,
        inner: RouteProvider,
        *,
        timeout_s: float = 10.0,
        max_in_flight: int = 64,
    ) -> None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError(f"timeout_s must be a finite float > 0, got {type(timeout_s).__name__}")
        ts = float(timeout_s)
        if not math.isfinite(ts) or ts <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        if isinstance(max_in_flight, bool) or not isinstance(max_in_flight, int) or max_in_flight < 1:
            raise ValueError(f"max_in_flight must be int >= 1, got {max_in_flight!r}")
        self.inner = inner
        self.name = inner.name
        self.timeout_s = ts
        self._sem = threading.BoundedSemaphore(max_in_flight)

    def invoke(self, prompt: str, **kwargs: Any) -> RouteResponse:
        t0 = time.perf_counter()
        if not self._sem.acquire(blocking=False):
            return RouteResponse(
                route_name=self.name,
                text="",
                ok=False,
                error="OverloadedError: max_in_flight timeout workers saturated",
                latency_ms=0.0,
                cost_usd=0.0,
                actual_route=self.name,
            )

        out_q: queue.SimpleQueue[tuple[bool, Any]] = queue.SimpleQueue()

        def _runner() -> None:
            try:
                out_q.put((True, self.inner.invoke(prompt, **kwargs)))
            except Exception as exc:
                out_q.put((False, exc))
            finally:
                self._sem.release()

        worker = threading.Thread(target=_runner, daemon=True)
        worker.start()
        try:
            ok_flag, payload = out_q.get(timeout=self.timeout_s)
            if ok_flag:
                return payload
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RouteResponse(
                route_name=self.name,
                text="",
                ok=False,
                error=f"{type(payload).__name__}: {payload}",
                latency_ms=elapsed_ms,
                cost_usd=0.0,
                actual_route=self.name,
            )
        except queue.Empty:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RouteResponse(
                route_name=self.name,
                text="",
                ok=False,
                error=f"TimeoutError: exceeded {self.timeout_s:.3f}s deadline",
                latency_ms=elapsed_ms,
                cost_usd=0.0,
                actual_route=self.name,
            )


class OpenAICompatibleRoute:
    """Zero-dependency HTTP adapter for OpenAI, vLLM, SGLang, Ollama, or LiteLLM."""

    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        system_prompt: str | None = None,
        timeout_s: float = 30.0,
        temperature: float = 0.0,
        max_tokens: int = 256,
        input_cost_per_1k: float = 0.0,
        output_cost_per_1k: float = 0.0,
        extra_headers: Mapping[str, str] | None = None,
        request_logprobs: bool = False,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.input_cost_per_1k = float(input_cost_per_1k)
        self.output_cost_per_1k = float(output_cost_per_1k)
        self.extra_headers = dict(extra_headers or {})
        self.request_logprobs = bool(request_logprobs)

    def invoke(self, prompt: str, **kwargs: Any) -> RouteResponse:
        t0 = time.perf_counter()
        messages: list[dict[str, str]] = []
        sys_prompt = kwargs.get("system_prompt", self.system_prompt)
        if sys_prompt:
            messages.append({"role": "system", "content": str(sys_prompt)})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if kwargs.get("logprobs", self.request_logprobs):
            body["logprobs"] = True
            body["top_logprobs"] = 2

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Response JSON must be an object")
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                return RouteResponse(
                    route_name=self.name,
                    ok=False,
                    error="MalformedResponse: missing choices",
                    latency_ms=elapsed_ms,
                    actual_route=self.name,
                )
            choice0 = choices[0]
            msg = choice0.get("message")
            if not isinstance(msg, dict):
                msg = {}
            raw_content = msg.get("content")
            text = "" if raw_content is None else str(raw_content)

            # Extract finite mean token logprob and non-negative top-2 margin if provided
            mean_lp: float | None = None
            min_margin: float | None = None
            lp_block = choice0.get("logprobs")
            if isinstance(lp_block, dict) and isinstance(lp_block.get("content"), list):
                lps: list[float] = []
                margins: list[float] = []
                for tok in lp_block["content"]:
                    if not isinstance(tok, dict):
                        continue
                    lp_val = tok.get("logprob")
                    if isinstance(lp_val, (int, float)) and not isinstance(lp_val, bool):
                        f_lp = float(lp_val)
                        if math.isfinite(f_lp) and f_lp <= 0.0:
                            lps.append(f_lp)
                    top = tok.get("top_logprobs")
                    if isinstance(top, list) and len(top) >= 2:
                        top_vals: list[float] = []
                        for item in top:
                            if isinstance(item, dict):
                                v = item.get("logprob")
                                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                                    top_vals.append(float(v))
                        if len(top_vals) >= 2:
                            top_vals.sort(reverse=True)
                            margins.append(max(0.0, top_vals[0] - top_vals[1]))
                if lps:
                    mean_lp = sum(lps) / len(lps)
                if margins:
                    min_margin = min(margins)

            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            ptok = int(usage.get("prompt_tokens", 0) or 0)
            ctok = int(usage.get("completion_tokens", 0) or 0)
            cost = max(0.0, (ptok / 1000.0) * self.input_cost_per_1k + (ctok / 1000.0) * self.output_cost_per_1k)

            return RouteResponse(
                route_name=self.name,
                text=text,
                ok=True,
                latency_ms=elapsed_ms,
                cost_usd=cost,
                logprob=mean_lp,
                confidence=min_margin,
                actual_route=self.name,
                metadata={"model": self.model, "usage": usage},
            )
        except _HTTP_FAIL_EXCS as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RouteResponse(
                route_name=self.name,
                text="",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=elapsed_ms,
                cost_usd=0.0,
                actual_route=self.name,
            )


class AnthropicRoute:
    """Zero-dependency HTTP adapter for Anthropic Messages API (``/v1/messages``)."""

    def __init__(
        self,
        name: str,
        *,
        base_url: str = "https://api.anthropic.com/v1",
        model: str,
        api_key: str,
        anthropic_version: str = "2023-06-01",
        system_prompt: str | None = None,
        timeout_s: float = 30.0,
        max_tokens: int = 256,
        input_cost_per_1k: float = 0.0,
        output_cost_per_1k: float = 0.0,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.anthropic_version = anthropic_version
        self.system_prompt = system_prompt
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.input_cost_per_1k = float(input_cost_per_1k)
        self.output_cost_per_1k = float(output_cost_per_1k)

    def invoke(self, prompt: str, **kwargs: Any) -> RouteResponse:
        t0 = time.perf_counter()
        body: dict[str, Any] = {
            "model": kwargs.get("model", self.model),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "messages": [{"role": "user", "content": prompt}],
        }
        sys_prompt = kwargs.get("system_prompt", self.system_prompt)
        if sys_prompt:
            body["system"] = str(sys_prompt)

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
        }
        url = f"{self.base_url}/messages"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Response JSON must be an object")
            content = data.get("content")
            if not isinstance(content, list) or not content:
                return RouteResponse(
                    route_name=self.name,
                    ok=False,
                    error="MalformedResponse: empty content",
                    latency_ms=elapsed_ms,
                    actual_route=self.name,
                )
            text = "".join(
                "" if block.get("text") is None else str(block.get("text"))
                for block in content
                if isinstance(block, dict) and block.get("type", "text") == "text"
            )
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            itok = int(usage.get("input_tokens", 0) or 0)
            otok = int(usage.get("output_tokens", 0) or 0)
            cost = max(0.0, (itok / 1000.0) * self.input_cost_per_1k + (otok / 1000.0) * self.output_cost_per_1k)
            return RouteResponse(
                route_name=self.name,
                text=text,
                ok=True,
                latency_ms=elapsed_ms,
                cost_usd=cost,
                actual_route=self.name,
                metadata={"model": self.model, "usage": usage},
            )
        except _HTTP_FAIL_EXCS as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RouteResponse(
                route_name=self.name,
                text="",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=elapsed_ms,
                cost_usd=0.0,
                actual_route=self.name,
            )


class SimulatedRoute:
    """Thread-safe deterministic chaos-testable route simulator for CI and stress testing."""

    def __init__(
        self,
        name: str,
        *,
        base_quality: float = 0.85,
        latency_ms: float = 20.0,
        cost_usd: float = 0.001,
        crash_rate: float = 0.0,
        poison_after: int | None = None,
        poisoned_quality: float = 0.01,
        schema_break_rate: float = 0.0,
        confidence: float = 1.0,
        seed: int = 0,
        quality_fn: Callable[[int, str], float] | None = None,
    ) -> None:
        self.name = name
        self.base_quality = float(base_quality)
        self.latency_ms = float(latency_ms)
        self.cost_usd = float(cost_usd)
        self.crash_rate = float(crash_rate)
        self.poison_after = poison_after
        self.poisoned_quality = float(poisoned_quality)
        self.schema_break_rate = float(schema_break_rate)
        self.confidence = float(confidence)
        self._lock = threading.Lock()
        self._rng = random.Random(seed)
        self._quality_fn = quality_fn
        self.call_count = 0

    def invoke(self, prompt: str, **kwargs: Any) -> RouteResponse:
        with self._lock:
            idx = self.call_count
            self.call_count += 1
            crash_draw = self._rng.random() if self.crash_rate > 0.0 else 1.0
            schema_draw = self._rng.random() if self.schema_break_rate > 0.0 else 1.0

        if self.crash_rate > 0.0 and crash_draw < self.crash_rate:
            return RouteResponse(
                route_name=self.name,
                ok=False,
                error="SimulatedCrash: HTTP 503",
                latency_ms=self.latency_ms,
                cost_usd=0.0,
                actual_route=self.name,
            )
        if self._quality_fn is not None:
            q = self._quality_fn(idx, prompt)
        elif self.poison_after is not None and idx >= self.poison_after:
            q = self.poisoned_quality
        else:
            q = self.base_quality
        q = min(max(float(q), 0.0), 1.0)
        broken_schema = self.schema_break_rate > 0.0 and schema_draw < self.schema_break_rate
        text = (
            "{BROKEN_JSON"
            if broken_schema
            else json.dumps({"route": self.name, "answer": prompt[:32], "q": round(q, 4)})
        )
        return RouteResponse(
            route_name=self.name,
            text=text,
            ok=True,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
            confidence=self.confidence,
            actual_route=self.name,
            metadata={"sim_quality": q, "call_idx": idx, "schema_broken": broken_schema},
        )
