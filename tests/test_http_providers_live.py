"""Live localhost TCP/HTTP integration tests for OpenAICompatibleRoute & AnthropicRoute
inside SafeFleetRouter (including HTTP 500, 429, malformed JSON, and socket timeouts).
"""

from __future__ import annotations

from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any

from runl import (
    AnthropicRoute,
    OpenAICompatibleRoute,
    Provenance,
    RouteResponse,
    SafeFleetRouter,
    logprob_to_likelihood,
    score_to_likelihood,
)


class _FleetHTTPState:
    def __init__(self) -> None:
        self.fail_mode: str | None = None
        self.delay_s: float = 0.0
        self.calls: int = 0


def _start_mock_server(state: _FleetHTTPState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            state.calls += 1
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw_body)

            if state.delay_s > 0:
                time.sleep(state.delay_s)

            if state.fail_mode == "500":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"internal server error"}')
                return
            if state.fail_mode == "429":
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b'{"error":"rate limit exceeded"}')
                return
            if state.fail_mode == "malformed":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{not valid json")
                return

            if self.path.endswith("/chat/completions"):
                prompt = body["messages"][-1]["content"]
                resp = {
                    "id": "chatcmpl-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"openai_ok:{prompt}"},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "ok",
                                        "logprob": -0.10,
                                        "top_logprobs": [
                                            {"token": "ok", "logprob": -0.10},
                                            {"token": "no", "logprob": -3.10},
                                        ],
                                    }
                                ]
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }
            elif self.path.endswith("/messages"):
                prompt = body["messages"][-1]["content"]
                resp = {
                    "id": "msg-test",
                    "content": [{"type": "text", "text": f"anthropic_ok:{prompt}"}],
                    "usage": {"input_tokens": 25, "output_tokens": 15},
                }
            else:
                self.send_response(404)
                self.end_headers()
                return

            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def test_live_http_openai_and_anthropic_routes_with_fault_injection() -> None:
    st_oai = _FleetHTTPState()
    st_ant = _FleetHTTPState()
    srv_oai, url_oai = _start_mock_server(st_oai)
    srv_ant, url_ant = _start_mock_server(st_ant)
    try:
        oai = OpenAICompatibleRoute(
            "vllm_baseline",
            base_url=url_oai,
            model="qwen2.5-7b",
            api_key="test-key",
            input_cost_per_1k=0.001,
            output_cost_per_1k=0.002,
            request_logprobs=True,
            timeout_s=1.0,
        )
        ant = AnthropicRoute(
            "claude_challenger",
            base_url=url_ant,
            model="claude-test",
            api_key="ant-key",
            input_cost_per_1k=0.003,
            output_cost_per_1k=0.015,
            timeout_s=0.15,
        )

        # Direct health checks including logprob + confidence margin extraction
        r_oai = oai.invoke("hello")
        assert r_oai.ok is True
        assert r_oai.text == "openai_ok:hello"
        assert r_oai.logprob is not None and abs(r_oai.logprob - (-0.10)) < 1e-6
        assert r_oai.confidence is not None and abs(r_oai.confidence - 3.0) < 1e-6
        assert r_oai.cost_usd > 0

        r_ant = ant.invoke("hello")
        assert r_ant.ok is True
        assert r_ant.text == "anthropic_ok:hello"
        assert r_ant.cost_usd > 0

        def scorer(_prompt: str, resp: RouteResponse) -> Fraction:
            if resp.logprob is not None:
                return logprob_to_likelihood(resp.logprob)
            return score_to_likelihood(0.99 if resp.ok else 0.01, temperature=0.2)

        router = SafeFleetRouter(
            [oai, ant],
            baseline="vllm_baseline",
            base_prior=Fraction(50, 100),
            activation_deadzone=0.0,
            selection_mode="argmax",
            audit_rate=1.0,
            scorer=scorer,
        )

        # Run 3 healthy audited rounds -> anthropic wins higher weight
        for i in range(3):
            res = router.serve(f"q{i}", request_id=f"http-{i}", provenance=Provenance.EXTERNAL)
            assert res.response.ok is True
            assert res.audited is True
        assert router.weights["claude_challenger"] > router.weights["vllm_baseline"]

        # Inject HTTP 500, HTTP 429, malformed JSON, and socket timeout on challenger!
        for mode, delay in [("500", 0.0), ("429", 0.0), ("malformed", 0.0), (None, 0.30)]:
            st_ant.fail_mode = mode
            st_ant.delay_s = delay
            res = router.serve("fault_test", request_id=f"fault-{mode}-{delay}")
            assert res.response.ok is True
            assert res.served_by == "vllm_baseline"
            assert res.response.text == "openai_ok:fault_test"
            if res.selected_route == "claude_challenger":
                assert res.fallback_used is True

        # After faults, challenger weight must have collapsed below baseline!
        assert router.weights["vllm_baseline"] > router.weights["claude_challenger"]
        assert router.certify_with_lean(all_windows=True)["ok"] is True
    finally:
        srv_oai.shutdown()
        srv_ant.shutdown()
