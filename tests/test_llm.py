"""OllamaLLM against a real local HTTP server that imitates Ollama's streaming API."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.llm import Cancellable, LLMCancelled, LLMError, LLMGate, LLMUnavailable, OllamaLLM


class FakeOllama:
    def __init__(self):
        self.behaviour = "ok"
        self.received = {}
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                server.received = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if server.behaviour == "missing":
                    return self._send(404, b'{"error": "model not found"}')
                if server.behaviour == "slow_prefill":  # like Ollama: no headers until the prompt is processed
                    time.sleep(5)
                lines = [{"message": {"content": "Hello"}}, {"message": {"content": " world"}}]
                if server.behaviour == "error":
                    lines.append({"error": "out of memory"})
                elif server.behaviour != "truncated":
                    lines.append({"done": True})
                self._send(200, b"".join(json.dumps(x).encode() + b"\n" for x in lines))

            def _send(self, code, body):
                try:
                    self.send_response(code)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass  # client went away (cancellation test)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def ollama():
    server = FakeOllama()
    yield server
    server.httpd.shutdown()


def llm(url):
    return OllamaLLM(url, "qwen2.5:3b", 8192, 100, 10)


def test_streams_tokens_and_sends_options(ollama):
    assert "".join(llm(ollama.url).stream_chat([{"role": "user", "content": "hi"}])) == "Hello world"
    opts = ollama.received["options"]
    assert opts["num_ctx"] == 8192 and opts["temperature"] == 0 and ollama.received["stream"] is True


@pytest.mark.parametrize(
    "behaviour,match",
    [
        ("missing", "ollama pull qwen2.5:3b"),
        ("error", "out of memory"),
        ("truncated", "before the answer was complete"),
    ],
)
def test_errors(ollama, behaviour, match):
    ollama.behaviour = behaviour
    with pytest.raises(LLMError, match=match):
        list(llm(ollama.url).stream_chat([]))


def test_unreachable():
    with pytest.raises(LLMUnavailable, match="Cannot reach Ollama"):
        list(llm("http://127.0.0.1:9").stream_chat([]))


def test_cancel_interrupts_request_blocked_before_headers(ollama):
    """The case that matters: Ollama is still processing the prompt and has sent nothing yet."""
    ollama.behaviour = "slow_prefill"
    cancel = Cancellable()
    result = {}

    def run():
        start = time.monotonic()
        try:
            list(llm(ollama.url).stream_chat([], cancel=cancel))
        except LLMCancelled:
            result["cancelled_after"] = time.monotonic() - start

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.5)
    cancel.cancel()
    t.join(4)
    assert result["cancelled_after"] < 1.5  # not the 5 s the server would take


def test_cancel_before_start():
    cancel = Cancellable()
    cancel.cancel()
    with pytest.raises(LLMCancelled):
        list(llm("http://127.0.0.1:9").stream_chat([], cancel=cancel))


def test_gate_fires_interrupt_hooks():
    gate = LLMGate()
    fired = []
    gate.on_foreground(lambda: fired.append(gate.busy))
    with gate.foreground():
        assert gate.busy
    assert fired == [True] and not gate.busy
