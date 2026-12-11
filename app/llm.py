"""Local LLM access through Ollama's HTTP API."""

import contextlib
import http.client
import json
import logging
import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from urllib.parse import urlsplit

import httpx

log = logging.getLogger(__name__)


class LLMError(Exception):
    """The LLM could not produce an answer. The message is shown to the user."""


class LLMUnavailable(LLMError):
    """Ollama can't be reached at all (as opposed to failing on a particular request)."""


class LLMCancelled(LLMError):
    """The request was cancelled by the caller (see ``Cancellable``)."""


class LLMGate:
    """Gives interactive questions priority on the (single) GPU.

    Background jobs wait until no question is running, and registered interrupt hooks fire the moment a question
    starts, so an in-flight background request is cancelled instead of making the question queue behind it.
    """

    def __init__(self):
        self._active = 0
        self._cond = threading.Condition()
        self._interrupt_hooks: list[Callable[[], None]] = []

    def on_foreground(self, hook: Callable[[], None]) -> None:
        self._interrupt_hooks.append(hook)

    @contextmanager
    def foreground(self):
        with self._cond:
            self._active += 1
        for hook in self._interrupt_hooks:
            hook()
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify_all()

    @property
    def busy(self) -> bool:
        return self._active > 0

    def wait_idle(self, timeout: float = 600) -> None:
        with self._cond:
            self._cond.wait_for(lambda: self._active == 0, timeout=timeout)


class Cancellable:
    """Handle to abort a streaming request from another thread.

    Dropping the connection is the only way to stop Ollama mid-request: it sends no response headers until the
    prompt is fully processed, so for that (potentially long) phase the reading thread is blocked in ``recv``.
    Shutting the socket down is what reliably unblocks it; merely closing an HTTP client does not.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self.cancelled = False

    def attach(self, sock: socket.socket) -> None:
        with self._lock:
            self._sock = sock
            if self.cancelled:
                self._shutdown()

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            self._shutdown()

    def _shutdown(self) -> None:
        if self._sock:
            with contextlib.suppress(OSError):  # already closed
                self._sock.shutdown(socket.SHUT_RDWR)


class OllamaLLM:
    def __init__(
        self,
        url: str,
        model: str,
        num_ctx: int,
        max_answer_tokens: int,
        timeout_s: float,
    ):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.model = model
        self.num_ctx = num_ctx
        self.max_answer_tokens = max_answer_tokens

    def stream_chat(self, messages: list[dict[str, str]], cancel: Cancellable | None = None) -> Iterator[str]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": 0,  # deterministic: same question + sources → same answer
                "seed": 42,
                # Ollama silently truncates prompts beyond num_ctx, which would drop sources; set it explicitly
                "num_ctx": self.num_ctx,
                "num_predict": self.max_answer_tokens,
            },
        }
        if cancel and cancel.cancelled:
            raise LLMCancelled("cancelled")
        parts = urlsplit(self.url)
        conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), timeout=self.timeout_s)
        try:
            try:
                conn.connect()
            except (ConnectionError, socket.gaierror, TimeoutError) as e:
                raise LLMUnavailable(f"Cannot reach Ollama at {self.url}. Start it with: systemctl start ollama") from e
            if cancel:
                cancel.attach(conn.sock)
            body = json.dumps(payload).encode()
            conn.request("POST", "/api/chat", body=body, headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise LLMError(self._error_message(response.status, response.read()))
            finished = False
            for line in response:
                if not line.strip():
                    continue
                part = json.loads(line)
                if part.get("error"):
                    raise LLMError(f"Ollama error: {part['error']}")
                if content := part.get("message", {}).get("content"):
                    yield content
                finished = finished or bool(part.get("done"))
            if not finished:  # the stream ended without Ollama's final message: never pass on a truncated answer
                if cancel and cancel.cancelled:
                    raise LLMCancelled("cancelled")
                raise LLMError("Lost connection to Ollama before the answer was complete.")
        except LLMError:
            raise
        except TimeoutError as e:
            raise LLMError("The local model took too long to respond.") from e
        except (OSError, http.client.HTTPException, ValueError) as e:
            if cancel and cancel.cancelled:
                raise LLMCancelled("cancelled") from e
            raise LLMError(f"Lost connection to Ollama: {e}") from e
        finally:
            conn.close()

    def _error_message(self, status: int, body: bytes) -> str:
        if status == 404:
            return f"Model '{self.model}' is not installed. Run: ollama pull {self.model}"
        try:
            detail = json.loads(body).get("error", "")
        except ValueError:
            detail = body.decode(errors="replace")[:200]
        return f"Ollama error ({status}): {detail}"

    def status(self) -> dict:
        try:
            r = httpx.get(f"{self.url}/api/tags", timeout=3)
            r.raise_for_status()
            installed = {m["name"] for m in r.json().get("models", [])}
        except Exception as e:
            log.debug("Ollama status check failed: %s", e)
            return {"reachable": False, "model": self.model, "model_available": False}
        available = self.model in installed or f"{self.model}:latest" in installed
        return {"reachable": True, "model": self.model, "model_available": available}
