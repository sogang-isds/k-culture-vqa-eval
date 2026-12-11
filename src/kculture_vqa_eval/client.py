"""Minimal client for any OpenAI-compatible chat completions endpoint.

Works with `vllm serve`, OpenAI, and other compatible servers. No SDK dependency.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


class BackendError(RuntimeError):
    """The server failed (network/HTTP). Not a model answer; never scored."""


class ChatClient:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 32,
        max_tokens_field: str = "max_tokens",
        extra_body: dict | None = None,
        timeout: float = 300,
        retries: int = 3,
        server_wait: float = 120,
    ):
        """`server_wait`: how long to keep retrying while the server is unreachable
        (e.g. restarting) before giving up. `retries`: attempts for 5xx/429 responses."""
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_tokens_field = max_tokens_field
        self.extra_body = extra_body or {}
        self.timeout = timeout
        self.retries = retries
        self.server_wait = server_wait

    def _payload(self, prompt: str, image: Path | None) -> dict:
        content: list[dict] = []
        if image is not None:
            mime = mimetypes.guess_type(image.name)[0] or "image/png"
            b64 = base64.b64encode(image.read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        content.append({"type": "text", "text": prompt})
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], self.max_tokens_field: self.max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body.update(self.extra_body)
        return body

    def complete(self, prompt: str, image: Path | None = None) -> str:
        data = json.dumps(self._payload(prompt, image)).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        start = time.monotonic()
        server_errors = 0
        delay = 1.0
        while True:
            try:
                req = urllib.request.Request(self.url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                return out["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                # 4xx (bad model name, bad request, auth) will not fix itself: fail now.
                if e.code != 429 and e.code < 500:
                    raise BackendError(f"{self.url}: HTTP {e.code}: {detail}") from e
                server_errors += 1
                if server_errors >= self.retries:
                    raise BackendError(f"{self.url}: HTTP {e.code} after {server_errors} tries: {detail}") from e
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                # Unreachable (refused, reset, timeout): the server may be starting or restarting.
                if time.monotonic() - start >= self.server_wait:
                    raise BackendError(f"{self.url}: unreachable for {self.server_wait:.0f}s: {e}") from e
            except (KeyError, IndexError, json.JSONDecodeError) as e:
                raise BackendError(f"{self.url}: unexpected response: {e!r}") from e
            time.sleep(delay)
            delay = min(delay * 2, 10.0)
