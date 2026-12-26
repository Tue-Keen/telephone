"""Ask a language model for a reply, with nothing but the standard library."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from http.client import HTTPException
from typing import Any, Protocol
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

KEY_VARIABLE = "TELEPHONE_API_KEY"
TRIES = 4
LONGEST_WAIT = 30.0  # Seconds between two tries, whatever the server asks for


class ModelError(RuntimeError):
    """The model gave no usable reply. The message says why, in words for the person at the keyboard."""


@dataclass(frozen=True)
class Reply:
    text: str
    seconds: float | None = None
    tokens: int | None = None  # Prompt and reply together, as the server counts them


class Model(Protocol):
    """Anything that can answer. If it has `model` and `settings`, they are noted in the trace."""

    def complete(self, system: str, prompt: str) -> Reply: ...


@dataclass
class ChatModel:
    """A model behind any OpenAI-compatible server.

    LM Studio listens on http://localhost:1234/v1 and Ollama on http://localhost:11434/v1.
    """

    base_url: str
    model: str
    key: str | None = field(default=None, repr=False)  # Left out: taken from TELEPHONE_API_KEY
    timeout: float = 300
    temperature: float | None = 0  # None leaves it out, for models that refuse the setting
    extra: dict[str, Any] | None = None  # More fields for the request, such as max_tokens

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        if "@" in url.netloc or url.query:
            raise ValueError(f"Do not put a key or password in the address. Set {KEY_VARIABLE} instead.")
        if url.scheme not in ("http", "https") or not url.netloc:
            raise ValueError(f"{self.base_url!r} is not a full address, such as http://localhost:1234/v1")
        self.base_url = self.base_url.rstrip("/")
        self.key = (self.key or os.environ.get(KEY_VARIABLE, "")).strip() or None
        if self.key and not re.fullmatch(r"[!-~]+", self.key):  # http.client would print the key in its error
            raise ValueError(f"The key in {KEY_VARIABLE} holds a space or a character that no key can have.")

    @property
    def settings(self) -> dict[str, Any]:
        return {"url": self.base_url, "temperature": self.temperature, **(self.extra or {})}

    def complete(self, system: str, prompt: str) -> Reply:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        data, seconds = self._post(body | (self.extra or {}))
        try:
            choice = data["choices"][0]
            text = without_thinking(choice["message"].get("content") or "")
            tokens = (data.get("usage") or {}).get("total_tokens")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ModelError(self._hide(f"{self.base_url} sent no chat reply: {_message(data)}")) from None
        if choice.get("finish_reason") == "length":
            raise ModelError(
                f"The reply of {self.model} was cut off by the length limit. "
                "Allow more tokens, or load the model with a larger context."
            )
        if not text:
            raise ModelError(f"{self.model} sent an empty reply (or only its reasoning).")
        return Reply(text, seconds, tokens)

    def _post(self, body: dict[str, Any]) -> tuple[Any, float]:
        request = Request(f"{self.base_url}/chat/completions", json.dumps(body).encode())
        request.add_header("Content-Type", "application/json")
        if self.key:  # "Unredirected": a server that sends us elsewhere does not get to pass the key on
            request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        for attempt in range(1, TRIES + 1):
            started = time.perf_counter()
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read()), round(time.perf_counter() - started, 3)
            except HTTPError as error:
                if attempt == TRIES or not (error.code == 429 or error.code >= 500):
                    raise self._explain(error) from None
                time.sleep(_wait(error, attempt))
            except (OSError, HTTPException) as error:
                reason = getattr(error, "reason", error)
                if isinstance(reason, TimeoutError):
                    raise ModelError(f"{self.model} did not answer within {self.timeout:g} seconds.") from None
                raise ModelError(f"No answer from {self.base_url} ({reason}). Is the server running?") from None
            except ValueError:
                raise ModelError(f"{self.base_url} did not answer in JSON. Is the address right?") from None
        raise AssertionError("unreachable")

    def _explain(self, error: HTTPError) -> ModelError:
        try:
            raw = error.read().decode("utf-8", "replace")
        except (OSError, HTTPException):
            raw = ""
        try:
            said = _message(json.loads(raw))
        except ValueError:
            said = raw[:300].strip()
        if error.code in (400, 404) and re.search(r"model.*(not.?found|not exist)|model_not_found", raw, re.I | re.S):
            text = f"The server does not have the model {self.model!r}. {self.base_url}/models lists what it has."
        elif error.code == 404:
            text = f"Nothing answers at {self.base_url}/chat/completions. The address usually ends in /v1."
        elif error.code in (401, 403):
            text = f"The server refused access (HTTP {error.code}). Is {KEY_VARIABLE} set to the right key?"
        else:
            text = f"The server answered with HTTP {error.code}."
        return ModelError(self._hide(f"{text} It said: {said}" if said else text))

    def _hide(self, text: str) -> str:
        """Some servers repeat the key in their error."""
        return text.replace(self.key, "[key]") if self.key else text


class Script:
    """A stand-in for a model: it gives the replies it was handed, in order, and remembers what it was asked."""

    model = "script (no model)"

    def __init__(self, replies: Iterable[str]) -> None:
        self._replies = iter(replies)
        self.asked: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str) -> Reply:
        self.asked.append((system, prompt))
        try:
            return Reply(next(self._replies))
        except StopIteration:
            raise ModelError("The script has no more replies.") from None


def without_thinking(text: str) -> str:
    """Drop reasoning that a model wrote into its reply. The opening or the closing tag may be missing."""
    text = re.sub(r"<think(ing)?>.*?</think(ing)?>", "", text, flags=re.I | re.S)
    text = re.sub(r"^.*</think(ing)?>", "", text, flags=re.I | re.S)
    return re.sub(r"^\s*<think(ing)?>.*", "", text, flags=re.I | re.S).strip()


def _message(data: Any) -> str:
    """The error text in a server's reply, wherever this server puts it."""
    error = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(error, dict):
        error = error.get("message", error)
    return str(error)[:300]


def _wait(error: HTTPError, attempt: int) -> float:
    asked = error.headers.get("Retry-After", "")
    return min(float(asked) if asked.isdecimal() else 2.0 ** (attempt - 1), LONGEST_WAIT)
