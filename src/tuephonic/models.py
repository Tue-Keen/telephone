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
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen

KEY_VARIABLE = "TUEPHONIC_API_KEY"
TRIES = 4
LONGEST_WAIT = 30.0  # Seconds between two tries, whatever the server asks for
LONGEST_QUOTE = 300  # Characters of a server's error that are shown
SHORTEST_SECRET = 8  # A shorter "key" is a dummy such as "none". Hiding it in replies would garble their facts.
SECRET_NAME = re.compile(
    r"key|token$|(access|refresh|session)[-_]?token|secret|passw|pwd|credential|auth(?!ors?$)|bearer|cookie|header",
    re.IGNORECASE,
)
ORDINARY_PATH = re.compile(
    r"v\d+(alpha|beta)?\d*|api|openai|openapi|inference|compatible-mode|compat|engines|llm|paas|proxy|serving-endpoints"
)  # Any other part of a path may be a key, so it is not shown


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

    base_url: str = field(repr=False)
    model: str
    key: str | None = field(default=None, repr=False)  # Left out: taken from TUEPHONIC_API_KEY
    timeout: float = 1800  # Seconds for one reply. A large model on a home PC can need many minutes.
    temperature: float | None = 0  # None leaves it out, for models that refuse the setting
    extra: dict[str, Any] | None = field(default=None, repr=False)  # More fields for the request, such as max_tokens

    def __post_init__(self) -> None:
        self.base_url = self.base_url.strip().rstrip("/")
        self._address, hidden = _split_address(self.base_url)
        if holds_secret_name(self.extra):
            raise ValueError(f"Settings are saved with the run, so put no key there, but in {KEY_VARIABLE}.")
        self.key = (self.key or os.environ.get(KEY_VARIABLE, "")).strip() or None
        if self.key and not re.fullmatch(r"[!-~]+", self.key):  # http.client would print the key in its error
            raise ValueError(f"The key in {KEY_VARIABLE} holds a space or a character that no key can have.")
        secrets = [self.key, *hidden] if self.key else hidden
        # As it is, and as it looks inside JSON or an address. The longest first, as one may hold another.
        forms = {form for s in secrets for form in (s, json.dumps(s)[1:-1], quote(s, safe=""), unquote(s))}
        self._secrets = sorted(forms, key=len, reverse=True)

    @property
    def settings(self) -> dict[str, Any]:
        """What is saved in the trace."""
        return {"url": self._address, "temperature": self.temperature, **self._hide_inside(self.extra or {})}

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
            raise self._error(f"{self._address} sent no chat reply: {self._quote(_message(data))}") from None
        if choice.get("finish_reason") == "length":
            raise self._error(
                f"The reply of {self.model} was cut off by the length limit. "
                "Allow more tokens, or load the model with a larger context."
            )
        if not text:
            raise self._error(f"{self.model} sent an empty reply (or only its reasoning).")
        text = re.sub("[\ud800-\udfff]", "\ufffd", text)  # Half an emoji, which some servers refuse in a prompt
        if self.key and len(self.key) >= SHORTEST_SECRET:  # Not parts of the address: "delivery" may be a fact
            text = text.replace(self.key, "[key]")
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
                    raise self._error(
                        f"{self.model} did not answer within {self.timeout:g} seconds. Allow more with --timeout."
                    ) from None
                raise self._error(f"No answer from {self._address} ({reason}). Is the server running?") from None
            except ValueError:
                raise self._error(f"{self._address} did not answer in JSON. Is the address right?") from None
        raise AssertionError("unreachable")

    def _explain(self, error: HTTPError) -> ModelError:
        try:
            raw = error.read().decode("utf-8", "replace")
        except (OSError, HTTPException):
            raw = ""
        try:
            said = _message(json.loads(raw))
        except ValueError:
            said = raw.strip()
        if error.code in (400, 404) and re.search(r"model.*(not.?found|not exist)|model_not_found", raw, re.I | re.S):
            text = f"The server does not have the model {self.model!r}. {self._address}/models lists what it has."
        elif error.code == 404:
            text = f"Nothing answers at {self._address}/chat/completions. The address usually ends in /v1."
        elif error.code in (401, 403):
            text = f"The server refused access (HTTP {error.code}). Is {KEY_VARIABLE} set to the right key?"
        else:
            text = f"The server answered with HTTP {error.code}."
        return self._error(f"{text} It said: {self._quote(said)}" if said else text)

    def _error(self, text: str) -> ModelError:
        return ModelError(self._hide(text))

    def _quote(self, text: str) -> str:
        """Hide first and cut then, or a key across the cut would be shown in part."""
        return self._hide(text)[:LONGEST_QUOTE]

    def _hide(self, text: str) -> str:
        """Servers may repeat the key in an error, or the part of the address that may be one."""
        for secret in self._secrets:
            text = text.replace(secret, "[key]")
        return text

    def _hide_inside(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {name: self._hide_inside(item) for name, item in value.items()}
        if isinstance(value, list | tuple):
            return [self._hide_inside(item) for item in value]
        return self._hide(value) if isinstance(value, str) else value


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


def holds_secret_name(value: Any) -> bool:
    """Whether settings have a name, at any depth, under which people put a key."""
    if isinstance(value, dict):
        return any(SECRET_NAME.search(str(name)) or holds_secret_name(item) for name, item in value.items())
    return isinstance(value, list | tuple) and any(holds_secret_name(item) for item in value)


def _split_address(address: str) -> tuple[str, list[str]]:
    """The address as it may be shown, and the parts of its path that may not. No error repeats the address."""
    try:
        url = urlsplit(address)
        usable = url.scheme in ("http", "https") and re.fullmatch(r"[\w.:-]+", url.hostname or "", re.ASCII)
        _ = url.port  # Fails if it is no number, as in http://name:password
    except ValueError:
        usable = False
    if "@" in address or "?" in address or "#" in address:
        raise ValueError(f"Do not put a key or password in the address. Set {KEY_VARIABLE} instead.")
    if not usable or not re.fullmatch(r"[!-~]+", address):
        raise ValueError("This is not a full address. Write it like http://localhost:1234/v1")
    parts = [part for part in url.path.split("/") if part]
    hidden = [part for part in parts if not ORDINARY_PATH.fullmatch(part)]
    shown = ["[key]" if part in hidden else part for part in parts]
    return "/".join([f"{url.scheme}://{url.netloc}", *shown]), hidden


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
    return str(error)


def _wait(error: HTTPError, attempt: int) -> float:
    asked = error.headers.get("Retry-After", "")
    return min(float(asked) if asked.isdecimal() else 2.0 ** (attempt - 1), LONGEST_WAIT)
