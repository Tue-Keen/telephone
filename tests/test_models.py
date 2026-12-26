import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from telephone import models
from telephone.models import ChatModel, ModelError, Script, without_thinking

KEY = "sk-very-secret"


def said(text, finish="stop", **message):
    choice = {"message": {"content": text, **message}, "finish_reason": finish}
    return 200, {"choices": [choice], "usage": {"total_tokens": 7}}


@pytest.fixture
def server(monkeypatch):
    """A real server on this machine. It gives the answers in `.answers` and keeps what it was sent in `.got`."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.got.append((self.path, self.headers, body))
            status, answer, *headers = self.server.answers.pop(0)
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(answer.encode() if isinstance(answer, str) else json.dumps(answer).encode())

        def log_message(self, *args):
            pass

    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.delenv(models.KEY_VARIABLE, raising=False)
    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        http.answers, http.got = [], []
        http.url = f"http://127.0.0.1:{http.server_port}/v1"
        thread = threading.Thread(target=http.serve_forever, args=(0.01,))
        thread.start()
        yield http
        http.shutdown()
        thread.join()


@pytest.fixture
def waits(monkeypatch):
    waits = []
    monkeypatch.setattr(models.time, "sleep", waits.append)
    return waits


def test_a_reply_comes_back_with_its_cost(server, monkeypatch):
    monkeypatch.setenv(models.KEY_VARIABLE, KEY)
    server.answers = [said("<think>hm</think>\nHello", reasoning_content="hm")]
    model = ChatModel(server.url + "/", "tiny", extra={"max_tokens": 50})
    reply = model.complete("Be kind.", "Hi")
    assert (reply.text, reply.tokens) == ("Hello", 7) and reply.seconds >= 0
    ((path, headers, body),) = server.got
    assert path == "/v1/chat/completions" and headers["Authorization"] == f"Bearer {KEY}"
    assert [message["content"] for message in body["messages"]] == ["Be kind.", "Hi"]
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("tiny", 0, 50)
    assert KEY not in repr(model) + str(model.settings)


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (said(""), "empty reply"),
        (said(None, reasoning_content="hm"), "empty reply"),
        (said("Half a sen", finish="length"), "cut off"),
        ((404, {"error": {"message": 'model "tiny" not found, try pulling it first'}}), "does not have the model"),
        ((404, "404 page not found"), "ends in /v1"),
        ((400, {"error": "temperature is not supported"}), "HTTP 400.*temperature is not supported"),
        ((200, {"error": "Unexpected endpoint"}), "no chat reply: Unexpected endpoint"),
        ((200, "<html>"), "JSON"),
        ((200, []), "no chat reply"),
    ],
)
def test_what_went_wrong_is_said(server, answer, message):
    server.answers = [answer]
    with pytest.raises(ModelError, match=message):
        ChatModel(server.url, "tiny").complete("", "Hi")


def test_the_key_is_not_in_an_error_that_repeats_it(server, monkeypatch):
    monkeypatch.setenv(models.KEY_VARIABLE, KEY)
    server.answers = [(401, {"error": {"message": f"Wrong key {KEY}"}})]
    with pytest.raises(ModelError, match=models.KEY_VARIABLE) as error:
        ChatModel(server.url, "tiny").complete("", "Hi")
    assert KEY not in str(error.value) and "[key]" in str(error.value)


def test_a_bad_key_or_address_is_refused_without_showing_it():
    with pytest.raises(ValueError) as error:
        ChatModel("http://localhost/v1", "tiny", key=f"{KEY}\nX")
    assert KEY not in str(error.value)
    with pytest.raises(ValueError) as error:
        ChatModel(f"http://me:{KEY}@localhost/v1", "tiny")
    assert KEY not in str(error.value)
    with pytest.raises(ValueError, match="full address"):
        ChatModel("localhost:1234/v1", "tiny")


def test_a_busy_server_is_asked_again(server, waits):
    server.answers = [(429, "", ("Retry-After", "3")), (503, ""), said("Hello")]
    assert ChatModel(server.url, "tiny").complete("", "Hi").text == "Hello"
    assert waits == [3, 2]


def test_a_broken_server_is_given_up_on(server, waits):
    server.answers = [(500, "out of memory")] * models.TRIES
    with pytest.raises(ModelError, match=r"HTTP 500.*out of memory"):
        ChatModel(server.url, "tiny").complete("", "Hi")
    assert len(waits) == models.TRIES - 1


def test_a_server_that_is_not_running(monkeypatch):
    monkeypatch.setenv("no_proxy", "*")
    with HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as http:
        port = http.server_port
    with pytest.raises(ModelError, match="Is the server running"):
        ChatModel(f"http://127.0.0.1:{port}/v1", "tiny").complete("", "Hi")


def test_a_server_that_takes_too_long(monkeypatch):
    monkeypatch.setenv("no_proxy", "*")
    with (
        HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as http,  # Listens, but never answers
        pytest.raises(ModelError, match=r"within 0\.05 seconds"),
    ):
        ChatModel(f"http://127.0.0.1:{http.server_port}/v1", "tiny", timeout=0.05).complete("", "Hi")


@pytest.mark.parametrize(
    ("text", "left"),
    [
        ("<think>a\nb</think>\n\nYes", "Yes"),
        ("a </think> Yes", "Yes"),
        ("<think>never done", ""),
        ("I think so", "I think so"),
    ],
)
def test_reasoning_is_stripped(text, left):
    assert without_thinking(text) == left


def test_a_script_replies_in_order_and_then_stops():
    script = Script(["one"])
    assert script.complete("s", "p").text == "one" and script.asked == [("s", "p")]
    with pytest.raises(ModelError, match="no more"):
        script.complete("s", "p")
