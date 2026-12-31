"""Exercise local HTTP behavior without loading Gemma in automated tests."""

import json
import threading
from http.client import HTTPConnection

import pytest

from project01 import intent_slots, nlu_server

LABELS = {"intents": ["alarm_set"], "slots": ["time"]}


@pytest.fixture
def running_server(monkeypatch):
    loads = []
    outputs = []

    class FakeMLX:
        def get_peak_memory(self):
            return 1024

    def load(adapter):
        loads.append(adapter)
        return FakeMLX(), object(), object(), object(), 112

    def generate(*args):
        return outputs.pop(0)

    monkeypatch.setattr(intent_slots, "load_labels", lambda path: LABELS)
    monkeypatch.setattr(
        intent_slots, "verify_local_model", lambda: {"repo": "Gemma", "revision": "pinned"}
    )
    monkeypatch.setattr(
        intent_slots,
        "_adapter_info",
        lambda path: {"weights_sha256": nlu_server.ADAPTER_SHA256},
    )
    monkeypatch.setattr(intent_slots, "_load_model", load)
    monkeypatch.setattr(intent_slots, "prompt_tokens", lambda *args: [1, 2, 3])
    monkeypatch.setattr(intent_slots, "_generate", generate)
    model = nlu_server.NLUModel()
    server = nlu_server.NLUHTTPServer(("127.0.0.1", 0), model)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, loads, outputs
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def request(server, method, path, body=None, headers=None):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
    connection.request(method, path, body, headers or {})
    response = connection.getresponse()
    result = response.status, json.loads(response.read())
    connection.close()
    return result


def predict(server, payload):
    return request(
        server,
        "POST",
        "/predict",
        json.dumps(payload),
        {"Content-Type": "application/json"},
    )


def output(value, finish="stop"):
    return {"output": json.dumps(value), "finish_reason": finish}


def test_load_once_health_and_repeated_slots(running_server):
    server, loads, outputs = running_server
    slot = {"name": "time", "value": "seven"}
    target = {"intent": "alarm_set", "slots": [slot, slot]}
    outputs.extend([output(target), output({"intent": "alarm_set", "slots": []})])
    assert request(server, "GET", "/health")[1]["adapter_tensors_verified"] == 112
    assert predict(server, {"text": "seven then seven"}) == (200, target)
    assert predict(server, {"text": "alarm"}) == (200, {"intent": "alarm_set", "slots": []})
    assert len(loads) == 1


@pytest.mark.parametrize(
    "payload",
    [{"text": ""}, {"text": 1}, {"text": "alarm", "temperature": 1}, ["alarm"]],
)
def test_invalid_requests_do_not_invoke_model(running_server, payload):
    server, loads, outputs = running_server
    assert predict(server, payload)[0] == 400
    assert not outputs
    assert len(loads) == 1


def test_malformed_json_oversized_body_and_wrong_media_type(running_server):
    server, _, _ = running_server
    assert request(server, "POST", "/predict", "{", {"Content-Type": "application/json"}) == (
        400,
        {"error": "invalid_json"},
    )
    assert (
        request(
            server,
            "POST",
            "/predict",
            b"x" * (nlu_server.MAX_BODY_BYTES + 1),
            {"Content-Type": "application/json"},
        )[0]
        == 413
    )
    assert request(server, "POST", "/predict", "{}")[0] == 415
    assert request(server, "GET", "/other")[0] == 404


@pytest.mark.parametrize(
    "prediction",
    [
        output({"intent": "invalid", "slots": []}),
        output({"intent": "alarm_set", "slots": [{"name": "time", "value": "nine"}]}),
        {"output": "```json\n{}\n```", "finish_reason": "stop"},
        output({"intent": "alarm_set", "slots": []}, finish="length"),
    ],
)
def test_invalid_predictions_are_clear_and_preserve_strict_contract(running_server, prediction):
    server, _, outputs = running_server
    outputs.append(prediction)
    status, body = predict(server, {"text": "set alarm seven"})
    assert status == 422
    assert body["error"] == "invalid_prediction"
    assert body["details"]
    assert "output" not in body


def test_generation_error_and_encoding_error_are_clear(running_server, monkeypatch):
    server, _, outputs = running_server
    outputs.append({"output": "secret command", "finish_reason": "generation_error"})
    assert predict(server, {"text": "alarm"}) == (500, {"error": "inference_failed"})

    def overlong(*args):
        raise ValueError("command exceeds context")

    monkeypatch.setattr(intent_slots, "prompt_tokens", overlong)
    assert predict(server, {"text": "alarm"}) == (
        422,
        {"error": "input_exceeds_context_or_cannot_be_encoded"},
    )


def test_request_payloads_are_not_logged(running_server, capsys):
    server, _, _ = running_server
    assert request(server, "GET", "/secret-user-command")[0] == 404
    assert predict(server, {"text": "private utterance", "extra": "not accepted"})[0] == 400
    logged = capsys.readouterr().err
    assert "secret-user-command" not in logged
    assert "private utterance" not in logged
