import json
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from project01 import adaptation_lab as lab
from project01 import intent_slots as nlu

LABELS = {"intents": ["alarm_set", "iot_hue_lightoff"], "slots": ["time", "date", "house_place"]}


def wait(manager, job_id):
    until = time.monotonic() + 3
    while time.monotonic() < until:
        job = manager.get(job_id)
        if job["status"] != "running":
            return job
        time.sleep(0.01)
    raise AssertionError("fixture comparison did not complete")


def record(variant="base", raw='{"intent":"alarm_set","slots":[]}', text="hello"):
    return {
        "variant": variant,
        "output": raw,
        "finish_reason": "stop",
        "shared": {"generation": dict(nlu.GENERATION)},
        "prompt_token_ids": [1, 2],
        "views": lab.inspect_views(raw, text, LABELS, "stop"),
    }


@pytest.mark.parametrize("variants", [["/tmp/adapter", "m13"], ["base", "base"], [], [0]])
def test_reject_unapproved_model_selection(variants):
    manager = lab.Comparisons(LABELS, lambda *_: pytest.fail("must not load"))
    with pytest.raises(ValueError):
        manager.submit({"text": "hello", "variants": variants})


def test_serial_model_order_busy_and_replaced_job():
    entered, release = threading.Event(), threading.Event()
    calls = []

    def runner(variant, text, phase):
        calls.append(variant)
        phase("generating")
        if len(calls) == 1:
            entered.set()
            assert release.wait(2)
        return record(variant)

    manager = lab.Comparisons(LABELS, runner)
    job_id = manager.submit({"text": "hello", "variants": ["m13", "base"]})
    assert entered.wait(1)
    assert calls == ["m13"]
    with pytest.raises(BlockingIOError):
        manager.submit({"text": "hello"})
    release.set()
    job = wait(manager, job_id)
    assert calls == ["m13", "base"] and job["status"] == "complete"
    assert job["reference_source"] is None
    assert "reference_scores" not in job["conditions"][0]["result"]
    newer = manager.submit({"text": "hello", "variants": ["m12"]})
    wait(manager, newer)
    with pytest.raises(KeyError):
        manager.get(job_id)


def test_invalid_raw_and_single_fence_match_registered_evaluator():
    raw = '```json\n{"intent":"alarm_set","slots":[]}\n```'
    result = record(raw=raw)
    assert result["output"] == raw
    assert not result["views"]["strict"]["json_valid"]
    assert result["views"]["diagnostic"]["valid"]
    expected = {"intent": "alarm_set", "slots": []}
    scored = lab.score_reference("hello", expected, result, LABELS)
    assert not scored["strict"]["joint_exact"]
    assert scored["diagnostic"]["joint_exact"]
    for text in [raw + "\nCommentary", raw + "\n" + raw, "```json\n" + raw + "\n```"]:
        assert not lab.inspect_views(text, "hello", LABELS, "stop")["diagnostic"]["valid"]


def test_repeated_slot_differences_and_semantic_type_preserved():
    a = {
        "parsed": {
            "intent": "alarm_set",
            "slots": [
                {"name": "time", "value": "seven"},
                {"name": "time", "value": "seven"},
                {"name": "date", "value": "tomorrow"},
            ],
        }
    }
    b = {
        "parsed": {
            "intent": "iot_hue_lightoff",
            "slots": [{"name": "time", "value": "seven"}, {"name": "time", "value": "tomorrow"}],
        }
    }
    diff = lab.differences(a, b)
    assert not diff["same_intent"]
    assert diff["common"] == [{"name": "time", "value": "seven"}]
    assert diff["only_left"] == [
        {"name": "time", "value": "seven"},
        {"name": "date", "value": "tomorrow"},
    ]
    assert diff["only_right"] == [{"name": "time", "value": "tomorrow"}]
    assert "Unscored" in diff["interpretation"]


def test_reference_must_be_valid_and_explicit():
    manager = lab.Comparisons(LABELS, lambda v, *_: record(v))
    for ref in [
        {"intent": "unknown", "slots": []},
        {"intent": "alarm_set", "slots": [{"name": "time", "value": "absent"}]},
    ]:
        with pytest.raises(ValueError, match="invalid user reference"):
            manager.submit({"text": "hello", "reference": ref})
    job = wait(
        manager,
        manager.submit({"text": "hello", "reference": {"intent": "alarm_set", "slots": []}}),
    )
    assert job["reference_source"] == "user-provided"
    assert job["conditions"][0]["result"]["reference_scores"]["strict"]["joint_exact"]


def test_pair_mismatch_disables_differences_and_worker_failure_visible():
    def mismatch(v, *_):
        result = record(v)
        result["prompt_token_ids"] = [1] if v == "base" else [2]
        return result

    manager = lab.Comparisons(LABELS, mismatch)
    job = wait(manager, manager.submit({"text": "hello"}))
    assert job["status"] == "error" and "differences" not in job

    def fail(*_):
        raise TimeoutError("worker timed out")

    manager = lab.Comparisons(LABELS, fail)
    job = wait(manager, manager.submit({"text": "hello"}))
    assert job["status"] == "error" and all(c["error"] for c in job["conditions"])
    assert not manager.busy.locked()


def test_partial_generation_error_is_preserved_and_not_successful():
    def partial(v, *_):
        result = record(v, raw="partial raw response")
        result.update(finish_reason="generation_error", generation_error="fixture failure")
        return result

    manager = lab.Comparisons(LABELS, partial)
    job = wait(manager, manager.submit({"text": "hello"}))
    assert job["status"] == "error"
    assert job["conditions"][0]["result"]["output"] == "partial raw response"
    assert job["conditions"][0]["error"] == "fixture failure"


def test_real_process_protocol_waits_for_exit_and_timeout_kills(monkeypatch):
    original = subprocess.Popen
    children, commands = [], []

    def spawn(command, **kwargs):
        commands.append(command)
        source = (
            "import sys,json; json.load(sys.stdin); "
            'print(json.dumps({"event":"generating"}),flush=True); '
            'print(json.dumps({"event":"result","record":{"output":"raw"}}),flush=True)'
        )
        process = original(["rtk", "proxy", sys.executable, "-c", source], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(lab.subprocess, "Popen", spawn)
    phases = []
    assert lab.run_isolated("base", "private", phases.append)["output"] == "raw"
    assert phases == ["generating"] and children[0].poll() == 0
    assert commands[0][-2:] == ["--worker", "base"]
    assert "private" not in str(commands)

    def hang(command, **kwargs):
        process = original(
            [
                "rtk",
                "proxy",
                sys.executable,
                "-c",
                "import sys,time; sys.stdin.read(); time.sleep(10)",
            ],
            **kwargs,
        )
        children.append(process)
        return process

    monkeypatch.setattr(lab.subprocess, "Popen", hang)
    with pytest.raises(TimeoutError):
        lab.run_isolated("m12", "private", phases.append, timeout=0.1)
    assert children[-1].poll() is not None
    assert not lab.ACTIVE_WORKERS


def test_local_http_routes_validation_and_no_arbitrary_paths():
    manager = lab.Comparisons(LABELS, lambda v, *_: record(v))
    with lab.LabServer(("127.0.0.1", 0), manager) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/health") as response:
                assert json.load(response)["status"] == "ready"
            with urlopen(base + "/") as response:
                assert b"Adaptation Lab" in response.read()
            for payload, origin in [
                ({"text": "hello", "adapter": "/tmp"}, None),
                ({"text": "hello"}, "http://other.invalid"),
            ]:
                request = Request(
                    base + "/api/compare",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                if origin:
                    request.add_header("Origin", origin)
                with pytest.raises(HTTPError) as exc:
                    urlopen(request)
                assert exc.value.code == 400
            request = Request(
                base + "/predict",
                data=b'{"text":"hello"}',
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request) as response:
                assert json.load(response) == {"intent": "alarm_set", "slots": []}
        finally:
            server.shutdown()
            thread.join(2)


def test_recorded_summary_consistency():
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("build_benchmark", nlu.ROOT / "scripts/build_lab_benchmark.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if not all((nlu.ROOT / path).is_file() for path in module.SOURCES):
        pytest.skip("source consistency requires the separately supplied preserved M14 artifacts")
    assert module.build() == json.loads(module.OUTPUT.read_text())


def test_recorded_registry_preserves_m14_values():
    from importlib.resources import files

    historical = json.loads(files("project01").joinpath("lab", "m14.json").read_text())
    combined = lab.recorded_benchmarks()
    assert combined["experiments"][0] == historical["experiments"][0]
    assert all(experiment["recorded"] for experiment in combined["experiments"])


def test_m18_recorded_view_keeps_rejected_artifact_separate_from_fallback():
    experiments = lab.recorded_benchmarks()["experiments"]
    m18 = next(e for e in experiments if e["id"] == "m18")
    assert m18["case_count"] == 478
    assert all(name.startswith("M13") for name in m18["conditions"])
    assert m18["experimental_adapter"]["selected"] is False
    assert m18["experimental_adapter"]["generation_performed"] is False
    assert "Do not promote" in m18["decision"]
    assert set(m18["selection_history"]["checkpoints"]) == {"Step 0", "Step 200", "Step 400"}
