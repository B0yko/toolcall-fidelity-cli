"""Runner and analysis end to end against a local mock server with injected type drift."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolcall_fidelity import analysis, prompts, runner

from .conftest import MockState, drift_args

SECRET = "sk-test-not-a-real-key-123"


def _builds(url: str, model_b: str = "drift") -> dict[str, runner.Build]:
    card = {"weights": "w", "runtime": "r", "chat_template": "t", "tool_parser": "p"}
    return {
        "A": runner.Build(
            "build A", url, "clean", key_env="TCF_TEST_KEY", card=card | {"quantization": "q8"}
        ),
        "B": runner.Build(
            "build B",
            url + "/v1",
            model_b,
            key_env="TCF_TEST_KEY",
            card=card | {"quantization": "q4"},
        ),
    }


def _driftable(pset: prompts.PromptSet) -> list[str]:
    return [
        p.id
        for p in pset.prompts
        if p.expected_calls and drift_args(p.expected_calls[0]["arguments"])[1]
    ]


def test_injected_type_drift_is_reported_exactly(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    candidates = _driftable(pset)
    assert len(candidates) >= 10
    injected = set(candidates[::7])  # a spread of categories
    state.drift_prompts = injected
    settings = runner.Settings(repeats=2, concurrency=2, max_requests=1000)
    result = runner.run(
        pset, _builds(url), tmp_path / "run", settings, environ={"TCF_TEST_KEY": SECRET}
    )
    assert result.stop_reason == "done"
    assert result.total_requests == len(pset.prompts) * 2 * 2

    summary = analysis.load_run(tmp_path / "run", pset)
    diverging = {
        r.prompt.id: d.failure_class for r in summary.complete if (d := r.divergence) is not None
    }
    assert set(diverging) == injected
    assert set(diverging.values()) == {"type_drift"}
    m = summary.metrics
    assert m["failure_classes"]["type_drift"] == len(injected)
    assert m["agreement"]["share"] == pytest.approx(1 - len(injected) / len(pset.prompts))
    assert m["noise_floor"] == {"A": 1.0, "B": 1.0}
    assert m["matches_expected"]["A"] == 1.0  # the mock answers with the expected calls
    assert m["pairwise"]["beyond_noise"] is True
    # one variable (quantization) differs and every card field is known: headline allowed
    assert summary.confound["headline_allowed"] is True


def test_identical_builds_agree_within_noise(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, _ = mock_server
    only = [p.id for p in pset.prompts[:12]]
    runner.run(
        pset,
        _builds(url, model_b="clean"),
        tmp_path / "run",
        runner.Settings(repeats=3),
        environ={"TCF_TEST_KEY": SECRET},
        prompt_ids=only,
    )
    m = analysis.load_run(tmp_path / "run", pset).metrics
    assert m["agreement"]["share"] == 1.0
    assert m["pairwise"]["gap"] == 0.0
    assert m["pairwise"]["beyond_noise"] is False
    assert sum(m["failure_classes"].values()) == 0


def test_key_is_sent_but_never_written(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1),
        environ={"TCF_TEST_KEY": SECRET},
        prompt_ids=[pset.prompts[0].id],
    )
    assert state.auth == [f"Bearer {SECRET}"] * 2
    for f in (tmp_path / "run").iterdir():
        assert SECRET not in f.read_text()


def test_request_cap_and_resume(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    only = [p.id for p in pset.prompts[:5]]  # 5 prompts x 2 builds x 1 repeat = 10 jobs
    out = tmp_path / "run"
    env = {"TCF_TEST_KEY": SECRET}
    first = runner.run(
        pset,
        _builds(url),
        out,
        runner.Settings(repeats=1, max_requests=6),
        environ=env,
        prompt_ids=only,
    )
    assert first.sent == 6 and first.stop_reason == "request cap reached"
    assert first.remaining == 4
    # Same cap again: nothing more may be sent, the cap counts what is on disk.
    again = runner.run(
        pset,
        _builds(url),
        out,
        runner.Settings(repeats=1, max_requests=6),
        environ=env,
        prompt_ids=only,
    )
    assert again.sent == 0
    resumed = runner.run(
        pset,
        _builds(url),
        out,
        runner.Settings(repeats=1, max_requests=20),
        environ=env,
        prompt_ids=only,
    )
    assert resumed.sent == 4 and resumed.remaining == 0 and resumed.stop_reason == "done"
    lines = (out / "responses.jsonl").read_text().splitlines()
    assert len(lines) == 10
    assert len({(json.loads(x)["prompt_id"], json.loads(x)["build"]) for x in lines}) == 10
    assert len(state.requests) == 10
    events = [json.loads(x)["event"] for x in (out / "runlog.jsonl").read_text().splitlines()]
    assert events == ["start", "stop"] * 3


def test_server_429_stops_the_run(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    state.status_override["drift"] = 429
    result = runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1, concurrency=1),
        environ={"TCF_TEST_KEY": SECRET},
    )
    assert result.stop_reason == "server answered 429"
    assert result.sent == 2  # A then B; B's 429 stops it
    summary = analysis.load_run(tmp_path / "run", pset)
    assert summary.metrics["complete"] == 0


def test_settings_are_checked(tmp_path: Path, pset: prompts.PromptSet) -> None:
    builds = _builds("http://127.0.0.1:9")
    with pytest.raises(runner.RunError, match="concurrency"):
        runner.run(
            pset,
            builds,
            tmp_path,
            runner.Settings(concurrency=3),
            environ={"TCF_TEST_KEY": "k-12345678"},
        )
    with pytest.raises(runner.RunError, match="TCF_TEST_KEY"):
        runner.run(pset, builds, tmp_path, runner.Settings(), environ={})
    with pytest.raises(runner.RunError, match="unknown prompt"):
        runner.run(
            pset,
            builds,
            tmp_path,
            runner.Settings(),
            environ={"TCF_TEST_KEY": "k-12345678"},
            prompt_ids=["nope-001"],
        )


def test_resume_refuses_a_different_setup(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, _ = mock_server
    env = {"TCF_TEST_KEY": SECRET}
    only = [pset.prompts[0].id]
    runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1),
        environ=env,
        prompt_ids=only,
    )
    with pytest.raises(runner.RunError, match=r"different setup \(settings.repeats\)"):
        runner.run(
            pset,
            _builds(url),
            tmp_path / "run",
            runner.Settings(repeats=2),
            environ=env,
            prompt_ids=only,
        )


def test_endpoint_forms() -> None:
    assert runner.Build("a", "http://h:1", "m").endpoint() == "http://h:1/v1/chat/completions"
    assert runner.Build("a", "http://h:1/v1/", "m").endpoint() == "http://h:1/v1/chat/completions"
    full = "http://h:1/x/v1/chat/completions"
    assert runner.Build("a", full, "m").endpoint() == full


def test_request_is_identical_for_both_builds_except_model(pset: prompts.PromptSet) -> None:
    s = runner.Settings(extra_body={"chat_template_kwargs": {"thinking": False}})
    p = pset.prompts[0]
    ra = runner.build_request(pset, p, runner.Build("A", "u", "m1"), s)
    rb = runner.build_request(pset, p, runner.Build("B", "u", "m2"), s)
    assert ra.pop("model") == "m1" and rb.pop("model") == "m2"
    assert ra == rb
    assert ra["temperature"] == 0.0 and ra["seed"] == 1234
    assert ra["messages"][0] == {"role": "system", "content": pset.system_prompt}


def test_interrupt_finishes_in_flight_and_logs_the_stop(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    """A KeyboardInterrupt in the main thread (Ctrl-C, or SIGTERM through the CLI) stops the run
    after the requests in flight; the run log records it and a rerun resumes."""
    import _thread
    import threading

    url, state = mock_server
    timer = threading.Timer(0.3, _thread.interrupt_main)
    original = state.answer

    def slow(body: dict[str, object]) -> dict[str, object]:
        import time

        time.sleep(0.1)
        return original(body)  # type: ignore[arg-type]

    state.answer = slow  # type: ignore[method-assign,assignment]
    timer.start()
    out = tmp_path / "run"
    env = {"TCF_TEST_KEY": SECRET}
    first = runner.run(
        pset, _builds(url), out, runner.Settings(repeats=1, concurrency=2), environ=env
    )
    assert first.stop_reason == "interrupted"
    assert 0 < first.sent < 2 * len(pset.prompts)
    stop = json.loads((out / "runlog.jsonl").read_text().splitlines()[-1])
    assert stop["event"] == "stop" and stop["reason"] == "interrupted"
    state.answer = original  # type: ignore[method-assign]
    resumed = runner.run(
        pset, _builds(url), out, runner.Settings(repeats=1, concurrency=2), environ=env
    )
    assert resumed.stop_reason == "done"
    assert first.sent + resumed.sent == 2 * len(pset.prompts)
