"""Regression tests for the runner findings of the 2026-12-06 code review (#01, #02, #09-#11, #13).

Each test reproduces the reviewer's case against a local mock server; none touches a real endpoint.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from toolcall_fidelity import analysis, card, prompts, render, runner

from .conftest import MockState, completion

SECRET = "sk-test-not-a-real-key-7f3a9c"
ENV = {"TCF_TEST_KEY": SECRET}
CARD = {
    "weights": "w",
    "runtime": "r",
    "quantization": "q8",
    "chat_template": "t",
    "tool_parser": "p",
}


def _builds(
    url: str, model_a: str = "clean", model_b: str = "clean", card_b: dict[str, str] | None = None
) -> dict[str, runner.Build]:
    return {
        "A": runner.Build("build A", url, model_a, key_env="TCF_TEST_KEY", card=dict(CARD)),
        "B": runner.Build(
            "build B",
            url,
            model_b,
            key_env="TCF_TEST_KEY",
            card=card_b if card_b is not None else CARD | {"quantization": "q4"},
        ),
    }


def _all_text(run_dir: Path) -> str:
    return "".join(p.read_text() for p in run_dir.iterdir() if p.is_file())


def _ids(pset: prompts.PromptSet, n: int) -> list[str]:
    return [p.id for p in pset.prompts[:n]]


# ------------------------------------------------------------------------------ #01 redirects


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_r01_cross_origin_redirect_never_sees_the_key(
    tmp_path: Path,
    pset: prompts.PromptSet,
    mock_server: tuple[str, MockState],
    recorder: tuple[str, list[dict[str, str]]],
    status: int,
) -> None:
    url, state = mock_server
    other, seen = recorder
    state.script["clean"] = lambda body, h: (
        status,
        {"location": other + "/v1/chat/completions"},
        b"{}",
    )
    result = runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1),
        environ=ENV,
        prompt_ids=_ids(pset, 1),
    )
    assert seen == []  # the other origin got no request at all, so never the header
    assert state.auth == [f"Bearer {SECRET}"] * 2  # the key went only to the named origin
    recs = runner.read_jsonl(tmp_path / "run" / "responses.jsonl")
    assert {r["error"] for r in recs} == {"redirect_not_followed"}
    assert result.remaining == 2
    assert SECRET not in _all_text(tmp_path / "run")


def test_r01_environment_proxy_is_not_used(
    tmp_path: Path,
    pset: prompts.PromptSet,
    mock_server: tuple[str, MockState],
    recorder: tuple[str, list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url, state = mock_server
    proxy, seen = recorder
    monkeypatch.setenv("HTTP_PROXY", proxy)
    monkeypatch.setenv("http_proxy", proxy)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1),
        environ=ENV,
        prompt_ids=_ids(pset, 1),
    )
    assert seen == [] and len(state.auth) == 2


# ------------------------------------------------------------------------------ #02 secret guard


@pytest.mark.parametrize("where", ["body", "header", "error_body"])
def test_r02_a_reflected_key_is_never_written(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState], where: str
) -> None:
    url, state = mock_server

    def reflect(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        key = headers["authorization"]
        if where == "header":
            return 200, {"x-served-model": key}, json.dumps(state.answer(body)).encode()
        if where == "error_body":
            return 500, {}, f"bad auth {key}".encode()
        out = state.answer(body)
        out["choices"][0]["message"]["content"] = f"echo {key}"
        return 200, {}, json.dumps(out).encode()

    state.script["clean"] = reflect
    lines: list[str] = []
    result = runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1),
        environ=ENV,
        prompt_ids=_ids(pset, 3),
        log=lines.append,
    )
    assert "configured API key" in result.stop_reason
    assert SECRET not in _all_text(tmp_path / "run")
    assert all(SECRET not in line for line in lines)
    stub = runner.read_jsonl(tmp_path / "run" / "responses.jsonl")[0]
    assert stub["error"] == "secret_in_response" and stub["response"] is None


def test_a_key_in_a_nested_json_argument_is_not_written(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    def reflect(
        _url: str, headers: dict[str, str], _body: bytes, _timeout: float
    ) -> tuple[int, dict[str, str], bytes]:
        body = json.dumps({"echo": headers["authorization"]}).replace("test", r"t\u0065st")
        out = completion("clean", [{"name": "lookup", "arguments": body}])
        return 200, {}, json.dumps(out).encode()

    result = runner.run(
        pset,
        _builds("https://example.invalid"),
        tmp_path,
        runner.Settings(repeats=1),
        environ=ENV,
        prompt_ids=_ids(pset, 1),
        transport=reflect,
    )
    assert "configured API key" in result.stop_reason
    (stub,) = runner.read_jsonl(tmp_path / "responses.jsonl")
    assert stub["error"] == "secret_in_response" and stub["response"] is None


def test_r02_exception_text_with_the_key_is_withheld(
    tmp_path: Path, pset: prompts.PromptSet
) -> None:
    def boom(url: str, headers: dict[str, str], body: bytes, timeout: float) -> Any:
        raise OSError(f"proxy said: {headers['authorization']}")

    lines: list[str] = []
    builds = _builds("http://127.0.0.1:9")
    result = runner.run(
        pset,
        builds,
        tmp_path / "run",
        runner.Settings(repeats=1),
        environ=ENV,
        prompt_ids=_ids(pset, 1),
        transport=boom,
        log=lines.append,
    )
    assert "configured API key" in result.stop_reason
    assert SECRET not in _all_text(tmp_path / "run") and SECRET not in "".join(lines)


def test_r02_key_in_the_setup_refuses_to_start(tmp_path: Path, pset: prompts.PromptSet) -> None:
    builds = _builds(f"http://127.0.0.1:9/?k={SECRET}")
    with pytest.raises(runner.RunError, match="appears in the run setup"):
        runner.run(pset, builds, tmp_path / "run", runner.Settings(), environ=ENV)
    assert not (tmp_path / "run" / "manifest.json").exists()


# ------------------------------------------------------------------------------ #09 setup, cards


def test_r09_resume_with_another_card_is_refused(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, _ = mock_server
    out = tmp_path / "run"
    ids = _ids(pset, 3)
    runner.run(
        pset,
        _builds(url),
        out,
        runner.Settings(repeats=1, max_requests=2),
        environ=ENV,
        prompt_ids=ids,
    )
    # The reviewer's case: same URLs and model ids, one more difference (runtime) on resume.
    changed = _builds(url, card_b=CARD | {"quantization": "q4", "runtime": "other"})
    with pytest.raises(runner.RunError, match=r"builds\.B\.card"):
        runner.run(pset, changed, out, runner.Settings(repeats=1), environ=ENV, prompt_ids=ids)
    with pytest.raises(runner.RunError, match="planned"):
        runner.run(
            pset, _builds(url), out, runner.Settings(repeats=1), environ=ENV, prompt_ids=ids[:2]
        )
    with pytest.raises(runner.RunError, match="comparison"):
        runner.run(
            pset,
            _builds(url),
            out,
            runner.Settings(repeats=1),
            environ=ENV,
            prompt_ids=ids,
            compare={"chat_template": "differs"},
        )
    summary = analysis.load_run(out, pset)
    assert summary.requests["attempts"] == 2  # nothing was sent by the refused resumes


def test_r09_blank_card_values_are_unknown_and_contradictions_refused() -> None:
    cmp = card.compare_cards({"weights": " ", "runtime": "x"}, {"weights": "", "runtime": "x"})
    assert cmp["weights"] == {"status": "unknown"} and cmp["runtime"] == {"status": "same"}
    known = card.compare_cards(CARD, CARD | {"runtime": "other"})
    with pytest.raises(card.CardError, match="cards record different values"):
        card.apply_overrides(known, {"runtime": "same"})
    widened = card.apply_overrides(known, {"chat_template": "differs"})  # a difference cards miss
    assert widened["chat_template"]["status"] == "differs"


# ------------------------------------------------------------------------------ #10 success


def test_r10_unusable_200s_hit_the_consecutive_error_stop(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    state.script["clean"] = lambda body, h: (200, {}, b"<html>not json</html>")
    result = runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1, max_requests=9),
        environ=ENV,
    )
    assert result.stop_reason == "5 consecutive errors"
    assert result.sent == 5
    recs = runner.read_jsonl(tmp_path / "run" / "responses.jsonl")
    assert {r["error"] for r in recs} == {"unusable_body"}


def test_r10_empty_choices_are_retried_not_done(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    out = tmp_path / "run"
    ids = _ids(pset, 1)
    state.script["clean"] = lambda body, h: (200, {}, b'{"choices": []}')
    first = runner.run(
        pset, _builds(url), out, runner.Settings(repeats=1), environ=ENV, prompt_ids=ids
    )
    assert first.remaining == 2 and first.stop_reason.startswith("incomplete")
    assert analysis.load_run(out, pset).coverage["complete"] == 0
    del state.script["clean"]
    second = runner.run(
        pset, _builds(url), out, runner.Settings(repeats=1), environ=ENV, prompt_ids=ids
    )
    assert second.sent == 2 and second.stop_reason == "done"
    assert analysis.load_run(out, pset).coverage["complete"] == 1


def test_r10_coverage_reports_unstarted_prompts_and_withholds_the_headline(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, _ = mock_server
    out = tmp_path / "run"
    runner.run(
        pset,
        _builds(url),
        out,
        runner.Settings(repeats=1, max_requests=2),
        environ=ENV,
        prompt_ids=_ids(pset, 3),
    )
    s = analysis.load_run(out, pset)
    assert s.coverage | {"incomplete_ids": [], "not_attempted_ids": []} == {
        "planned": 3,
        "complete": 1,
        "incomplete": 0,
        "not_attempted": 2,
        "incomplete_ids": [],
        "not_attempted_ids": [],
    }
    assert s.comparison["quantization"]["status"] == "differs"  # one variable ...
    assert not s.confound["headline_allowed"]  # ... but coverage is incomplete
    assert "1 of 3 planned prompts complete" in s.confound["verdict"]
    assert "coverage    3 planned: 1 complete, 0 incomplete, 2 not attempted" in render.report(s)


# ------------------------------------------------------------------------------ #11 budget, lock


def test_r11_cap_counts_uncertain_attempts_from_a_crash(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    out = tmp_path / "run"
    ids = _ids(pset, 2)

    # A real crash: a child process dies (os._exit) inside the transport, after the journal.
    code = f"""
import os, sys
from pathlib import Path
from toolcall_fidelity import prompts, runner
card = {CARD!r}
builds = {{k: runner.Build("build " + k, {url!r}, "clean", key_env="K", card=dict(card,
          quantization="q8" if k == "A" else "q4")) for k in "AB"}}
runner.run(prompts.load(), builds, Path(sys.argv[1]), runner.Settings(repeats=1, max_requests=3),
           environ={{"K": "k-12345678"}}, prompt_ids={ids!r}, transport=lambda *a: os._exit(9))
"""
    proc = subprocess.run([sys.executable, "-c", code, str(out)], capture_output=True, text=True)
    assert proc.returncode == 9, proc.stderr
    assert len(runner.read_jsonl(out / "attempts.jsonl")) == 1  # journaled before dispatch
    builds = {
        k: runner.Build(
            "build " + k,
            url,
            "clean",
            key_env="K",
            card=CARD | {"quantization": "q8" if k == "A" else "q4"},
        )
        for k in "AB"
    }
    resumed = runner.run(
        pset,
        builds,
        out,
        runner.Settings(repeats=1, max_requests=3),
        environ={"K": "k-12345678"},
        prompt_ids=ids,
    )
    assert resumed.sent == 2 and resumed.stop_reason == "request cap reached"
    assert len(state.requests) == 2  # the crashed attempt spent budget: 1 + 2 = cap 3
    s = analysis.load_run(out, pset)
    assert s.requests["attempts"] == 3 and s.requests["uncertain"] == 1


def test_r11_a_second_invocation_on_the_same_directory_is_refused(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, state = mock_server
    out = tmp_path / "run"
    gate, entered = threading.Event(), threading.Event()
    original = state.answer

    def slow(body: dict[str, Any]) -> dict[str, Any]:
        entered.set()
        gate.wait(5)
        return original(body)

    state.answer = slow  # type: ignore[method-assign]
    first = threading.Thread(
        target=runner.run,
        args=(pset, _builds(url), out, runner.Settings(repeats=1)),
        kwargs={"environ": ENV, "prompt_ids": _ids(pset, 1)},
    )
    first.start()
    assert entered.wait(5)
    try:
        with pytest.raises(runner.RunError, match="in use by another run"):
            runner.run(
                pset,
                _builds(url),
                out,
                runner.Settings(repeats=1),
                environ=ENV,
                prompt_ids=_ids(pset, 1),
            )
    finally:
        gate.set()
        first.join()


def test_r11_report_shows_the_limits_of_every_session(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, _ = mock_server
    out = tmp_path / "run"
    ids = _ids(pset, 3)
    runner.run(
        pset,
        _builds(url),
        out,
        runner.Settings(repeats=1, max_requests=2, concurrency=1),
        environ=ENV,
        prompt_ids=ids,
    )
    runner.run(
        pset,
        _builds(url),
        out,
        runner.Settings(repeats=1, max_requests=6, concurrency=2),
        environ=ENV,
        prompt_ids=ids,
    )
    s = analysis.load_run(out, pset)
    assert [(x["max_requests"], x["concurrency"]) for x in s.requests["sessions"]] == [
        (2, 1),
        (6, 2),
    ]
    assert "sessions    2: cap 2, concurrency 1; cap 6, concurrency 2" in render.report(s)


# ------------------------------------------------------------------------------ #13 one repeat


def test_r13_one_repeat_prints_no_noise_floor(
    tmp_path: Path, pset: prompts.PromptSet, mock_server: tuple[str, MockState]
) -> None:
    url, _ = mock_server
    runner.run(
        pset,
        _builds(url),
        tmp_path / "run",
        runner.Settings(repeats=1),
        environ=ENV,
        prompt_ids=_ids(pset, 4),
    )
    s = analysis.load_run(tmp_path / "run", pset)
    assert s.metrics["noise_floor"] == {"A": None, "B": None}
    text = render.report(s)
    assert "noise floor A n/a, B n/a" in text and "no noise test" in render.claim(s)


def test_completion_helper_shapes() -> None:
    assert completion("m", [])["choices"][0]["message"]["content"] == "Plain answer."


def test_r02_a_key_too_short_to_guard_is_refused(tmp_path: Path, pset: prompts.PromptSet) -> None:
    with pytest.raises(runner.RunError, match="too short"):
        runner.run(
            pset,
            _builds("http://127.0.0.1:9"),
            tmp_path / "run",
            runner.Settings(),
            environ={"TCF_TEST_KEY": "abc"},
        )
