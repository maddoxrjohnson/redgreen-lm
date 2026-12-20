"""Tests for the uid and gid switches of redgreen_lm.sandbox.runner."""

import errno
import io
import json
import os
import resource
import signal
import subprocess
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from fake_ids import AS_JOB_USER, BECOME_JOB_USER, JobUser, job_user
from test_runner_loop import container, run_in_process, serve
from test_runner_process import make_job

from redgreen_lm.sandbox import runner

__all__ = ["container", "job_user"]  # fixtures
IDS = {"getresuid": (10001,) * 3, "getresgid": (10001,) * 3, "getgroups": []}


@pytest.fixture
def ids(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Records each id change, and each dumpable reset, instead of making it.

    The getters answer from ``IDS``.
    """
    seen: list[tuple[str, Any]] = []
    for name in ("setresuid", "setresgid", "setgroups"):
        monkeypatch.setattr(os, name, lambda *a, _name=name: seen.append((_name, a)))
    monkeypatch.setattr(runner, "_set_undumpable", lambda: seen.append(("undumpable", ())))
    for name, value in IDS.items():
        monkeypatch.setattr(os, name, lambda _value=value: _value)
    return seen


def test_as_job_user_switches_the_effective_ids_and_restores_uid_first(
    ids: list[tuple[str, Any]],
) -> None:
    with AS_JOB_USER():
        assert ids == [
            ("setresgid", (-1, 10001, -1)),
            ("setresuid", (-1, 10001, -1)),
            ("undumpable", ()),
        ]
    assert ids[3:] == [("setresuid", (-1, 0, -1)), ("setresgid", (-1, 0, -1)), ("undumpable", ())]
    ids.clear()
    with pytest.raises(KeyError), AS_JOB_USER():
        raise KeyError
    names = [name for name, _ in ids]
    assert names == ["setresgid", "setresuid", "undumpable", "setresuid", "setresgid", "undumpable"]


def test_as_job_user_raises_when_it_cannot_restore(
    ids: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def setresuid(*args: int) -> None:
        if args == (-1, 0, -1):
            raise PermissionError
        ids.append(("setresuid", args))

    monkeypatch.setattr(os, "setresuid", setresuid)
    with pytest.raises(PermissionError), AS_JOB_USER():
        pass
    assert ids[-2] == ("setresgid", (-1, 0, -1))  # attempted, too


def test_become_job_user_drops_groups_then_sets_gid_then_uid(ids: list[tuple[str, Any]]) -> None:
    BECOME_JOB_USER()
    assert ids == [
        ("setgroups", ([],)),
        ("setresgid", (10001, 10001, 10001)),
        ("setresuid", (10001, 10001, 10001)),
    ]


def test_preexec_writes_the_oom_bias_before_the_ids_change_and_the_cwd_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def opened(path: str, mode: str) -> Any:
        seen.append(f"open {path} {mode}")
        return mock.MagicMock()

    monkeypatch.setattr(resource, "setrlimit", lambda which, value: seen.append(f"limit {which}"))
    monkeypatch.setattr(runner, "open", opened, raising=False)
    monkeypatch.setattr(runner, "become_job_user", lambda: seen.append("ids"))
    monkeypatch.setattr(os, "chdir", lambda path: seen.append(f"chdir {path}"))
    runner._preexec([(resource.RLIMIT_CORE, (0, 0))], Path("/sandbox/work/sub"))()
    limit = f"limit {resource.RLIMIT_CORE}"
    oom = "open /proc/self/oom_score_adj w"
    assert seen == [limit, oom, "ids", "chdir /sandbox/work/sub"]


def test_preexec_fails_if_the_job_would_keep_the_runners_exemption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner, "_set_oom_score", mock.Mock(side_effect=PermissionError))
    with pytest.raises(PermissionError):
        runner._preexec([], Path("/"))()


@pytest.mark.usefixtures("container")
@pytest.mark.parametrize("argv", [["true"], ["/missing"]])
def test_the_runner_is_exempt_from_oom_kills_only_around_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    seen: list[object] = []
    real_spawn, real_collect = runner.spawn, runner.collect_outputs

    def spawn(*args: Any) -> runner.Process | runner.ExecFailed:
        seen.append("spawn")
        return real_spawn(*args)

    def collect(*args: Any) -> tuple[dict[str, str], list[str], list[str]]:
        seen.append("collect")
        return real_collect(*args)

    monkeypatch.setattr(runner, "spawn", spawn)
    monkeypatch.setattr(runner, "collect_outputs", collect)
    monkeypatch.setattr(runner, "_set_oom_score", seen.append)
    run_in_process(make_job(argv), tmp_path)
    assert seen == [-1000, "spawn", 0, "collect"]


def test_the_exemption_ends_when_the_job_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []
    monkeypatch.setattr(runner, "_set_oom_score", seen.append)
    monkeypatch.setattr(runner, "spawn", mock.Mock(side_effect=OSError))
    assert run_in_process(make_job(["true"]), tmp_path).error == "spawn_error"
    assert seen == [-1000, 0]


def test_the_exemption_ends_after_an_error_and_a_failure_to_end_it_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = mock.Mock()
    monkeypatch.setattr(runner, "_set_oom_score", scores)
    with pytest.raises(ValueError, match="inside"), runner.exempt_from_oom_kills():
        raise ValueError("inside")
    assert scores.call_args_list == [mock.call(-1000), mock.call(0)]
    scores.side_effect = [None, PermissionError]
    with pytest.raises(PermissionError), runner.exempt_from_oom_kills():
        pass


def test_without_the_capability_the_oom_score_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    scores = mock.Mock(side_effect=PermissionError)
    monkeypatch.setattr(runner, "_set_oom_score", scores)
    with runner.exempt_from_oom_kills():
        pass
    scores.assert_called_once_with(-1000)


@pytest.mark.parametrize(
    ("name", "value"),
    [("getresuid", (10001, 10001, 0)), ("getresgid", (0, 10001, 10001)), ("getgroups", [0])],
)
def test_become_job_user_checks_every_id(
    ids: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch, name: str, value: Any
) -> None:
    monkeypatch.setattr(os, name, lambda: value)
    with pytest.raises(RuntimeError, match="ids"):
        BECOME_JOB_USER()


@pytest.mark.usefixtures("container")
def test_the_process_limit_at_exec_is_a_sandbox_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # EAGAIN names argv[0] like an exec failure, but it is the sandbox's process limit.
    failing = mock.Mock(side_effect=OSError(errno.EAGAIN, "x", "true"))
    monkeypatch.setattr(subprocess, "Popen", failing)
    with pytest.raises(BlockingIOError):
        runner.spawn(runner.parse_job(make_job(["true"]).model_dump_json().encode()), tmp_path)
    assert run_in_process(make_job(["true"]), tmp_path).error == "spawn_error"


def test_serve_creates_job_owned_folders_as_root_and_accesses_them_as_the_job_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_user: JobUser
) -> None:
    real_mkdir, real_open = os.mkdir, os.open
    seen: list[str] = []

    def mkdir(path: Any, *args: Any, **kwargs: Any) -> None:
        seen.append(f"mkdir {job_user.inside}")
        real_mkdir(path, *args, **kwargs)

    def chown(path: Any, uid: int, gid: int) -> None:
        seen.append(f"chown {job_user.inside} {Path(path).name} {uid} {gid}")

    def opened(path: Any, *args: Any, **kwargs: Any) -> int:
        seen.append(f"open {job_user.inside}")
        return real_open(path, *args, **kwargs)

    def run_job(*args: Any, **kwargs: Any) -> dict[str, object]:
        seen.append(f"run {job_user.inside}")
        return {"ran": True}

    (root := tmp_path / "root").mkdir()
    monkeypatch.setattr(os, "mkdir", mkdir)
    monkeypatch.setattr(os, "chown", chown)
    monkeypatch.setattr(os, "open", opened)
    monkeypatch.setattr(runner, "run_job", run_job)
    job = make_job(["true"], files={"a/b": "x"})
    assert serve(root, job.model_dump_json().encode()) == {"ran": True}
    # The workspace's three folders and its fd; the file's folder, the folder fd and the file.
    assert seen == [
        "mkdir False",
        "chown False work 10001 10001",
        "mkdir False",
        "chown False tmp 10001 10001",
        "mkdir False",
        "chown False var-tmp 10001 10001",
        "open True",
        "mkdir True",
        *["open True"] * 2,
        "run False",
    ]
    assert (root / "work/a/b").read_text() == "x"


def test_serve_reports_a_folder_ownership_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "chown", mock.Mock(side_effect=PermissionError))
    (root := tmp_path / "root").mkdir()
    assert serve(root, make_job(["true"]).model_dump_json().encode())["error"] == "workspace_error"


@pytest.mark.usefixtures("container")
def test_run_job_spawns_as_root_and_collects_as_the_job_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_user: JobUser
) -> None:
    seen: list[str] = []
    real_spawn, real_collect = runner.spawn, runner.collect_outputs

    def spawn(*args: Any) -> runner.Process | runner.ExecFailed:
        seen.append(f"spawn {job_user.inside}")
        return real_spawn(*args)

    def collect(*args: Any) -> tuple[dict[str, str], list[str], list[str]]:
        seen.append(f"collect {job_user.inside}")
        return real_collect(*args)

    monkeypatch.setattr(runner, "spawn", spawn)
    monkeypatch.setattr(runner, "collect_outputs", collect)
    result = run_in_process(make_job(["sh", "-c", "echo x > o"], outputs=["o"]), tmp_path)
    assert (result.outputs, seen) == ({"o": "x\n"}, ["spawn False", "collect True"])


def test_kill_everything_kills_as_the_job_user(
    monkeypatch: pytest.MonkeyPatch, job_user: JobUser
) -> None:
    kills: list[tuple[int, int, bool]] = []
    monkeypatch.setattr(os, "getpid", lambda: 1)
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig, job_user.inside)))
    runner.kill_everything()
    assert kills == [(-1, signal.SIGKILL, True)]


@pytest.mark.parametrize("uids", [(1000, 1000, 1000), (0, 0, 1000), (1000, 0, 0)])
def test_main_replies_setup_error_unless_root(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], uids: tuple[int, ...]
) -> None:
    served = mock.Mock(return_value={"served": True})
    monkeypatch.setattr(os, "getpid", lambda: 1)
    monkeypatch.setattr(runner, "_set_undumpable", lambda: None)
    monkeypatch.setattr(runner, "serve", served)
    monkeypatch.setattr("sys.stdin", mock.Mock(buffer=io.BytesIO()))
    saved, umask = signal.getsignal(signal.SIGINT), os.umask(0o022)
    try:
        monkeypatch.setattr(os, "getresuid", lambda: (0, 0, 0))
        assert runner.main([]) == 0
        assert json.loads(capsys.readouterr().out) == {"served": True}
        monkeypatch.setattr(os, "getresuid", lambda: uids)
        assert runner.main([]) == 0
    finally:
        signal.signal(signal.SIGINT, saved)
        os.umask(umask)
    assert json.loads(capsys.readouterr().out)["error"] == "setup_error"
    assert served.call_count == 1
