"""Tests for redgreen_lm.sandbox.api."""

import json
from collections.abc import Sequence
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from redgreen_lm.common.hashing import content_id
from redgreen_lm.sandbox.api import (
    ENV_ALLOWLIST,
    MAX_ARGV,
    MAX_ARGV_BYTES,
    MAX_FILES,
    MAX_FILES_BYTES,
    MAX_OUTPUTS,
    Sandbox,
    SandboxJob,
    SandboxLimits,
    SandboxResult,
)

LIMITS = {
    "timeout_s": (30.0, 600.0),
    "cpu_s": (60, 1200),
    "memory_mb": (1024, 4096),
    "processes": (64, 256),
    "file_mb": (64, 512),
    "disk_mb": (256, 2048),
    "output_bytes": (1_048_576, 8_388_608),
    "output_file_bytes": (1_048_576, 8_388_608),
}


def job(**changes: Any) -> SandboxJob:
    fields: dict[str, Any] = {
        "image": "python3.12",
        "argv": ("python", "-m", "pytest", "-q", "tests/test_x.py"),
        "cwd": "repo",
        "files": {"repo/x.py": "def f():\n    return 1\n", "repo/tests/test_x.py": "pass\n"},
        "env": {"PYTHONHASHSEED": "0"},
        "outputs": ("repo/report.xml",),
    }
    return SandboxJob(**(fields | changes))


def result(**changes: Any) -> SandboxResult:
    fields: dict[str, Any] = {
        "job_id": job().job_id,
        "exit_code": 0,
        "duration_ms": 120.5,
        "outputs": {"repo/report.xml": "<testsuite/>"},
    }
    return SandboxResult(**(fields | changes))


def test_golden_job_id() -> None:
    # A change to this literal means the job schema or the hash rule changed.
    assert job().job_id == (
        "sha256:9638f6d6b68a100414688f2ec09f3bc4c938ee9d8f404aca34476960bbf74341"
    )


# Limits


def test_limit_defaults() -> None:
    limits = SandboxLimits()
    assert {name: getattr(limits, name) for name in LIMITS} == {
        name: default for name, (default, _) in LIMITS.items()
    }
    assert job().limits == limits


@pytest.mark.parametrize("name", LIMITS)
def test_limit_ceilings(name: str) -> None:
    ceiling = LIMITS[name][1]
    assert getattr(SandboxLimits.model_validate({name: ceiling}), name) == ceiling
    for bad in (ceiling + 1, 0, -1):
        with pytest.raises(ValidationError):
            SandboxLimits.model_validate({name: bad})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 600.001])
def test_bad_timeouts(value: float) -> None:
    with pytest.raises(ValidationError):
        SandboxLimits(timeout_s=value)


def test_limits_are_strict() -> None:
    with pytest.raises(ValidationError):
        SandboxLimits(cpu_s="60")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SandboxLimits(memory_mb=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SandboxLimits(network=True)  # type: ignore[call-arg]


@pytest.mark.parametrize("name", LIMITS)
def test_bool_limits_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        SandboxLimits.model_validate({name: True})


def test_int_and_float_timeout_hash_alike() -> None:
    whole = job(limits=SandboxLimits(timeout_s=30))
    assert whole.limits.timeout_s == 30.0
    assert whole.job_id == job(limits=SandboxLimits(timeout_s=30.0)).job_id == job().job_id


# Image


@pytest.mark.parametrize("image", ["python3.12", "node-22", "a", "x_y.z", "a" * 64])
def test_good_images(image: str) -> None:
    assert job(image=image).image == image


@pytest.mark.parametrize(
    "image",
    ["ubuntu:22.04", "docker.io/x", "x@sha256:" + "0" * 64, "Python", "", "a" * 65, "-x", ".x"],
)
def test_bad_images(image: str) -> None:
    with pytest.raises(ValidationError):
        job(image=image)


# argv


@pytest.mark.parametrize(
    "argv",
    [(), ("",), ("", "x"), ("python", "a\0b"), ("x",) * (MAX_ARGV + 1)],
)
def test_bad_argv(argv: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        job(argv=argv)


def test_argv_byte_cap() -> None:
    # Each argument counts its UTF-8 bytes and a terminating NUL: 2 + (MAX - 2) == MAX.
    assert job(argv=("x", "y" * (MAX_ARGV_BYTES - 3))).argv[1]
    assert len(job(argv=("x",) * MAX_ARGV).argv) == MAX_ARGV
    with pytest.raises(ValidationError, match="longer than"):
        job(argv=("x", "y" * (MAX_ARGV_BYTES - 2)))
    with pytest.raises(ValidationError, match="longer than"):
        job(argv=("x", "\u00e9" * (MAX_ARGV_BYTES // 2)))  # bytes, not characters


def test_bare_string_argv_rejected() -> None:
    with pytest.raises(ValidationError):
        job(argv="python -c x")
    with pytest.raises(ValidationError):
        SandboxJob.model_validate_json(json.dumps({"image": "py", "argv": "python -c x"}))


def test_argv_list_from_json() -> None:
    loaded = SandboxJob.model_validate_json(json.dumps({"image": "py", "argv": ["a", "b"]}))
    assert loaded.argv == ("a", "b")


def test_shell_string_is_one_argument() -> None:
    # Nothing splits argv: a shell-looking string stays one program name, run without a shell.
    assert job(argv=("sh -c 'x'",)).argv == ("sh -c 'x'",)
    assert job(argv=["echo", "a; rm -r b"]).argv == ("echo", "a; rm -r b")


def test_no_privileged_fields() -> None:
    for name in ("network", "mounts", "devices", "privileged", "user", "ports", "shell"):
        with pytest.raises(ValidationError, match="Extra inputs"):
            job(**{name: True})


# Files, cwd and outputs


BAD_PATHS = [
    *("/abs", "../a", "a/../b", "a\\b", "C:/a", "a\nb", "a\x00b", "a/", "./a", ""),
    *("a\x85b", "a\u202eb", "e\u0301", "x" * 256),
]


@pytest.mark.parametrize("path", BAD_PATHS)
def test_bad_paths(path: str) -> None:
    with pytest.raises(ValidationError):
        job(files={path: "x"})
    with pytest.raises(ValidationError):
        job(cwd=path)
    with pytest.raises(ValidationError):
        job(outputs=(path,))


def test_cwd_defaults_to_root() -> None:
    assert job(cwd=None).cwd is None
    assert "cwd" not in job(cwd=None).model_dump(exclude_none=True)


@pytest.mark.parametrize(
    "files", [{"a": "", "a/b": ""}, {"a/b": "", "a/b/c/d": ""}, {"a-b": "", "a": "", "a/b": ""}]
)
def test_file_directory_conflict(files: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="also a directory"):
        job(files=files)


def test_file_count_cap() -> None:
    assert len(job(files={f"f{n}": "" for n in range(MAX_FILES)}, cwd=None).files) == MAX_FILES
    with pytest.raises(ValidationError):
        job(files={f"f{n}": "" for n in range(MAX_FILES + 1)})


@pytest.mark.parametrize("cwd", ["repo/x.py", "repo/x.py/sub"])
def test_cwd_must_not_be_a_file(cwd: str) -> None:
    with pytest.raises(ValidationError, match="is a file or beneath one"):
        job(cwd=cwd)


def test_cwd_beside_files_accepted() -> None:
    assert job(cwd="repo/x").cwd == "repo/x"
    assert job(cwd="repo/tests").cwd == "repo/tests"


def test_sibling_files_accepted() -> None:
    files = {"a": "", "a-b": "", "ab/c": "", "b/a": ""}
    assert job(files=files).files == files


def test_files_size_cap() -> None:
    half = MAX_FILES_BYTES // 2
    assert job(files={"a": "x" * half, "b": "x" * half}).files
    with pytest.raises(ValidationError, match="larger than"):
        job(files={"a": "x" * half, "b": "x" * (half + 1)})
    with pytest.raises(ValidationError, match="larger than"):
        job(files={"a": "\u00e9" * (half + 1)})  # counted in encoded bytes, not characters


@pytest.mark.parametrize(
    "changes",
    [{"files": {"a": "\ud800"}}, {"argv": ("x", "\udfff")}, {"env": {"LANG": "\ud800"}}],
)
def test_lone_surrogates_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="not valid UTF-8"):
        job(**changes)


def test_outputs_caps() -> None:
    with pytest.raises(ValidationError, match="outputs must be unique"):
        job(outputs=["a", "a"])
    assert len(job(outputs=[f"o{n}" for n in range(MAX_OUTPUTS)]).outputs) == MAX_OUTPUTS
    with pytest.raises(ValidationError):
        job(outputs=[f"o{n}" for n in range(MAX_OUTPUTS + 1)])


# Environment


@pytest.mark.parametrize("name", sorted(ENV_ALLOWLIST))
def test_allowed_env(name: str) -> None:
    assert job(env={name: "1"}).env == {name: "1"}


@pytest.mark.parametrize("name", ["PATH", "HOME", "LD_PRELOAD", "ACME_KEY", "lang", ""])
def test_disallowed_env(name: str) -> None:
    with pytest.raises(ValidationError, match="not allowed"):
        job(env={name: "1"})


GOOD_ENV = [
    *(("LANG", v) for v in ("C.UTF-8", "en_US.UTF-8", "de_DE@euro", "x" * 64)),
    *(("LC_ALL", v) for v in ("C", "POSIX")),
    *(("TZ", v) for v in ("UTC", "Europe/Berlin", "America/Argentina/Salta", "Etc/GMT+5")),
    *(("PYTHONHASHSEED", v) for v in ("random", "0", "42", "4294967295")),
    *((name, v) for name in ("PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED") for v in "01"),
]
BAD_ENV = [
    *(("LANG", v) for v in ("", "C\nX=1", "/usr/lib/locale/x", "../x", "a b", "x" * 65, "a\0b")),
    *(("LC_ALL", v) for v in (".", "..", "-", ".x", "@x")),
    *(("TZ", v) for v in (":/etc/localtime", ":UTC", "/UTC", "../x", "a/../b", "a/b/c/d", "")),
    *(("TZ", v) for v in ("UTC\n", "Europe/", "a//b", "..", "x" * 33)),
    *(("PYTHONHASHSEED", v) for v in ("4294967296", "99999999999", "-1", "01", "x", " 1", "")),
    *(("PYTHONUNBUFFERED", v) for v in ("2", "true", "1\n", "")),
]


@pytest.mark.parametrize(("name", "value"), GOOD_ENV)
def test_good_env_values(name: str, value: str) -> None:
    assert job(env={name: value}).env == {name: value}


@pytest.mark.parametrize(("name", "value"), BAD_ENV)
def test_bad_env_values(name: str, value: str) -> None:
    with pytest.raises(ValidationError, match="not allowed"):
        job(env={name: value})


# Hashing and round trips


def test_job_round_trip_and_hash() -> None:
    original = job()
    loaded = SandboxJob.model_validate_json(original.model_dump_json())
    assert loaded == original
    assert hash(loaded) == hash(original) == hash(original.job_id)
    assert len({original, loaded}) == 1
    assert original.job_id == content_id(original.model_dump(mode="json", exclude_none=True))


@pytest.mark.parametrize(
    "changes",
    [
        {"image": "python3.13"},
        {"argv": ("python", "-m", "pytest")},
        {"cwd": None},
        {"cwd": "repo/tests"},
        {"files": {"repo/x.py": "def f():\n    return 2\n"}},
        {"env": {}},
        {"env": {"PYTHONHASHSEED": "1"}},
        {"outputs": ()},
        {"limits": SandboxLimits(timeout_s=31)},
        {"limits": SandboxLimits(disk_mb=512)},
        {"limits": SandboxLimits(output_file_bytes=1)},
    ],
)
def test_job_id_changes_with_every_field(changes: dict[str, Any]) -> None:
    assert job(**changes).job_id != job().job_id


def test_job_is_frozen() -> None:
    with pytest.raises(ValidationError):
        job().image = "other"


def test_mutated_job_fails_revalidation() -> None:
    # Dict fields cannot be frozen; sandboxes re-validate every job from its JSON.
    mutated = job()
    validated_id = mutated.job_id
    mutated.env["LD_PRELOAD"] = "x"
    assert mutated.job_id == validated_id  # the id still describes the validated content
    with pytest.raises(ValidationError, match="not allowed"):
        SandboxJob.model_validate_json(mutated.model_dump_json())


def test_result_round_trip() -> None:
    original = result(stdout="ok", missing_outputs=["repo/other.xml"])
    loaded = SandboxResult.model_validate_json(original.model_dump_json())
    assert loaded == original
    assert loaded.missing_outputs == ("repo/other.xml",)


# Results


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"error": "worker lost", "exit_code": 0}, "no exit_code or signal"),
        ({"error": "worker lost", "exit_code": None, "signal": 9}, "no exit_code or signal"),
        ({"error": "worker lost", "exit_code": None, "timed_out": True}, "neither timed_out"),
        ({"error": "worker lost", "exit_code": None, "oom_killed": True}, "neither timed_out"),
        ({"exit_code": None}, "exactly one of exit_code and signal"),
        ({"signal": 9}, "exactly one of exit_code and signal"),
        (
            {"exit_code": None, "signal": 9, "timed_out": True, "oom_killed": True},
            "both timed_out and oom_killed",
        ),
        ({"missing_outputs": ("repo/report.xml",)}, "both collected and missing"),
        ({"missing_outputs": ("b", "b")}, "missing_outputs must be unique"),
        ({"outputs_truncated": ("repo/report.xml",) * 2}, "outputs_truncated must be unique"),
        ({"outputs_truncated": ("other",)}, "must name collected outputs"),
        ({"stdout": "\ud800"}, "not valid UTF-8"),
        ({"outputs": {"a": "\udfff"}}, "not valid UTF-8"),
    ],
)
def test_bad_results(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        result(**changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"exit_code": 256}, "less than or equal"),
        ({"exit_code": -1}, "greater than or equal"),
        ({"exit_code": None, "signal": 0}, "greater than or equal"),
        ({"exit_code": None, "signal": 65}, "less than or equal"),
        ({"error": ""}, "at least 1 character"),
        ({"duration_ms": -1.0}, "greater than or equal"),
        ({"job_id": "abc"}, "should match pattern"),
        ({"outputs": {"/abs": ""}}, "not a normalised"),
        ({"outputs": {f"o{n}": "" for n in range(MAX_OUTPUTS + 1)}}, "at most"),
        ({"missing_outputs": [f"o{n}" for n in range(MAX_OUTPUTS + 1)]}, "at most"),
    ],
)
def test_result_field_ranges(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        result(**changes)


def test_good_results() -> None:
    assert result().ok
    assert not result(exit_code=1).ok
    assert not result(exit_code=None, signal=11).ok
    assert not result(exit_code=None, signal=9, timed_out=True, stdout_truncated=True).ok
    assert not result(exit_code=None, signal=9, oom_killed=True).ok
    # The flags describe the job; exit_code describes argv[0], which may have exited first.
    assert not result(exit_code=0, timed_out=True).ok
    assert not result(exit_code=0, oom_killed=True).ok
    truncated = result(outputs_truncated=["repo/report.xml"])
    assert truncated.ok
    assert truncated.answers(job())
    failed = result(exit_code=None, error="could not start", outputs={})
    assert not failed.ok
    assert not failed.answers(job())  # even a sandbox error accounts for every output
    lost = result(
        exit_code=None, error="worker lost", outputs={}, missing_outputs=["repo/report.xml"]
    )
    assert lost.answers(job())


def test_answers() -> None:
    assert result().answers(job())
    split = result(outputs={}, missing_outputs=["repo/report.xml"])
    assert split.answers(job())
    assert not result().answers(job(image="other"))
    assert not result(outputs={}).answers(job())
    assert not result().answers(job(outputs=("repo/report.xml", "repo/log.txt")))
    assert not result(outputs={"repo/report.xml": "", "extra": ""}).answers(job())


@given(
    error=st.sampled_from([None, "worker lost"]),
    exit_code=st.one_of(st.none(), st.integers(0, 255)),
    signal=st.one_of(st.none(), st.integers(1, 64)),
    timed_out=st.booleans(),
    oom_killed=st.booleans(),
)
def test_result_rules_property(
    error: str | None, exit_code: int | None, signal: int | None, timed_out: bool, oom_killed: bool
) -> None:
    fields = {
        "error": error,
        "exit_code": exit_code,
        "signal": signal,
        "timed_out": timed_out,
        "oom_killed": oom_killed,
    }
    if error is not None:
        valid = exit_code is None and signal is None and not timed_out and not oom_killed
    else:
        valid = (exit_code is None) != (signal is None)
        valid = valid and not (timed_out and oom_killed)
    if not valid:
        with pytest.raises(ValidationError):
            result(**fields)
        return
    built = result(**fields)
    assert built.ok == (error is None and exit_code == 0 and not timed_out and not oom_killed)
    assert SandboxResult.model_validate_json(built.model_dump_json()) == built


# Protocol


class FakeSandbox:
    """Answers every job with exit code 0 and every requested output missing."""

    def run(self, jobs: Sequence[SandboxJob]) -> list[SandboxResult]:
        return [
            SandboxResult(
                job_id=each.job_id, exit_code=0, duration_ms=0.0, missing_outputs=each.outputs
            )
            for each in jobs
        ]


def test_fake_sandbox_satisfies_protocol() -> None:
    sandbox = FakeSandbox()
    assert isinstance(sandbox, Sandbox)
    assert not isinstance(object(), Sandbox)
    jobs = [job(), job(), job(image="other")]
    results = sandbox.run(jobs)
    assert [each.answers(j) for each, j in zip(results, jobs, strict=True)] == [True] * 3


# Copies and the disk quota


def test_model_copy_with_update_revalidates_and_recomputes_the_id() -> None:
    original = job()
    changed = original.model_copy(update={"argv": ("python", "-V")})
    assert changed.job_id == job(argv=("python", "-V")).job_id != original.job_id
    assert not result().model_copy(update={"job_id": changed.job_id}).answers(original)
    with pytest.raises(ValidationError, match="not allowed"):
        original.model_copy(update={"env": {"LD_PRELOAD": "x"}})
    with pytest.raises(ValidationError, match="both collected and missing"):
        result().model_copy(update={"missing_outputs": ("repo/report.xml",)})


@pytest.mark.parametrize("deep", [False, True])
def test_model_copy_without_update_keeps_the_id(deep: bool) -> None:
    original = job()
    copied = original.model_copy(deep=deep)
    assert copied == original
    assert copied.job_id == original.job_id


def test_files_must_fit_the_disk_quota() -> None:
    one_mib = {"a": "x" * 1_048_576}
    assert job(files=one_mib, cwd=None, limits=SandboxLimits(disk_mb=1)).files == one_mib
    with pytest.raises(ValidationError, match="disk quota"):
        job(files={"a": "x" * 1_048_577}, cwd=None, limits=SandboxLimits(disk_mb=1))


def test_limits_copy_cannot_pass_a_ceiling() -> None:
    with pytest.raises(ValidationError, match="less than or equal"):
        SandboxLimits().model_copy(update={"timeout_s": 10_000.0})
