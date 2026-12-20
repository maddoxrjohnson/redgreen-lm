"""A stand-in for the docker CLI: logs each call and answers ``run`` by the job's argv[0]."""

import json
import os
import signal
import sys
import time
from pathlib import Path


def reply(job: dict[str, object], stdout: object = "", **fields: object) -> str:
    base = {"exit_code": 0, "stdout": stdout, "duration_ms": 1.5}
    return json.dumps({**base, "missing_outputs": job["outputs"], **fields})


def answer(job: dict[str, object], mode: str, oom: Path, name: str) -> bytes:
    """The reply bytes of ``mode``; ``exact`` and ``huge`` give a valid reply of argv[1] bytes."""
    if mode == "flagged":  # Docker's flag set, but the runner did not end by SIGKILL
        oom.touch()
        sys.exit(1)
    if mode == "killed":  # SIGKILL without the flag: Docker missed the kernel's event
        sys.exit(137)
    if mode == "terminated":  # SIGTERM, which only the host can send, without the flag
        sys.exit(143)
    if mode == "client-killed":  # the docker client itself ended by SIGKILL
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "exit-125":
        sys.exit(125)
    if mode == "flood":
        for _ in range(64):
            sys.stdout.buffer.write(b"x" * 65_536)
        return b""
    if mode in ("exact", "huge"):
        size = int(job["argv"][1])  # type: ignore[index]
        return (reply(job, "x" * (size - 1 - len(reply(job)))) + "\n").encode()
    if mode == "not-utf8":
        return b'{"exit_code": 0, "duration_ms": 1, "missing_outputs": ["a"], "stdout": "\xff"}\n'
    line = reply(job, "hi")
    return {
        "ok": line + "\n",
        "nap": line + "\n",
        "echo": reply(job, json.dumps(job["files"])) + "\n",
        "whoami": reply(job, name) + "\n",
        "garbage": "not json\n",
        "list": "[1]\n",
        "two-lines": line.replace(", ", ",\n", 1) + "\n",  # valid JSON over two lines
        "no-newline": line,
        "trailing": line + "\n ",
        "with-job-id": reply(job, job_id="sha256:" + "0" * 64) + "\n",
        "extra-key": reply(job, pid=1) + "\n",
        "wrong-outputs": reply(job, missing_outputs=[]) + "\n",
        "invalid": reply(job, signal=9) + "\n",
        "str-exit-code": reply(job, exit_code="0") + "\n",
        "int-timed-out": reply(job, timed_out=0) + "\n",
        "int-stdout": reply(job, stdout=5) + "\n",
        "bool-duration": reply(job, duration_ms=True) + "\n",
        "bad-job": json.dumps({"error": "bad_job", "duration_ms": 0.5}) + "\n",
        "no-outputs": json.dumps({"exit_code": 0, "duration_ms": 1}) + "\n",
        "error-listed": json.dumps({"error": "x", "duration_ms": 1, "missing_outputs": []}) + "\n",
        "silent-exit": "",
    }[mode].encode()


def main() -> None:
    args = sys.argv[1:]
    log = Path(os.environ["FAKE_DOCKER_LOG"])
    with log.open("a") as file:
        file.write(json.dumps(args) + "\n")
    oom = log.parent / f"{args[3] if args[0] == 'run' else args[-1]}.oom"
    if args[0] == "ps":
        print(os.environ.get("FAKE_DOCKER_PS", ""))
    elif args[0] == "info":
        found = os.environ.get("FAKE_DOCKER_INFO", "")
        print(found.removeprefix("!"))
        sys.exit(found.startswith("!"))
    elif args[0] == "inspect":
        print("true" if oom.exists() else "false", flush=True)
        sys.exit(os.environ.get("FAKE_DOCKER_INSPECT") == "fail")
    elif args[0] == "run":
        if os.environ.get("FAKE_DOCKER_RUN") == "no-read":
            time.sleep(60)
        if os.environ.get("FAKE_DOCKER_RUN") == "partial-read":
            os.read(0, 8192)
            time.sleep(60)
        if os.environ.get("FAKE_DOCKER_RUN") == "exit":
            sys.exit(1)
        job = json.loads(sys.stdin.buffer.readline())
        if job["argv"][0] == "hang":
            time.sleep(60)
        if job["argv"][0] == "nap":
            time.sleep(1)
            with log.open("a") as file:
                file.write(json.dumps(["woke", args[3]]) + "\n")
        sys.stdout.buffer.write(answer(job, job["argv"][0], oom, args[3]))


if __name__ == "__main__":
    main()
