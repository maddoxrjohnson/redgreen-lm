"""Error paths, configuration errors and edge cases of the repository guard.

Most tests run the guard as a subprocess in a temporary repository. The ones that need to
reach a branch no command line can (a failing gitleaks, a broken install source, an
unexpected exception) load the script as a module and call it in-process.
"""

from __future__ import annotations

import argparse
import codecs
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    IDENTITY_EMAIL,
    REPO_ROOT,
    ZERO,
    Repo,
    clean_env,
    commit_unchecked,
    fake_aws_key,
    fake_email,
    fake_gitleaks_only_token,
    fake_home_path,
    load_guard_module,
    output,
)

POLICY_TEXT = (REPO_ROOT / "tools" / "guard" / "policy.toml").read_text(encoding="utf-8")
# Several cases below append [[secret]] entries or [exempt] rules to the policy text; that
# works only while [exempt] is its last table.
assert POLICY_TEXT.rstrip().endswith("[exempt]"), "the policy must end with [exempt]"
SECRET_ENTRIES = len(tomllib.loads(POLICY_TEXT)["secret"])


def runner_home_path() -> str:
    return "/" + "home" + "/" + "runner" + "/work/app"


@pytest.fixture
def guard() -> types.ModuleType:
    return load_guard_module()


@pytest.fixture
def scanner(guard: types.ModuleType) -> Any:
    return guard.Scanner(guard.load_policy(), ())


def push_stdin(*lines: tuple[str, str, str]) -> str:
    """Build pre-push input from (local oid, remote ref, remote oid) tuples."""
    return "".join(f"{ref} {local} {ref} {remote}\n" for local, ref, remote in lines)


def tool_dir(tmp_path: Path, gitleaks_script: str | None = None) -> Path:
    """A directory holding only git and, optionally, a stand-in gitleaks script."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = shutil.which("git")
    assert git is not None
    os.symlink(git, bin_dir / "git")
    if gitleaks_script is not None:
        script = bin_dir / "gitleaks"
        script.write_text("#!/bin/sh\n" + gitleaks_script, encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return bin_dir


# Writes the JSON in $REPORT to the --report-path argument of the stand-in gitleaks.
WRITE_REPORT = (
    'for arg in "$@"; do case "$arg" in --report-path=*) report="${arg#--report-path=}";; '
    "esac; done\n"
)


# ------------------------------------------------------------------------- policy


def policy_error(guard: types.ModuleType, tmp_path: Path, text: str) -> str:
    path = tmp_path / "policy.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(guard.GuardError) as info:
        guard.load_policy(path)
    return str(info.value)


def test_missing_policy_file_is_a_guard_error(guard: types.ModuleType, tmp_path: Path) -> None:
    with pytest.raises(guard.GuardError, match=r"cannot load policy nope\.toml"):
        guard.load_policy(tmp_path / "nope.toml")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("this is = = not toml\n", "cannot load policy"),
        (POLICY_TEXT.replace("[limits]", "[other]", 1), "missing table [limits]"),
        (POLICY_TEXT + '\n[[secret]]\nname = "bad"\npattern = "("\n', "not a valid regex"),
        (POLICY_TEXT + '\n[[secret]]\nname = "bad"\npattern = ""\n', "non-empty string"),
        (
            POLICY_TEXT + '\n[[secret]]\npattern = "x"\n',
            f"entry {SECRET_ENTRIES} needs name and pattern",
        ),
        (
            POLICY_TEXT.replace(
                'binary_allow_globs = ["*.png", "*.gif"]', "binary_allow_globs = 1"
            ),
            "binary_allow_globs must be a list of non-empty strings",
        ),
        (
            POLICY_TEXT.replace("max_file_bytes = 1048576", "max_file_bytes = 0"),
            "max_file_bytes must be a positive integer",
        ),
        (
            POLICY_TEXT.replace("max_file_bytes = 1048576", "max_file_bytes = true"),
            "max_file_bytes must be a positive integer",
        ),
        (POLICY_TEXT + 'not-a-rule = ["x"]\n', "unknown rule id in [exempt]: not-a-rule"),
    ],
    ids=[
        "invalid-toml",
        "missing-table",
        "bad-regex",
        "empty-pattern",
        "entry-without-name",
        "bad-string-list",
        "zero-limit",
        "boolean-limit",
        "unknown-exempt-rule",
    ],
)
def test_malformed_policy_is_rejected(
    guard: types.ModuleType, tmp_path: Path, text: str, message: str
) -> None:
    assert text != POLICY_TEXT
    assert message in policy_error(guard, tmp_path, text)


def test_policy_without_secret_entries_is_rejected(guard: types.ModuleType, tmp_path: Path) -> None:
    lines = POLICY_TEXT.split("\n")
    kept = []
    skip = 0
    for line in lines:
        if line == "[[secret]]":
            skip = 3
        if skip:
            skip -= 1
            continue
        kept.append(line)
    text = "\n".join(kept)
    assert "[[secret]]" not in text
    assert "missing [[secret]] entries" in policy_error(guard, tmp_path, text)


def test_exempt_rule_skips_matching_paths_only(guard: types.ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    path.write_text(POLICY_TEXT + 'forbidden-name = ["src/fixtures/*.pem"]\n', encoding="utf-8")
    policy = guard.load_policy(path)
    assert policy.exempt == {"forbidden-name": ("src/fixtures/*.pem",)}
    scanner = guard.Scanner(policy, ())
    scanner.check_path("src/fixtures/a.pem", "100644", 10)
    assert scanner.violations == []
    scanner.check_path("src/other/a.pem", "100644", 10)
    assert [v[0] for v in scanner.violations] == ["forbidden-name"]


# A term with letters outside Latin-1.
WIDE_TERM = "\u017c\u00f3\u0142w" + "-codename"


@pytest.mark.parametrize(
    ("rule", "path", "content"),
    [
        ("large-file", "src/big.cfg", b"x = 1\n" * 200_000),
        ("binary", "src/data.bin", b"\0\x01\x02\n"),
        ("symlink", "src/link", None),
    ],
)
def test_exempt_rule_leaves_the_content_rules_on(
    repo: Repo, tmp_path: Path, rule: str, path: str, content: bytes | None
) -> None:
    tools = repo.git_dir() / "repo-guard" / "guard"
    (tools / "policy.toml").write_text(POLICY_TEXT + f'{rule} = ["{path}"]\n', encoding="utf-8")
    terms = tmp_path / "terms.list"
    terms.write_text(f"{WIDE_TERM}\n", encoding="utf-8")
    line = f"{WIDE_TERM} {fake_email()} {fake_gitleaks_only_token()}"
    if content is None:
        (repo.path / "src").mkdir()
        (repo.path / path).symlink_to(line)
        commit_unchecked(repo, {"src/a.py": "x = 1\n"})
        repo.git("add", "-f", "--", path)
        repo.git("commit", "-q", "--no-verify", "-m", "feat: x")
    else:
        commit_unchecked(repo, {path: content + line.encode() + b"\n"})
    command = [sys.executable, "-I", str(tools / "repo_guard.py"), "tree"]
    proc = repo.run(command, env=terms_env(repo, terms))
    assert proc.returncode == 1, output(proc)
    for expected in ("private-term", "personal-data", "gitleaks"):
        assert f"{expected}: {path}:" in proc.stderr, output(proc)
    assert f"{rule}: " not in proc.stderr
    assert WIDE_TERM not in output(proc)


# ----------------------------------------------------------------- path rules


@pytest.mark.parametrize(
    ("path", "mode", "size", "rule", "reason"),
    [
        ("secret_dir/a.py", "100644", 1, "top-level", "not allowlisted"),
        ("docs/unlisted.md", "100644", 1, "docs", "not in docs_allow"),
        ("src/.hidden/a.py", "100644", 1, "dot-path", "hidden path component"),
        ("src/notes.md", "100644", 1, "prose", "prose file outside"),
        ("src/ID_RSA.pub", "100644", 1, "forbidden-name", "looks like a key"),
        ("src/link", "120000", 1, "symlink", "symbolic links"),
        ("src/module", "160000", None, "submodule", "submodules"),
        ("src/big.cfg", "100644", 5_000_000, "large-file", "5000000 bytes exceeds"),
    ],
)
def test_path_rules_report_the_rule_and_reason(
    scanner: Any, path: str, mode: str, size: int | None, rule: str, reason: str
) -> None:
    scanner.check_path(path, mode, size)
    lines = scanner.format_violations()
    assert any(line.startswith(f"{rule}: {path}: ") and reason in line for line in lines), lines


def test_file_of_exactly_the_size_limit_passes(scanner: Any) -> None:
    limit = scanner.policy.max_file_bytes
    scanner.check_path("src/a.dat", "100644", limit)
    assert scanner.violations == []
    scanner.check_path("src/a.dat", "100644", limit + 1)
    assert [v[0] for v in scanner.violations] == ["large-file"]


def test_many_findings_are_reported_once_each_and_quickly(scanner: Any) -> None:
    start = time.monotonic()
    for _ in range(2):
        for number in range(40_000):
            scanner.report("secret", "src/a.py", "possible key", "src/a.py", number)
    assert time.monotonic() - start < 5.0
    assert len(scanner.violations) == 40_000


def test_format_characters_are_escaped(guard: types.ModuleType) -> None:
    text = "a\u202eb\u200bc\u2028d\n\x1b[0m"
    assert guard.escape_control(text) == "a\\u202eb\\u200bc\\u2028d\\x0a\\x1b[0m"


def test_longest_hidden_name_is_replaced_first(guard: types.ModuleType, scanner: Any) -> None:
    for name in ("abc", "abc/def"):
        scanner.hide(guard.NameItem(name, "path"))
    assert scanner.redact("abc/def") == "<hidden path, 7 characters>"


def test_allowlisted_large_file_and_hidden_names_pass(scanner: Any) -> None:
    scanner.check_path("uv.lock", "100644", 5_000_000)
    for path in (".github/workflows/ci.yml", "src/.gitkeep"):
        scanner.check_path(path, "100644", 1)
    assert scanner.violations == []


# ------------------------------------------------------------ name and identity


def test_names_with_allowed_values_pass_and_other_values_fail(scanner: Any) -> None:
    scanner.check_name("ref", "", "ref name")
    scanner.check_name("ref a", "owner" + "@" + "example.org", "ref name")
    scanner.check_name("ref b", runner_home_path(), "ref name")
    assert scanner.violations == []
    scanner.check_name("ref c", fake_email(), "ref name")
    scanner.check_name("ref d", fake_home_path(), "ref name")
    lines = scanner.format_violations()
    assert "personal-data: ref c: e-mail address in ref name" in lines
    assert "personal-data: ref d: home-directory path in ref name" in lines


def test_same_name_in_the_same_place_is_queued_once(scanner: Any) -> None:
    scanner.check_name("ref a", "feature/x", "ref name")
    scanner.check_name("ref a", "feature/x", "ref name")
    scanner.check_name("ref b", "feature/x", "ref name")
    (item,) = scanner.names.values()
    assert [target.label for target in item.targets] == ["ref a", "ref b"]


def test_identity_rules(guard: types.ModuleType) -> None:
    term = guard.PrivateTerm("terms line 1", guard.re.compile("greenheron", guard.re.IGNORECASE))
    scanner = guard.Scanner(guard.load_policy(), (term,))
    scanner.check_identity("author", "no angle brackets here")
    scanner.check_identity("committer", "Jane <jane" + "@" + "example.com> 1700000000 +0000")
    scanner.check_identity("tagger", "Jane <greenheron" + "@" + "example.com> 1700000000 +0000")
    scanner.check_identity("ok", f"Jane <{IDENTITY_EMAIL}> 1700000000 +0000")
    lines = scanner.format_violations()
    assert "identity: author: malformed identity" in lines
    assert "identity: committer: e-mail is not an allowed no-reply address" in lines
    assert "private-term: tagger: identity matches terms line 1" in lines
    assert not any(line.startswith("identity: ok") for line in lines)
    assert "greenheron" not in "\n".join(lines)


@pytest.mark.parametrize(
    ("tail", "passes"),
    [
        ("", True),
        (" 1700000000 +0000", True),
        (" 0 -0330", True),
        (" 1700000000 +0000\n", True),
        (" 1700000000", False),
        (" 1700000000 +0000 more", False),
        (" more 1700000000 +0000", False),
        (" 1700000000 +0000\nmore", False),
        (" " + "4" * 16 + " +0000", False),
        ("1700000000 +0000", False),
    ],
)
def test_only_a_date_may_follow_an_identity(scanner: Any, tail: str, passes: bool) -> None:
    scanner.check_identity("author", f"Jane <{IDENTITY_EMAIL}>{tail}")
    expected = [] if passes else ["identity: author: malformed identity"]
    assert scanner.format_violations() == expected


@pytest.mark.parametrize("name", ["Jane <jane@desk> ", "Jane <jane@desk>", "<Jane Doe> "])
def test_an_identity_has_one_address(scanner: Any, name: str) -> None:
    scanner.check_identity("author", f"{name}<{IDENTITY_EMAIL}> 1700000000 +0000")
    assert scanner.format_violations() == ["identity: author: malformed identity"]


@pytest.mark.parametrize("key", ["author", "committer", "tagger", "tag"])
def test_nul_byte_in_a_header_is_rejected(scanner: Any, key: str) -> None:
    scanner.check_headers("object", {key: ["\0".join("Jane")]}, (key,))
    assert scanner.format_violations() == [f"object-header: object: malformed {key} header"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le", "utf-16-be", "utf-32-le"])
def test_nul_characters_do_not_split_wide_text(guard: types.ModuleType, encoding: str) -> None:
    data = "\0".join(WIDE_TERM).encode(encoding)
    assert any(WIDE_TERM in view for view in guard.message_views(data))


# ---------------------------------------------------------------- scanner basics


def test_identical_formatted_violations_are_listed_once(scanner: Any) -> None:
    scanner.report("secret", "file:3", "possible token")
    scanner.report("secret", "file", "possible token", None, 3)
    assert len(scanner.violations) == 2
    assert scanner.format_violations() == ["secret: file:3: possible token"]


def test_text_and_views_are_queued_without_duplicate_targets(guard: types.ModuleType) -> None:
    scanner = guard.Scanner(guard.load_policy(), ())
    target = guard.Target("message")
    scanner.add_text("k", "body", target)
    scanner.add_text("k", "body", target)
    assert scanner.items["k"].targets == [target]
    scanner.add_views("v", ("first", "second"), target)
    assert sorted(item.text for item in scanner.items.values()) == ["body", "first", "second"]


# ------------------------------------------------------------- decoding helpers


def test_decoding_falls_back_to_latin1_and_keeps_both_views(guard: types.ModuleType) -> None:
    data = b"caf\xe9 \xe2\x82\xac"
    assert guard.decode_text(data) == "caf\xe9 \xe2\x82\xac"
    views = guard.text_views(data)
    assert len(views) == 2
    assert views[0] == "caf\ufffd \u20ac"
    assert views[1] == "caf\xe9 \xe2\x82\xac"
    assert guard.text_views(b"plain") == ("plain",)


@pytest.mark.parametrize(
    "data",
    [
        "hello wide".encode("utf-16"),
        "hello wide".encode("utf-32"),
        "hello wide".encode("utf-16-le"),
        "hello wide".encode("utf-32-be"),
    ],
    ids=["utf16-bom", "utf32-bom", "utf16-le", "utf32-be"],
)
def test_wide_text_is_decoded_for_scanning(guard: types.ModuleType, data: bytes) -> None:
    views = guard.decode_blob(data)
    assert views is not None
    assert views[0] == "hello wide"
    assert views[1].endswith("hello wide")


def test_wide_text_mixed_with_utf8_is_decoded_as_both(guard: types.ModuleType) -> None:
    data = ("plain text " * 30).encode("utf-16-le") + WIDE_TERM.encode()
    views = guard.decode_blob(data)
    assert views is not None
    assert any(WIDE_TERM in view for view in views)


def scanned(
    guard: types.ModuleType, monkeypatch: pytest.MonkeyPatch, path: str, data: bytes
) -> Any:
    """Return a scanner that has queued one file, without a repository."""
    entry = guard.Entry(path=path, mode="100644", oid="1" * 40)
    monkeypatch.setattr(guard, "object_sizes", lambda oids: {entry.oid: len(data)})
    monkeypatch.setattr(guard, "read_objects", lambda oids: {entry.oid: data})
    scanner = guard.Scanner(guard.load_policy(), guard.parse_private_terms(WIDE_TERM))
    scanner.scan_entries([entry])
    return scanner


@pytest.mark.parametrize(
    ("path", "start"),
    [
        ("src/a.gif", b"GIF89a\1\0\1\0\0\0\0" + "\u00e9".encode()),
        ("src/a.py", ("plain text " * 30).encode("utf-16-le") + "\u00e9".encode()),
    ],
)
def test_a_key_after_an_accented_letter_is_found_beside_nul_bytes(
    guard: types.ModuleType, monkeypatch: pytest.MonkeyPatch, path: str, start: bytes
) -> None:
    data = start + fake_aws_key().encode() + b"  "
    scanner = scanned(guard, monkeypatch, path, data)
    found = [scanner.check_text(item.text) for item in scanner.items.values()]
    assert any(rule == "secret" for findings in found for rule, _, _ in findings)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le"])
def test_images_are_checked_for_terms_outside_latin1(
    guard: types.ModuleType, monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    data = b"\x89PNG\r\n\x1a\n\0\0\0\r" + WIDE_TERM.encode(encoding)
    scanner = scanned(guard, monkeypatch, "src/logo.png", data)
    found = [scanner.check_text(item.text) for item in scanner.items.values()]
    assert any(rule == "private-term" for findings in found for rule, _, _ in findings)


def test_binary_and_broken_wide_blobs(guard: types.ModuleType) -> None:
    assert guard.decode_blob(bytes([0, 159, 146, 150, 0, 255, 254, 253])) is None
    assert guard.decode_blob(b"\0" * 64) is None
    # A UTF-16 byte-order mark followed by an odd number of bytes is not wide text, and
    # without a NUL byte it is scanned as plain text instead.
    assert guard.decode_blob(b"\xff\xfeabc") == guard.text_views(b"\xff\xfeabc")
    assert guard.nul_free_views(b"a\0b") == ("a\0b", "ab")
    assert guard.nul_free_views(b"ab") == ("ab",)


def leaking_text() -> str:
    """Four lines that each break one rule; the private term is not Latin-1 text."""
    trailer = "Co-authored" + "-by: Someone"
    return f"{trailer}\nkey {fake_aws_key()}\nowner {fake_email()}\nabout {WIDE_TERM}\n"


def run_on_bytes(repo: Repo, how: str, data: bytes, terms: Path) -> tuple[int, str]:
    """Check bytes as free text, a message file or the message of a commit or tag object."""
    terms.write_text(WIDE_TERM + "\n", encoding="utf-8")
    args = [how]
    if how == "message":
        args.append(str(repo.write("MSG", data)))
    elif how in ("commit", "tag"):
        head = commit_unchecked(repo, {"src/a.py": "x = 1\n"})
        ident = f"Guard Tester <{IDENTITY_EMAIL}> 1700000000 +0000"
        if how == "commit":
            tree = repo.git("rev-parse", "HEAD^{tree}").stdout.strip()
            head = f"tree {tree}\nparent {head}\nauthor {ident}\ncommitter {ident}\n\n"
        else:
            head = f"object {head}\ntype commit\ntag v1\ntagger {ident}\n\n"
        command = ["git", "hash-object", "-t", how, "-w", "--literally", "--stdin"]
        proc = subprocess.run(
            command, cwd=repo.path, env=repo.env, input=head.encode() + data, capture_output=True
        )
        assert proc.returncode == 0, proc.stderr
        data = push_stdin((proc.stdout.decode().strip(), "refs/tags/v1", ZERO)).encode()
        args = ["push", "origin"]
    guard_script = REPO_ROOT / "tools" / "guard" / "repo_guard.py"
    proc = subprocess.run(
        [sys.executable, "-I", str(guard_script), *args],
        cwd=repo.path,
        env=terms_env(repo, terms),
        input=data,
        capture_output=True,
    )
    return proc.returncode, (proc.stdout + proc.stderr).decode()


@pytest.mark.parametrize(
    ("how", "data"),
    [
        ("text", leaking_text().encode("utf-16-le")),
        ("text", leaking_text().encode("utf-16-be")),
        ("text", b"\xff\xfe" + leaking_text().encode("utf-16-le")),
        ("text", b"\xfe\xff" + leaking_text().encode("utf-16-be")),
        ("text", leaking_text().encode("utf-32")),
        ("text", b"\0".join(bytes([byte]) for byte in leaking_text().encode())),
        ("text", b"Title\n\n" + leaking_text().encode("utf-16")),
        ("text", b"Title\n" + leaking_text().encode("utf-16")),
        ("message", leaking_text().encode("utf-16")),
        ("commit", leaking_text().encode("utf-16-le")),
        ("tag", leaking_text().encode("utf-16-le")),
    ],
    ids=[
        *("le", "be", "le-bom", "be-bom", "utf32", "nul-between", "mixed-odd", "mixed-even"),
        *("message", "commit", "tag"),
    ],
)
def test_nul_bytes_do_not_hide_text(repo: Repo, tmp_path: Path, how: str, data: bytes) -> None:
    code, shown = run_on_bytes(repo, how, data, tmp_path / "terms.list")
    assert code == 1, shown
    for rule in ("attribution", "secret", "personal-data", "private-term"):
        assert f"{rule}: " in shown, shown
    for hidden in (WIDE_TERM, fake_aws_key(), fake_email()):
        assert hidden not in shown


@pytest.mark.parametrize(
    "data",
    [
        f"name\0{fake_aws_key()}\0end".encode("utf-16-le"),
        f"name\0{fake_aws_key()}\0end".encode("utf-32-be"),
        b"Title" + codecs.BOM_UTF16_LE + f"{fake_aws_key()} end".encode("utf-16-le"),
    ],
)
def test_dropped_characters_do_not_join_words(guard: types.ModuleType, data: bytes) -> None:
    word = re.compile(rf"\b{fake_aws_key()}\b")
    assert any(word.search(view) for view in guard.message_views(data))


def test_wide_text_without_nul_bytes_is_decoded(guard: types.ModuleType) -> None:
    text = "\u0436\u0443\u043a"
    assert text in guard.message_views(text.encode("utf-16"))
    assert guard.message_views(b"caf\xe9") == guard.text_views(b"caf\xe9")


# ------------------------------------------------------------------ git helpers


def test_malformed_git_output_is_a_guard_error(guard: types.ModuleType) -> None:
    with pytest.raises(guard.GuardError, match="unexpected git diff output"):
        guard.parse_raw_diff(b"not a raw diff line\0path\0")
    with pytest.raises(guard.GuardError, match="unexpected git ls-tree output"):
        guard.parse_ls_tree(b"100644 blob\tpath\0")
    assert guard.parse_ls_tree(b"") == []


def test_missing_objects_are_a_guard_error(
    guard: types.ModuleType, repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(repo.path)
    monkeypatch.setattr(os, "environ", dict(repo.env))
    assert guard.object_sizes([]) == {}
    assert guard.read_objects([]) == {}
    missing = "1" * 40
    with pytest.raises(guard.GuardError, match="git object not found"):
        guard.object_sizes([missing])
    with pytest.raises(guard.GuardError, match="git object not found while reading"):
        guard.read_objects([missing])


def test_git_failure_reports_the_last_line_of_its_error(repo: Repo) -> None:
    proc = repo.guard("range", "no-such-revision")
    assert proc.returncode == 2, output(proc)
    assert "guard-error: git rev-list failed:" in proc.stderr
    # The last line of git's error follows. Git may translate it, so only check it is there.
    detail = proc.stderr.rstrip().split("git rev-list failed:", 1)[1]
    assert detail.strip(), output(proc)


def test_missing_git_binary_is_a_guard_error(repo: Repo, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    proc = repo.guard("text", stdin="hello\n", env=dict(repo.env, PATH=str(empty)))
    assert proc.returncode == 2, output(proc)
    assert "guard-error: cannot run git" in proc.stderr


def test_unreadable_git_config_value_exits_2(repo: Repo) -> None:
    repo.git("config", "guard.requirePrivateTerms", "banana")
    proc = repo.guard("text", stdin="hello\n")
    assert proc.returncode == 2, output(proc)
    assert "cannot read git config guard.requirePrivateTerms" in proc.stderr


def test_tree_revision_may_not_start_with_a_dash(repo: Repo) -> None:
    proc = repo.guard("tree", "--", "-x")
    assert proc.returncode == 2, output(proc)
    assert "revision must not start with '-'" in proc.stderr


# ----------------------------------------------------------------- private terms


def terms_env(repo: Repo, terms: Path) -> dict[str, str]:
    return dict(repo.env, REPO_GUARD_PRIVATE_TERMS=str(terms))


def test_invalid_private_term_regex_names_only_the_line(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "terms.list"
    terms.write_text("# header\nplain-term\nre:(unclosed\n", encoding="utf-8")
    proc = repo.guard("text", stdin="hello\n", env=terms_env(repo, terms))
    assert proc.returncode == 2, output(proc)
    assert "private terms (env) line 3: invalid regex" in proc.stderr
    assert "plain-term" not in output(proc)


def test_required_private_terms_file_must_not_be_empty(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "terms.list"
    terms.write_text("# only a comment\n\n", encoding="utf-8")
    env = terms_env(repo, terms)
    assert repo.guard("text", stdin="hello\n", env=env).returncode == 0
    proc = repo.guard("text", "--require-private-terms", stdin="hello\n", env=env)
    assert proc.returncode == 2, output(proc)
    assert "private terms are required but the terms files are empty" in proc.stderr


def test_same_terms_file_in_env_and_config_is_read_once(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "terms.list"
    terms.write_text("shared-codename\n", encoding="utf-8")
    repo.git("config", "guard.privateTermsFile", str(terms))
    proc = repo.guard("text", stdin="about shared-codename\n", env=terms_env(repo, terms))
    assert proc.returncode == 1, output(proc)
    assert "private-term: text:1: matches private terms (env) line 1" in proc.stderr
    assert "matches private terms line" not in proc.stderr
    assert "shared-codename" not in output(proc)


def test_doctor_reports_unreadable_private_terms(repo: Repo, tmp_path: Path) -> None:
    env = terms_env(repo, tmp_path / "missing.list")
    proc = repo.guard("doctor", "--expect-private-terms", env=env)
    assert proc.returncode == 1, output(proc)
    assert (
        "FAIL private terms files (guard.privateTermsFile) are set, readable and non-empty"
        in proc.stdout
    )


def test_doctor_needs_the_private_terms_of_the_git_config(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "terms.list"
    terms.write_text("shared-codename\n", encoding="utf-8")
    configured = tmp_path / "configured.list"
    env = terms_env(repo, terms)

    def doctor() -> int:
        return repo.guard("doctor", "--expect-private-terms", env=env).returncode

    assert doctor() == 1
    repo.git("config", "guard.privateTermsFile", str(configured))
    assert doctor() == 1
    configured.write_text("# only a comment\n", encoding="utf-8")
    assert doctor() == 1
    configured.write_text("other-codename\n", encoding="utf-8")
    assert doctor() == 0
    terms.unlink()
    assert doctor() == 1


def test_doctor_notices_hooks_that_git_would_skip(repo: Repo, tmp_path: Path) -> None:
    assert repo.guard("doctor").returncode == 0
    hooks = repo.git_dir() / "repo-guard" / "hooks"
    (hooks / "commit-msg").chmod(0o644)
    proc = repo.guard("doctor")
    assert proc.returncode == 1, output(proc)
    assert [x for x in proc.stdout.splitlines() if x.startswith("FAIL")] == [
        "FAIL hook commit-msg is executable"
    ]
    (hooks / "commit-msg").chmod(0o755)
    repo.git("config", "core.hooksPath", str(tmp_path / "moved" / "hooks"))
    proc = repo.guard("doctor")
    assert proc.returncode == 1, output(proc)
    assert [x for x in proc.stdout.splitlines() if x.startswith("FAIL")] == [
        "FAIL core.hooksPath -> copy"
    ]


def test_doctor_notices_a_missing_gitleaks(repo: Repo, tmp_path: Path) -> None:
    proc = repo.guard("doctor", env=dict(repo.env, PATH=str(tool_dir(tmp_path))))
    assert proc.returncode == 1, output(proc)
    assert "FAIL gitleaks is on PATH" in proc.stdout


def test_emptied_terms_file_blocks_after_an_install_with_terms(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "terms.list"
    terms.write_text("shared-codename\n", encoding="utf-8")
    assert repo.guard("install", "--private-terms", str(terms)).returncode == 0
    assert repo.guard("text", stdin="hello\n").returncode == 0
    terms.write_text("", encoding="utf-8")
    proc = repo.guard("text", stdin="hello\n")
    assert proc.returncode == 2, output(proc)


def test_doctor_outside_a_repository_fails(repo: Repo, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    proc = Repo(plain, repo.env).guard("doctor")
    assert proc.returncode == 1, output(proc)
    assert "FAIL inside a git work tree" in proc.stdout
    assert "installed guard/repo_guard.py is current" not in proc.stdout


# ------------------------------------------------------------------------- gitleaks


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("exit 3\n", "gitleaks failed with exit code 3"),
        ("exit 0\n", "gitleaks report is missing or unreadable"),
        (WRITE_REPORT + 'echo "not json" > "$report"\nexit 0\n', "missing or unreadable"),
        (WRITE_REPORT + 'echo "[]" > "$report"\nexit 42\n', "does not match its exit code"),
        (WRITE_REPORT + 'echo "{}" > "$report"\nexit 0\n', "does not match its exit code"),
        (WRITE_REPORT + 'echo \'["x"]\' > "$report"\nexit 42\n', "gitleaks report is malformed"),
        (
            WRITE_REPORT + 'echo \'[{"File": "/elsewhere/unknown"}]\' > "$report"\nexit 42\n',
            "gitleaks reported an unexpected file",
        ),
    ],
    ids=[
        "failure-exit-code",
        "no-report",
        "report-not-json",
        "findings-missing-for-leak-exit",
        "report-not-a-list",
        "finding-not-an-object",
        "unknown-file",
    ],
)
def test_misbehaving_gitleaks_blocks_with_exit_2(
    repo: Repo, tmp_path: Path, script: str, message: str
) -> None:
    env = dict(repo.env, PATH=str(tool_dir(tmp_path, script)))
    proc = repo.guard("text", stdin="hello\n", env=env)
    assert proc.returncode == 2, output(proc)
    assert message in proc.stderr


@pytest.mark.parametrize("variable", ["GITLEAKS_CONFIG", "GITLEAKS_CONFIG_TOML"])
def test_gitleaks_config_variables_do_not_reach_gitleaks(
    repo: Repo, tmp_path: Path, variable: str
) -> None:
    """The stand-in fails if it sees either variable and otherwise runs the real gitleaks."""
    gitleaks = shutil.which("gitleaks")
    assert gitleaks is not None
    script = (
        '[ -z "${GITLEAKS_CONFIG+set}${GITLEAKS_CONFIG_TOML+set}" ] || exit 3\n'
        f'exec {shlex.quote(gitleaks)} "$@"\n'
    )
    # The other tools stay on the path: an installed gitleaks can be a launcher script.
    path = str(tool_dir(tmp_path, script)) + os.pathsep + repo.env["PATH"]
    env = {**repo.env, "PATH": path, variable: "anything"}
    proc = repo.guard("text", stdin="charge " + fake_gitleaks_only_token() + "\n", env=env)
    assert proc.returncode == 1, output(proc)
    assert "gitleaks: text:1: gitleaks rule" in proc.stderr


def test_gitleaks_that_scans_nothing_leaves_names_and_text_unscannable(
    repo: Repo, tmp_path: Path
) -> None:
    script = WRITE_REPORT + 'echo "[]" > "$report"\nexit 0\n'
    env = dict(repo.env, PATH=str(tool_dir(tmp_path, script)))
    commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    proc = repo.guard("tree", env=env)
    assert proc.returncode == 1, output(proc)
    hidden = "<hidden path, 8 characters>"
    assert f"unscannable: {hidden}: path could not be scanned by gitleaks" in proc.stderr
    assert f"unscannable: {hidden}: content could not be scanned by gitleaks" in proc.stderr
    assert "src/a.py" not in proc.stderr


def test_gitleaks_that_cannot_start_is_a_guard_error(
    guard: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("exec format error")

    # This patches the shared subprocess module; nothing else runs during the test.
    monkeypatch.setattr(guard.subprocess, "run", refuse)
    with pytest.raises(guard.GuardError, match="cannot run gitleaks: exec format error"):
        guard.run_gitleaks({"ab12": "hello"})


def test_gitleaks_scan_keys_must_be_hex(guard: types.ModuleType) -> None:
    with pytest.raises(guard.GuardError, match="non-hex scan key"):
        guard.run_gitleaks({"../escape": "hello"})


# ------------------------------------------------------------ tree and binaries


def test_rejected_binary_is_still_scanned_for_secrets(repo: Repo) -> None:
    blob = b"\0\x01\x02 key " + fake_aws_key().encode() + b" \0\x03"
    commit_unchecked(repo, {"src/data.bin": blob})
    proc = repo.guard("tree")
    assert proc.returncode == 1, output(proc)
    assert "binary: src/data.bin: binary file is not allowlisted" in proc.stderr
    assert "secret: src/data.bin:1: possible AWS access key id" in proc.stderr
    assert fake_aws_key() not in output(proc)


def test_allowlisted_binary_gets_the_content_rules(repo: Repo) -> None:
    blob = b"\0\x01\x02 key " + fake_aws_key().encode() + b" \0\x03"
    commit_unchecked(repo, {"src/image.png": blob})
    proc = repo.guard("tree")
    assert proc.returncode == 1, output(proc)
    assert "secret: src/image.png:1: possible AWS access key id" in proc.stderr
    assert "binary:" not in proc.stderr


# ----------------------------------------------------------------------- messages


def test_unreadable_message_file_exits_2(repo: Repo, tmp_path: Path) -> None:
    proc = repo.guard("message", str(tmp_path / "missing.txt"))
    assert proc.returncode == 2, output(proc)
    assert "cannot read commit message file" in proc.stderr


def test_message_with_scissors_line_gets_a_hint_only_when_blocked(
    repo: Repo, tmp_path: Path
) -> None:
    scissors = "# " + "-" * 24 + " >8 " + "-" * 24
    message = tmp_path / "MSG"
    message.write_text(f"feat: x\n\n{scissors}\n+owner {fake_email()}\n", encoding="utf-8")
    proc = repo.guard("message", str(message))
    assert proc.returncode == 1, output(proc)
    assert "personal-data: commit-message:4: e-mail address" in proc.stderr
    assert "hint: the diff that git commit -v shows below the scissors line" in proc.stderr
    message.write_text(f"feat: x\n\n{scissors}\n+nothing to see\n", encoding="utf-8")
    proc = repo.guard("message", str(message))
    assert proc.returncode == 0, output(proc)
    assert "hint" not in proc.stderr


# --------------------------------------------------------------------------- push


def test_push_input_lines_are_validated(repo: Repo) -> None:
    commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    assert repo.guard("push", "origin", stdin="\n\n").returncode == 0
    proc = repo.guard("push", "origin", stdin="refs/heads/main only-two\n")
    assert proc.returncode == 2, output(proc)
    assert "malformed pre-push input line" in proc.stderr
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    proc = repo.guard(
        "push", "origin", stdin=f"refs/heads/main {head[:10]} refs/heads/main {ZERO}\n"
    )
    assert proc.returncode == 2, output(proc)
    assert "malformed local object id" in proc.stderr


def test_push_scans_only_what_the_remote_lacks(repo: Repo) -> None:
    old = commit_unchecked(repo, {"src/old.cfg": "owner " + fake_email() + "\n"})
    new = commit_unchecked(repo, {"src/new.py": "x = 1\n"})
    # The remote already has the old commit: only old..new is scanned.
    update = push_stdin((new, "refs/heads/main", old))
    assert repo.guard("push", "origin", stdin=update).returncode == 0
    # A new branch pushed together with that update is scanned without the known commit.
    repo.git("branch", "feature")
    both = update + push_stdin((new, "refs/heads/feature", ZERO))
    assert repo.guard("push", "origin", stdin=both).returncode == 0
    # With nothing known on the remote the whole history is scanned.
    proc = repo.guard("push", "origin", stdin=push_stdin((new, "refs/heads/feature", ZERO)))
    assert proc.returncode == 1, output(proc)
    assert "personal-data: src/old.cfg:1: e-mail address" in proc.stderr


def test_pushed_tag_of_a_blob_is_a_ref_target_violation(repo: Repo) -> None:
    commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    blob = repo.git("rev-parse", "HEAD:src/a.py").stdout.strip()
    repo.git("tag", "blobtag", blob)
    proc = repo.guard("push", "origin", stdin=push_stdin((blob, "refs/tags/blobtag", ZERO)))
    assert proc.returncode == 1, output(proc)
    assert "ref-target: ref refs/tags/blobtag: points to a blob, not a commit" in proc.stderr


@pytest.mark.parametrize(("depth", "expected"), [(31, 0), (32, 0), (33, 2)])
def test_tag_chain_depth_boundary(repo: Repo, depth: int, expected: int) -> None:
    commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    target = "HEAD"
    for level in range(depth):
        repo.git("tag", "-a", f"t{level}", target, "-m", "release")
        target = f"t{level}"
    tip = repo.git("rev-parse", f"refs/tags/{target}").stdout.strip()
    proc = repo.guard("push", "origin", stdin=push_stdin((tip, f"refs/tags/{target}", ZERO)))
    assert proc.returncode == expected, output(proc)
    assert ("tag chain of a pushed ref is too deep" in proc.stderr) == (expected == 2)


@pytest.mark.parametrize("violation", ["message", "blob", "commit"])
def test_tag_chain_checks_deepest_tag_and_target(repo: Repo, violation: str) -> None:
    body = f"owner {fake_email()}\n" if violation == "commit" else "x = 1\n"
    commit_unchecked(repo, {"src/a.py": body})
    target = "HEAD:src/a.py" if violation == "blob" else "HEAD"
    for level in range(32):
        message = f"owner {fake_email()}" if level == 0 and violation == "message" else "release"
        repo.git("tag", "-a", f"t{level}", target, "-m", message)
        target = f"t{level}"
    tip = repo.git("rev-parse", "refs/tags/t31").stdout.strip()
    proc = repo.guard("push", "origin", stdin=push_stdin((tip, "refs/tags/t31", ZERO)))
    assert proc.returncode == 1, output(proc)
    assert ("ref-target:" if violation == "blob" else "personal-data:") in proc.stderr


# ---------------------------------------------------------------- install, doctor


def test_install_outside_a_work_tree_exits_2(repo: Repo, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    proc = Repo(plain, repo.env).guard("install")
    assert proc.returncode == 2, output(proc)
    assert "not inside a git work tree" in proc.stderr


def test_install_removes_symlinks_to_directories_without_following_them(repo: Repo) -> None:
    installed = repo.git_dir() / "repo-guard"
    outside = repo.path / "kept"
    outside.mkdir()
    (outside / "file.txt").write_text("keep me\n", encoding="utf-8")
    link = installed / "hooks" / "linked"
    link.symlink_to(outside, target_is_directory=True)
    proc = repo.guard("install")
    assert proc.returncode == 0, output(proc)
    assert not link.is_symlink()
    assert (outside / "file.txt").read_text(encoding="utf-8") == "keep me\n"


def test_install_reports_unreadable_sources_and_unwritable_targets(
    guard: types.ModuleType, repo: Repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(repo.path)
    monkeypatch.setattr(os, "environ", dict(repo.env))
    args = argparse.Namespace(private_terms=None)
    monkeypatch.setattr(guard, "source_files", lambda: {"guard/x": tmp_path / "missing"})
    with pytest.raises(guard.GuardError, match="cannot read guard files"):
        guard.cmd_install(args)

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError("read-only")

    present = tmp_path / "present"
    present.write_bytes(b"data")
    monkeypatch.setattr(guard, "source_files", lambda: {"guard/x": present})
    monkeypatch.setattr(guard, "replace_file", refuse)
    with pytest.raises(guard.GuardError, match="cannot install guard files: read-only"):
        guard.cmd_install(args)


def test_reference_copy_is_missing_for_the_installed_file_itself(
    guard: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    monkeypatch.setattr(os, "environ", clean_env(tmp_path))
    local = guard.GUARD_DIR / "policy.toml"
    # No main branch here, so the local file is the reference: unless it is the installed file.
    assert guard.reference_bytes("guard/policy.toml", local) is None
    assert guard.reference_bytes("guard/policy.toml", tmp_path / "other") == local.read_bytes()
    monkeypatch.setattr(guard, "source_files", lambda: {"guard/policy.toml": tmp_path / "gone"})
    assert guard.reference_bytes("guard/policy.toml", tmp_path / "other") is None


# ------------------------------------------------------------------------- main


def test_unexpected_exception_fails_closed(
    guard: types.ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode(args: argparse.Namespace) -> int:
        raise RuntimeError("do not print " + fake_aws_key())

    monkeypatch.setitem(guard.COMMANDS, "text", explode)
    assert guard.main(["text"]) == 2
    err = capsys.readouterr().err
    assert err == "guard-error: unexpected RuntimeError\n"
    assert fake_aws_key() not in err


def test_guard_error_text_is_printed_for_known_failures(
    guard: types.ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(args: argparse.Namespace) -> int:
        raise guard.GuardError("something is misconfigured")

    monkeypatch.setitem(guard.COMMANDS, "text", fail)
    monkeypatch.setattr(guard, "terms_for_masking", lambda: ())
    assert guard.main(["text"]) == 2
    assert capsys.readouterr().err == "guard-error: something is misconfigured\n"
