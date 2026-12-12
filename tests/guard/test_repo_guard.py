"""End-to-end tests for tools/guard/repo_guard.py and the git hook shims.

Every fake secret, e-mail address and home path is assembled at runtime so this
file itself contains nothing secret-shaped.
"""

from __future__ import annotations

import base64
import importlib.util
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest
from conftest import (
    GUARD,
    HOOKS,
    IDENTITY_EMAIL,
    REPO_ROOT,
    TEST_EMAIL,
    Repo,
    make_repo,
    output,
)

PRIVATE_TERM = "bluefalcon" + "-internal"
LATIN_TERM = "caf" + "é" + "-noir"
ENV_ONLY_TERM = "greenheron" + "-draft"
ZERO = "0" * 40
SCISSORS = "# " + "-" * 24 + " >8 " + "-" * 24
SCISSORS_NOTE = "# Do not modify or remove the line above.\n# Everything below it will be ignored."
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + bytes(range(64))
HOOK_NAMES = ("pre-commit", "pre-merge-commit", "commit-msg", "pre-push")


def fake_github_token() -> str:
    return "gh" + "p_" + ("a1B2c3D4e5" * 4)[:36]


def fake_gitleaks_only_token() -> str:
    """A payment-provider key shape covered by gitleaks' default rules, not the built-ins."""
    return "sk" + "_live_" + "51" + "Abc123Xyz9" * 3


def fake_email() -> str:
    return "jane.doe" + "@" + "corp-mail" + ".io"


def fake_home_path() -> str:
    return "/" + "home" + "/" + "alice" + "/projects/run.log"


def fake_aws_key_line() -> str:
    line = "key " + "AKIA" + "Q7X2" * 4 + "\n"
    return line if len(line) % 2 == 0 else " " + line


def fake_aws_key() -> str:
    return "AKIA" + "Q7X2" * 4


def co_author_line() -> str:
    return "Co-authored" + "-by: Someone <" + TEST_EMAIL + ">"


@pytest.fixture
def terms_file(tmp_path: Path) -> Path:
    terms = tmp_path / "terms.list"
    content = f"# test terms\n\n{PRIVATE_TERM}\nre:sec+ret-codename\n{LATIN_TERM}\n"
    terms.write_text(content, encoding="utf-8")
    return terms


@pytest.fixture
def terms_repo(tmp_path: Path, terms_file: Path) -> Repo:
    """A repository whose install configured a private terms file."""
    repo = make_repo(tmp_path, install=False)
    proc = repo.guard("install", "--private-terms", str(terms_file))
    assert proc.returncode == 0, output(proc)
    return repo


def add_remote(repo: Repo, tmp_path: Path, name: str = "remote.git") -> Path:
    remote = tmp_path / name
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], env=repo.env, check=True)
    repo.git("remote", "add", "origin", str(remote))
    return remote


def commit_unchecked(repo: Repo, files: dict[str, str | bytes], message: str = "feat: x") -> None:
    """Commit bypassing the local hooks, as a careless or hostile user could."""
    for rel, content in files.items():
        repo.write(rel, content)
        repo.git("add", "-f", "--", rel)
    repo.git("commit", "-q", "--no-verify", "-m", message)


def assert_rejected(proc: subprocess.CompletedProcess[str], rule: str) -> None:
    assert proc.returncode != 0, output(proc)
    assert f"{rule}: " in output(proc), output(proc)


def load_guard_module():
    spec = importlib.util.spec_from_file_location("repo_guard_under_test", GUARD)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ positive control


def test_clean_commit_and_push_pass(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    proc = repo.add_commit(
        {
            "src/pkg/__init__.py": "VALUE = 1\n",
            "src/pkg/README.md": "# Package\n\nContact: " + TEST_EMAIL + "\n",
            "src/pkg/logo.png": PNG_BYTES,
            "docs/architecture.md": "# Architecture\n\nRuns under " + "/" + "home/runner/work.\n",
            ".gitignore": (REPO_ROOT / ".gitignore").read_text(encoding="utf-8"),
        },
        "feat: add package skeleton",
    )
    assert proc.returncode == 0, output(proc)
    assert repo.head_exists()
    push = repo.git("push", "-q", "origin", "main", check=False)
    assert push.returncode == 0, output(push)


# ----------------------------------------------------------- rejected at commit time


def test_fake_api_key_rejected_without_echoing_it(repo: Repo) -> None:
    token = fake_github_token()
    proc = repo.add_commit({"src/settings.py": f"TOKEN_VALUE = {token}\n"})
    assert_rejected(proc, "secret")
    assert "src/settings.py:1" in output(proc)
    assert token not in output(proc)
    assert not repo.head_exists()


def test_gitleaks_default_rules_are_applied(repo: Repo) -> None:
    token = fake_gitleaks_only_token()
    proc = repo.add_commit({"src/billing.py": f"# charge with {token}\n"})
    assert_rejected(proc, "gitleaks")
    assert "secret: " not in output(proc)
    assert token not in output(proc)


@pytest.mark.parametrize(
    ("path", "rule"),
    [
        (".env", "dot-path"),
        ("configs/local.env", "forbidden-name"),
        ("PLAN.md", "top-level"),
        ("notes/todo.md", "top-level"),
        ("docs/roadmap.md", "docs"),
        ("src/.hidden/x.txt", "dot-path"),
        ("src/pkg/NOTES.md", "prose"),
        ("src/pkg/notes.adoc", "prose"),
        ("src/pkg/notes.markdown", "prose"),
        ("src/pkg/notes.org", "prose"),
        ("src/pkg/analysis.ipynb", "prose"),
        (".github/workflows/notes.md", "prose"),
        ("configs/server.pem", "forbidden-name"),
    ],
)
def test_forbidden_paths_rejected(repo: Repo, path: str, rule: str) -> None:
    proc = repo.add_commit({path: "x = 1\n"})
    assert_rejected(proc, rule)
    assert not repo.head_exists()


@pytest.mark.parametrize(
    "path",
    ["src/pkg/README.md", ".github/PULL_REQUEST_TEMPLATE.md", ".github/ISSUE_TEMPLATE/bug.md"],
)
def test_allowed_prose_passes(repo: Repo, path: str) -> None:
    proc = repo.add_commit({path: "# Title\n"})
    assert proc.returncode == 0, output(proc)


def test_symlink_rejected(repo: Repo) -> None:
    repo.write("src/target.txt", "data\n")
    os.symlink("target.txt", repo.path / "src" / "link")
    repo.git("add", "-f", "src/target.txt", "src/link")
    proc = repo.git("commit", "-q", "-m", "feat: link", check=False)
    assert_rejected(proc, "symlink")


def test_large_file_rejected(repo: Repo) -> None:
    proc = repo.add_commit({"src/big.dat": b"\x00" * (1024 * 1024 + 1)})
    assert_rejected(proc, "large-file")


def test_email_rejected_but_example_domain_passes(repo: Repo) -> None:
    proc = repo.add_commit({"src/a.txt": "owner: " + fake_email() + "\n"})
    assert_rejected(proc, "personal-data")
    assert fake_email() not in output(proc)
    proc = repo.add_commit({"src/a.txt": "owner: " + TEST_EMAIL + "\n"})
    assert proc.returncode == 0, output(proc)


def test_home_path_rejected(repo: Repo) -> None:
    proc = repo.add_commit({"src/a.txt": "log: " + fake_home_path() + "\n"})
    assert_rejected(proc, "personal-data")


def test_private_term_in_content_rejected_without_naming_it(terms_repo: Repo) -> None:
    proc = terms_repo.add_commit({"src/a.txt": "Project " + PRIVATE_TERM.upper() + "\n"})
    assert_rejected(proc, "private-term")
    assert "src/a.txt:1: matches private terms line 3" in output(proc)
    assert PRIVATE_TERM.lower() not in output(proc).lower()


def test_private_term_regex_in_content_rejected(terms_repo: Repo) -> None:
    proc = terms_repo.add_commit({"src/a.txt": "uses the SECCRET-CODENAME build\n"})
    assert_rejected(proc, "private-term")
    assert "codename" not in output(proc).lower()


def test_private_term_in_file_name_rejected(terms_repo: Repo) -> None:
    proc = terms_repo.add_commit({f"src/{PRIVATE_TERM}.txt": "x\n"})
    assert_rejected(proc, "private-term")


def test_required_private_terms_missing_exits_2(repo: Repo, tmp_path: Path) -> None:
    repo.write("src/a.py", "x = 1\n")
    repo.git("add", "src/a.py")
    proc = repo.guard("staged", "--require-private-terms")
    assert proc.returncode == 2, output(proc)
    repo.git("config", "guard.privateTermsFile", str(tmp_path / "missing.list"))
    repo.git("config", "guard.requirePrivateTerms", "true")
    proc = repo.guard("staged")
    assert proc.returncode == 2, output(proc)
    commit = repo.git("commit", "-q", "-m", "feat: a", check=False)
    assert commit.returncode != 0


def test_env_and_config_terms_are_combined(terms_repo: Repo, tmp_path: Path) -> None:
    env_terms = tmp_path / "env-terms.list"
    env_terms.write_text(ENV_ONLY_TERM + "\n", encoding="utf-8")
    env = dict(terms_repo.env, REPO_GUARD_PRIVATE_TERMS=str(env_terms))
    terms_repo.write("src/a.txt", "about " + PRIVATE_TERM + "\n")
    terms_repo.git("add", "src/a.txt")
    proc = terms_repo.guard("staged", env=env)
    assert proc.returncode == 1, output(proc)
    assert "private terms line 3" in output(proc)
    terms_repo.write("src/a.txt", "about " + ENV_ONLY_TERM + "\n")
    terms_repo.git("add", "src/a.txt")
    proc = terms_repo.guard("staged", env=env)
    assert proc.returncode == 1, output(proc)
    assert "private terms (env) line 1" in output(proc)


# ---------------------------------------------------------- encodings and binaries


def test_utf16_with_bom_is_scanned(repo: Repo) -> None:
    content = ("owner: " + fake_email() + "\n").encode("utf-16")
    assert_rejected(repo.add_commit({"src/a.txt": content}), "personal-data")


def test_utf16_without_bom_goes_to_gitleaks(repo: Repo) -> None:
    content = ("# charge with " + fake_gitleaks_only_token() + "\n").encode("utf-16-le")
    proc = repo.add_commit({"src/a.txt": content})
    assert_rejected(proc, "gitleaks")
    assert fake_gitleaks_only_token() not in output(proc)


def test_utf32_is_scanned(repo: Repo) -> None:
    content = ("log " + fake_home_path() + "\n").encode("utf-32-le")
    assert_rejected(repo.add_commit({"src/a.txt": content}), "personal-data")


def test_text_with_leading_nul_rejected_as_binary(repo: Repo) -> None:
    content = b"\x00" + ("owner: " + fake_email() + "\n").encode()
    assert_rejected(repo.add_commit({"src/a.txt": content}), "binary")


def test_binary_rejected_unless_allowlisted(repo: Repo) -> None:
    assert_rejected(repo.add_commit({"src/weights.dat": bytes(range(256)) * 4}), "binary")
    repo.git("rm", "-q", "--cached", "src/weights.dat")
    proc = repo.add_commit({"src/logo.png": PNG_BYTES, "src/anim.GIF": b"GIF89a\x00\x01"})
    assert proc.returncode == 0, output(proc)


@pytest.mark.parametrize(
    "bom", [b"\xff\xfe", b"\xfe\xff", b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"]
)
def test_bom_followed_by_ascii_is_rejected(repo: Repo, bom: bytes) -> None:
    proc = repo.add_commit({"src/a.txt": bom + fake_aws_key_line().encode()})
    assert proc.returncode != 0, output(proc)
    assert any(rule in output(proc) for rule in ("secret: ", "binary: ")), output(proc)


def test_utf16_text_followed_by_raw_ascii_is_rejected(repo: Repo) -> None:
    content = ("hello world\n" * 350).encode("utf-16-le") + fake_aws_key_line().encode()
    assert_rejected(repo.add_commit({"src/a.txt": content}), "secret")


@pytest.mark.parametrize(
    "tail",
    [
        b"".join(bytes([c]) + b"\x00" for c in fake_aws_key().encode()),
        ("key " + fake_aws_key()).encode("utf-16-be"),
        fake_aws_key()[:8].encode() + b"\x00" + fake_aws_key()[8:].encode(),
    ],
)
def test_nul_after_long_prefix_is_still_checked(repo: Repo, tail: bytes) -> None:
    proc = repo.add_commit({"src/a.txt": b"x" * 9000 + b"\n" + tail + b"\n"})
    assert proc.returncode != 0, output(proc)


def test_allowlisted_binary_wide_secret_rejected(repo: Repo) -> None:
    content = PNG_BYTES[:8] + b"\x00" + ("key " + fake_aws_key()).encode("utf-16-le")
    assert_rejected(repo.add_commit({"src/logo.png": content}), "secret")


def test_allowlisted_binary_is_scanned_for_secrets(repo: Repo) -> None:
    content = b"\x00" + fake_github_token().encode() + b"\n"
    assert_rejected(repo.add_commit({"src/logo.png": content}), "secret")
    repo.git("rm", "-q", "--cached", "src/logo.png")
    assert repo.add_commit({"src/logo.png": PNG_BYTES}).returncode == 0


def test_latin1_text_matches_non_ascii_term(terms_repo: Repo) -> None:
    content = ("menu: " + LATIN_TERM + "\n").encode("latin-1")
    proc = terms_repo.add_commit({"src/a.txt": content})
    assert_rejected(proc, "private-term")
    assert "private terms line 5" in output(proc)


@pytest.mark.parametrize("path", [f"notes-{PRIVATE_TERM}/x.txt", f"src/{PRIVATE_TERM}.txt"])
def test_private_term_in_path_never_printed(terms_repo: Repo, path: str) -> None:
    terms_repo.write(path, "x\n")
    terms_repo.git("add", "-f", "--", path)
    proc = terms_repo.guard("staged")
    assert_rejected(proc, "private-term")
    assert PRIVATE_TERM.lower() not in output(proc).lower()


def test_overlapping_terms_fully_masked(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "overlap.list"
    terms.write_text("green" + "heron\n" + "heron" + "-draft\n", encoding="utf-8")
    repo.git("config", "guard.privateTermsFile", str(terms))
    path = "src/" + "green" + "heron-draft.txt"
    repo.write(path, "x\n")
    repo.git("add", "-f", "--", path)
    proc = repo.guard("staged")
    assert_rejected(proc, "private-term")
    assert "green" not in output(proc) and "draft" not in output(proc), output(proc)


def test_guard_errors_are_masked(terms_repo: Repo) -> None:
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    proc = terms_repo.guard("range", PRIVATE_TERM)
    assert proc.returncode == 2, output(proc)
    assert "guard-error: " in output(proc)
    assert PRIVATE_TERM.lower() not in output(proc).lower()
    proc = terms_repo.guard("push", "origin", stdin=f"refs/heads/x {PRIVATE_TERM} r {ZERO}\n")
    assert proc.returncode == 2, output(proc)
    assert PRIVATE_TERM.lower() not in output(proc).lower()


def test_common_word_terms_do_not_mask_rule_ids(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "common.list"
    terms.write_text("secret\nline\n", encoding="utf-8")
    repo.git("config", "guard.privateTermsFile", str(terms))
    proc = repo.add_commit({"src/a.py": "# secret\nT = " + fake_github_token() + "\n"})
    assert "secret: src/a.py:2: possible GitHub token" in output(proc), output(proc)
    assert "private-term: src/a.py:1: matches private terms line 1" in output(proc)


def test_private_term_in_branch_name_never_printed(terms_repo: Repo) -> None:
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    head = terms_repo.git("rev-parse", "HEAD").stdout.strip()
    ref = f"refs/heads/feature/{PRIVATE_TERM}"
    proc = terms_repo.guard("push", "origin", stdin=f"{ref} {head} {ref} {ZERO}\n")
    assert_rejected(proc, "private-term")
    assert PRIVATE_TERM.lower() not in output(proc).lower()


# ------------------------------------------------------------------------- identity


def test_non_noreply_identity_rejected_at_commit(repo: Repo) -> None:
    repo.git("config", "user.email", TEST_EMAIL)
    proc = repo.add_commit({"src/a.py": "x = 1\n"})
    assert_rejected(proc, "identity")
    assert TEST_EMAIL not in output(proc)


def test_non_noreply_identity_rejected_at_push(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    repo.git("config", "user.email", TEST_EMAIL)
    commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    repo.git("config", "user.email", IDENTITY_EMAIL)
    proc = repo.git("push", "origin", "main", check=False)
    assert_rejected(proc, "identity")
    assert "author" in output(proc) and "committer" in output(proc)


def test_private_term_in_author_name_rejected(terms_repo: Repo) -> None:
    terms_repo.git("config", "user.name", "Dev " + PRIVATE_TERM)
    proc = terms_repo.add_commit({"src/a.py": "x = 1\n"})
    assert_rejected(proc, "private-term")
    assert "staged author" in output(proc)


# ------------------------------------------------------------------------ commit-msg


@pytest.mark.parametrize(
    ("message", "rule"),
    [
        ("feat: x\n\n" + co_author_line() + "\n", "attribution"),
        ("feat: x\n\nTool" + "-Session: https://example.com/s/1\n", "attribution"),
        ("feat: x\n\nGenerated " + "with [tool](https://example.com)\n", "attribution"),
        ("feat: x\n\nGenerated " + "by AI\n", "attribution"),
        ("feat: x for " + PRIVATE_TERM + "\n", "private-term"),
        ("feat: x\n\nkey " + fake_github_token() + "\n", "secret"),
    ],
)
def test_commit_message_rejected(terms_repo: Repo, message: str, rule: str) -> None:
    proc = terms_repo.add_commit({"src/a.py": "x = 1\n"}, message)
    assert_rejected(proc, rule)
    assert not terms_repo.head_exists()


def test_conventional_message_passes(terms_repo: Repo) -> None:
    message = "fix(guard): handle empty input\n\nKeeps the hook fail-closed.\n"
    proc = terms_repo.add_commit({"src/a.py": "x = 1\n"}, message)
    assert proc.returncode == 0, output(proc)


def test_message_comment_lines_are_checked(terms_repo: Repo, tmp_path: Path) -> None:
    msg = tmp_path / "msg.txt"
    msg.write_text("feat: x\n# about " + PRIVATE_TERM + "\n", encoding="utf-8")
    assert terms_repo.guard("message", str(msg)).returncode == 1
    msg.write_text("feat: x\n# not scissors >8\n" + fake_email() + "\n", encoding="utf-8")
    assert terms_repo.guard("message", str(msg)).returncode == 1
    msg.write_text("feat: x\n" + SCISSORS + "\n+" + fake_email() + "\n", encoding="utf-8")
    assert terms_repo.guard("message", str(msg)).returncode == 1


def test_verbose_commit_diff_below_scissors_is_ignored(repo: Repo, tmp_path: Path) -> None:
    msg = tmp_path / "msg.txt"
    diff = "diff --git a/src/a.py b/src/a.py\n-TOKEN_VALUE = " + fake_github_token() + "\n"
    msg.write_text("feat: x\n" + SCISSORS + "\n" + SCISSORS_NOTE + "\n" + diff, encoding="utf-8")
    proc = repo.guard("message", str(msg))
    assert proc.returncode == 0, output(proc)


def test_scissors_in_dash_m_message_is_scanned(repo: Repo) -> None:
    message = "feat: x\n\n" + SCISSORS + "\nkey " + fake_github_token() + "\n"
    assert_rejected(repo.add_commit({"src/a.py": "x = 1\n"}, message), "secret")


def test_message_with_hash_line_via_dash_m_is_rejected(terms_repo: Repo) -> None:
    proc = terms_repo.add_commit({"src/a.py": "x = 1\n"}, "feat: x\n\n# " + PRIVATE_TERM)
    assert_rejected(proc, "private-term")


# ---------------------------------------------------------------- pre-merge-commit


def test_merge_commit_is_checked(repo: Repo) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    repo.git("checkout", "-q", "-b", "feature")
    commit_unchecked(repo, {"src/b.txt": "owner " + fake_email() + "\n"})
    repo.git("checkout", "-q", "main")
    proc = repo.git("merge", "--no-ff", "-m", "Merge feature", "feature", check=False)
    assert_rejected(proc, "personal-data")


# -------------------------------------------------------------------------- pre-push


def test_no_verify_commit_rejected_at_push(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    commit_unchecked(repo, {"src/a.txt": "owner: " + fake_email() + "\n"})
    assert_rejected(repo.git("push", "origin", "main", check=False), "personal-data")


def test_secret_added_then_deleted_still_rejected(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    assert repo.git("push", "-q", "origin", "main", check=False).returncode == 0
    commit_unchecked(repo, {"src/creds.py": f"TOKEN_VALUE = {fake_github_token()}\n"})
    repo.git("rm", "-q", "src/creds.py")
    repo.git("commit", "-q", "--no-verify", "-m", "fix: remove creds")
    proc = repo.git("push", "origin", "main", check=False)
    assert_rejected(proc, "secret")
    assert fake_github_token() not in output(proc)


def test_new_branch_is_scanned(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    assert repo.git("push", "-q", "origin", "main", check=False).returncode == 0
    repo.git("checkout", "-q", "-b", "feature")
    commit_unchecked(repo, {"src/b.txt": "log " + fake_home_path() + "\n"})
    assert_rejected(repo.git("push", "origin", "feature", check=False), "personal-data")


def test_stale_remote_tracking_refs_are_not_trusted(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path, "private.git")
    commit_unchecked(repo, {"src/a.txt": "owner " + fake_email() + "\n"})
    assert repo.git("push", "-q", "--no-verify", "origin", "main", check=False).returncode == 0
    public = tmp_path / "public.git"
    subprocess.run(["git", "init", "-q", "--bare", str(public)], env=repo.env, check=True)
    repo.git("remote", "set-url", "origin", str(public))
    assert_rejected(repo.git("push", "origin", "main", check=False), "personal-data")


def test_replace_refs_do_not_hide_commits(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    assert repo.git("push", "-q", "origin", "main", check=False).returncode == 0
    commit_unchecked(repo, {"src/creds.py": f"TOKEN_VALUE = {fake_github_token()}\n"})
    bad = repo.git("rev-parse", "HEAD").stdout.strip()
    clean = repo.git("commit-tree", "HEAD~1^{tree}", "-p", "HEAD~1", "-m", "feat: y")
    repo.git("replace", bad, clean.stdout.strip())
    assert_rejected(repo.git("push", "origin", "main", check=False), "secret")


def test_branch_name_with_private_term_rejected(terms_repo: Repo, tmp_path: Path) -> None:
    add_remote(terms_repo, tmp_path)
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    terms_repo.git("checkout", "-q", "-b", f"feature/{PRIVATE_TERM}")
    proc = terms_repo.git("push", "origin", f"feature/{PRIVATE_TERM}", check=False)
    assert_rejected(proc, "private-term")


def test_deleting_remote_branch_passes(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    assert repo.git("push", "-q", "origin", "main", "main:old", check=False).returncode == 0
    proc = repo.git("push", "-q", "origin", "--delete", "old", check=False)
    assert proc.returncode == 0, output(proc)


def test_push_command_reads_ref_lines(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    commit_unchecked(repo, {"src/a.txt": "owner " + fake_email() + "\n"})
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    proc = repo.guard("push", "origin", stdin=f"refs/heads/main {head} refs/heads/main {ZERO}\n")
    assert proc.returncode == 1, output(proc)
    delete = f"(delete) {ZERO} refs/heads/main {head}\n"
    assert repo.guard("push", "origin", stdin=delete).returncode == 0


def test_tag_pointing_to_blob_rejected(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    blob = repo.git("rev-parse", "HEAD:src/a.py").stdout.strip()
    repo.git("tag", "blobtag", blob)
    assert_rejected(repo.git("push", "origin", "refs/tags/blobtag", check=False), "ref-target")


def test_nested_tag_messages_and_taggers_checked(terms_repo: Repo, tmp_path: Path) -> None:
    add_remote(terms_repo, tmp_path)
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    terms_repo.git("tag", "-a", "inner", "-m", "release for " + PRIVATE_TERM)
    terms_repo.git("tag", "-a", "outer", "inner", "-m", "release")
    proc = terms_repo.git("push", "origin", "refs/tags/outer", check=False)
    assert_rejected(proc, "private-term")
    terms_repo.git("-c", "user.email=" + TEST_EMAIL, "tag", "-a", "v1", "-m", "release")
    assert_rejected(terms_repo.git("push", "origin", "refs/tags/v1", check=False), "identity")


# ------------------------------------------------------------------- other commands


@pytest.mark.parametrize(
    "text",
    [
        co_author_line(),
        "Release notes " + chr(0x1F916),
        "Title mentioning " + PRIVATE_TERM,
        "Token " + fake_github_token(),
        "password = " + '"' + "#!@$%^&*" * 3 + '"',
        "password = " + '"' + "correcthorse" + "batterystaple" + '"',
        "api_key = " + '"' + "a8F3kL9mQ2" + "xV7pR4tY6w" + '"',
        "password: " + "'" + "Zq7" + "Lm2Vx9Rt4Kp8" + "'",
    ],
)
def test_text_mode_rejects(terms_repo: Repo, text: str) -> None:
    proc = terms_repo.guard("text", "--label", "pr-body", stdin=text + "\n")
    assert proc.returncode == 1, output(proc)
    assert "pr-body:1" in output(proc)


@pytest.mark.parametrize(
    "text",
    [
        "Add evaluation harness\n\nSee docs.",
        "Answers generated by the LLM are scored by a rubric.",
        "Labels were generated with an AI judge and spot-checked.",
        'bos_token="<|begin_of_text|>"',
        'token: "${{ secrets.NAME }}"',
    ],
)
def test_text_mode_passes_clean_text(terms_repo: Repo, text: str) -> None:
    proc = terms_repo.guard("text", stdin=text + "\n")
    assert proc.returncode == 0, output(proc)


def test_email_rule_is_linear_on_long_lines() -> None:
    guard = load_guard_module()
    scanner = guard.Scanner(guard.load_policy(), ())
    chunk = base64.b64encode(bytes(range(256)) * 4).decode().replace("/", "+").replace("=", "A")
    line = (chunk * (300_000 // len(chunk) + 1))[:300_000] + "@x"
    start = time.monotonic()
    scanner.check_text(line)
    assert time.monotonic() - start < 2.0


def test_history_range_and_tree(repo: Repo) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    for args in (["history"], ["tree"], ["range", "HEAD"]):
        assert repo.guard(*args).returncode == 0, args
    commit_unchecked(repo, {"src/b.txt": "owner " + fake_email() + "\n"})
    for args in (["history"], ["tree"], ["range", "HEAD~1..HEAD"]):
        assert repo.guard(*args).returncode == 1, args


def test_missing_gitleaks_exits_2(repo: Repo, tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = shutil.which("git")
    assert git is not None
    os.symlink(git, bin_dir / "git")
    env = dict(repo.env, PATH=str(bin_dir))
    proc = repo.guard("text", stdin="hello\n", env=env)
    assert proc.returncode == 2, output(proc)
    assert "gitleaks" in output(proc)


# ------------------------------------------------------------------ install, doctor


def test_doctor_and_install(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, install=False)
    assert repo.guard("doctor").returncode != 0
    proc = repo.guard("install")
    assert proc.returncode == 0, output(proc)
    installed = repo.git_dir() / "repo-guard"
    hooks_path = Path(repo.git("config", "core.hooksPath").stdout.strip())
    assert hooks_path.is_absolute()
    assert hooks_path == installed / "hooks"
    assert (installed / "guard" / "repo_guard.py").read_bytes() == GUARD.read_bytes()
    for name in HOOK_NAMES:
        assert os.access(installed / "hooks" / name, os.X_OK)
    proc = repo.guard("doctor")
    assert proc.returncode == 0, output(proc)
    assert repo.guard("doctor", "--expect-private-terms").returncode != 0


def test_doctor_detects_stale_copy_and_install_overwrites(repo: Repo) -> None:
    policy = repo.git_dir() / "repo-guard" / "guard" / "policy.toml"
    policy.write_text(policy.read_text(encoding="utf-8") + "\n# local edit\n", encoding="utf-8")
    proc = repo.guard("doctor")
    assert proc.returncode == 1
    assert "re-run install" in output(proc)
    assert repo.guard("install").returncode == 0
    assert repo.guard("doctor").returncode == 0


def test_doctor_compares_against_main(repo: Repo) -> None:
    files = {f"tools/{rel}": (REPO_ROOT / "tools" / rel).read_bytes() for rel in _install_files()}
    assert repo.add_commit(files, "feat: add guard").returncode == 0
    assert repo.guard("doctor").returncode == 0
    policy = "tools/guard/policy.toml"
    proc = repo.add_commit({policy: files[policy] + b"\n# newer policy\n"}, "feat: tweak")
    assert proc.returncode == 0, output(proc)
    proc = repo.guard("doctor")
    assert proc.returncode == 1
    assert "re-run install" in output(proc)


def _install_files() -> list[str]:
    return ["guard/repo_guard.py", "guard/policy.toml", *(f"hooks/{n}" for n in HOOK_NAMES)]


def test_hooks_are_executable() -> None:
    for name in HOOK_NAMES:
        assert (HOOKS / name).stat().st_mode & 0o777 == 0o755


# ------------------------------------------------------------------------ .gitignore


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        ("PLAN.md", True),
        ("notes/todo.md", True),
        (".env", True),
        ("src/.env", True),
        ("configs/prod.env", True),
        ("docs/roadmap.md", True),
        ("src/x.py", False),
        ("docs/architecture.md", False),
    ],
)
def test_gitignore_behaviour(repo: Repo, path: str, ignored: bool) -> None:
    repo.write(path, "x\n")
    proc = repo.git("check-ignore", "-q", "--", path, check=False)
    assert proc.returncode == (0 if ignored else 1), path


def test_gitignore_matches_policy() -> None:
    policy = tomllib.loads((REPO_ROOT / "tools/guard/policy.toml").read_text(encoding="utf-8"))
    top, docs = set(), set()
    for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines():
        if line.startswith("!/docs/") and line != "!/docs/":
            docs.add(line[2:])
        elif line.startswith("!/"):
            top.add(line[2:].rstrip("/"))
    assert top == set(policy["paths"]["top_level_allow"])
    assert docs == set(policy["paths"]["docs_allow"])


# ------------------------------------------------------------------------ self-check


def _real_terms_file() -> str | None:
    """Return the private terms file configured for the real repository, if any."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "config", "--get", "guard.privateTermsFile"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or None


def test_own_files_pass_the_guard(repo: Repo) -> None:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        env=repo.env,
        capture_output=True,
        check=True,
    ).stdout.decode()
    files = [f for f in listed.split("\0") if f]
    assert str(GUARD.relative_to(REPO_ROOT)) in files
    for rel in files:
        target = repo.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, target)
        repo.git("add", "-f", "--", rel)
    env = dict(repo.env)
    args = ["staged"]
    real_terms = _real_terms_file()
    if real_terms:
        env["REPO_GUARD_PRIVATE_TERMS"] = real_terms
        args.append("--require-private-terms")
    proc = repo.guard(*args, env=env)
    assert proc.returncode == 0, output(proc)


def test_guard_runs_with_isolated_python() -> None:
    proc = subprocess.run(
        [sys.executable, "-I", str(GUARD), "--help"], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0
