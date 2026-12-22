"""End-to-end tests for tools/guard/repo_guard.py and the git hook shims.

Every fake secret, e-mail address and home path is assembled at runtime so this
file itself contains nothing secret-shaped.
"""

from __future__ import annotations

import base64
import os
import shutil
import struct
import subprocess
import sys
import time
import tomllib
import zlib
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import (
    GUARD,
    HOOKS,
    IDENTITY_EMAIL,
    REPO_ROOT,
    TEST_EMAIL,
    ZERO,
    Repo,
    commit_unchecked,
    fake_aws_key,
    fake_email,
    fake_gitleaks_only_token,
    fake_home_path,
    load_guard_module,
    make_repo,
    output,
)

PRIVATE_TERM = "bluefalcon" + "-internal"
LATIN_TERM = "caf" + "é" + "-noir"
ENV_ONLY_TERM = "greenheron" + "-draft"
SCISSORS = "# " + "-" * 24 + " >8 " + "-" * 24
SCISSORS_NOTE = "# Do not modify or remove the line above.\n# Everything below it will be ignored."
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + bytes(range(64))
GIF_BYTES = (
    b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00"
    b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
)
HOOK_NAMES = ("pre-commit", "pre-merge-commit", "commit-msg", "pre-push")


def fake_github_token() -> str:
    return "gh" + "p_" + ("a1B2c3D4e5" * 4)[:36]


def key_block_label() -> str:
    """The armour label of an OpenSSH key block, split so this file passes the guard."""
    return "OPENSSH PRIVATE" + " KEY"


def fake_aws_key_line() -> str:
    line = "key " + "AKIA" + "Q7X2" * 4 + "\n"
    return line if len(line) % 2 == 0 else " " + line


def co_author_line() -> str:
    return "Co-authored" + "-by: Someone <" + TEST_EMAIL + ">"


def real_png(text: bytes = b"") -> bytes:
    """A valid 4x4 greyscale PNG, with an optional text chunk holding ``text``."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + crc

    pixels = b"".join(b"\x00" + bytes(range(row * 4, row * 4 + 4)) for row in range(4))
    chunks = [chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 0, 0, 0, 0))]
    if text:
        chunks.append(chunk(b"tEXt", b"Comment\x00" + text))
    chunks += [chunk(b"IDAT", zlib.compress(pixels)), chunk(b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunks)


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


def assert_rejected(proc: subprocess.CompletedProcess[str], rule: str) -> None:
    assert proc.returncode != 0, output(proc)
    assert f"{rule}: " in output(proc), output(proc)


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


LONG_VALUE = "correct" + "horse9battery"
LONG_PHRASE = "correct horse " + "battery staple"


@pytest.mark.parametrize(
    "line",
    [
        f'password = "{LONG_VALUE}"',
        f'"password": "{LONG_VALUE}",',
        f"'api_key' : '{LONG_VALUE}'",
        f'token := "{LONG_VALUE}"',
        f'"secret" => "{LONG_VALUE}"',
        f"PASSWORD={LONG_VALUE}",
        f"export DB_PASSWORD={LONG_VALUE}",
        f"  API_KEY: {LONG_VALUE}",
        f"SECRET_VALUE={LONG_VALUE}",
        f"MODE=1 TOKEN={LONG_VALUE} run",
        f'passwd = "{LONG_VALUE}"',
        f'"password": "{LONG_PHRASE}",',
        f'token := "{LONG_PHRASE}"',
        f'"secret" => "{LONG_PHRASE}"',
        f'passwd = "{LONG_PHRASE}"',
        f"DB_PASSWD={LONG_VALUE}",
        f"ACCESS_KEY={LONG_VALUE}",
        f"DBPASSWORD={LONG_VALUE}",
        f"APP__DB__PASSWORD={LONG_VALUE}",
        f"DB_PASS={LONG_VALUE}",
        f"DB_PWD={LONG_VALUE}",
        f"PASSPHRASE={LONG_VALUE}",
        f"AWS_SECRET_ACCESS_KEY={LONG_VALUE}",
        f"PRIVATE_KEY={LONG_VALUE}",
        f"API_KEY:     {LONG_VALUE}",
        f'  - "DB_PASSWORD={LONG_VALUE}",',
        f'SECRET_KEY = "{LONG_VALUE}"',
        f'aws_secret_access_key = "{LONG_VALUE}"',
        f"cfg['token'] = '{LONG_VALUE}'",
        f'os.environ["DB_PASSWORD"] = "{LONG_VALUE}"',
        f'token = b"{LONG_VALUE}"',
        f"postgres://bob:{LONG_VALUE}@db/app",
    ],
)
def test_credential_assignments_are_rejected(repo: Repo, line: str) -> None:
    proc = repo.guard("text", stdin=line + "\n")
    assert_rejected(proc, "secret: text:1")
    assert "possible credential" in output(proc)
    assert LONG_VALUE not in output(proc)
    assert LONG_PHRASE not in output(proc)


@pytest.mark.parametrize(
    "line",
    [
        'TOKEN = os.environ["DEPLOY_TOKEN_2026_LONG"]',
        "PASSWORD=$DB_PASSWORD_2026_LONG",
        "TOKEN: ${{ secrets.DEPLOY_TOKEN_12345 }}",
        "SECRET=<your-secret-goes-here-1>",
        "PASSWORD=changeme1",
        "PASSWORD=" + "correcthorse" + "battery",
        "token = settings.deploy_token_v2",
        "TOKEN = load_deploy_token_v2(x)",
        "BYPASS=run-number-2026-12",
        "https://example.com:8080/a?b=1@c",
        "postgres://user:${DB_PASSWORD_1}@db/app",
        "postgres://user:password@db/app",
        "postgres://user:pass1@db/app",
        'SECRET_KEY = "load-from-the-vault"',
        'SECRET_KEY = "changeme1"',
        'SECRET_KEY = "${DEPLOY_SECRET_2026}"',
        'token_type = "2 invalid parameters found"',
        "OLDPWD=/work/run-2026-12-21",
        "MAX_TOKENS=1234567890123456789",
        "token = tokenizer.decode_with_offsets2(x)",
        '"password": "short"',
    ],
)
def test_references_and_placeholders_are_no_credentials(repo: Repo, line: str) -> None:
    proc = repo.guard("text", stdin=line + "\n")
    assert proc.returncode == 0, output(proc)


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
        ("configs/prod.env.local", "forbidden-name"),
        ("configs/signing.p8", "forbidden-name"),
        ("fixtures/notes.md", "prose"),
        ("fixtures/logs/notes.md", "prose"),
        ("benchmarks/notes.txt", "prose"),
        ("src/notes.html", "prose"),
        ("src/notes.htm", "prose"),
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
        ("configs/server.ppk", "forbidden-name"),
        ("configs/prod.tfvars", "forbidden-name"),
        ("configs/prod.tfstate.backup", "forbidden-name"),
        ("src/pkg/notes.txt", "prose"),
        ("src/pkg/paper.tex", "prose"),
        ("src/pkg/notes.mdown", "prose"),
        ("tools/report.qmd", "prose"),
    ],
)
def test_forbidden_paths_rejected(repo: Repo, path: str, rule: str) -> None:
    proc = repo.add_commit({path: "x = 1\n"})
    assert_rejected(proc, rule)
    assert not repo.head_exists()


@pytest.mark.parametrize(
    "path",
    [
        "src/pkg/README.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/ISSUE_TEMPLATE/bug.md",
        "fixtures/logs/job.txt",
    ],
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
    proc = repo.add_commit({"src/a.cfg": "owner: " + fake_email() + "\n"})
    assert_rejected(proc, "personal-data")
    assert fake_email() not in output(proc)
    proc = repo.add_commit({"src/a.cfg": "owner: " + TEST_EMAIL + "\n"})
    assert proc.returncode == 0, output(proc)


def test_home_path_rejected(repo: Repo) -> None:
    proc = repo.add_commit({"src/a.cfg": "log: " + fake_home_path() + "\n"})
    assert_rejected(proc, "personal-data")


def test_private_term_in_content_rejected_without_naming_it(terms_repo: Repo) -> None:
    proc = terms_repo.add_commit({"src/a.cfg": "Project " + PRIVATE_TERM.upper() + "\n"})
    assert_rejected(proc, "private-term")
    assert "src/a.cfg:1: matches private terms line 3" in output(proc)
    assert PRIVATE_TERM.lower() not in output(proc).lower()


def test_private_term_regex_in_content_rejected(terms_repo: Repo) -> None:
    proc = terms_repo.add_commit({"src/a.cfg": "uses the SECCRET-CODENAME build\n"})
    assert_rejected(proc, "private-term")
    assert "codename" not in output(proc).lower()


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
    terms_repo.write("src/a.cfg", "about " + PRIVATE_TERM + "\n")
    terms_repo.git("add", "src/a.cfg")
    proc = terms_repo.guard("staged", env=env)
    assert proc.returncode == 1, output(proc)
    assert "private terms line 3" in output(proc)
    terms_repo.write("src/a.cfg", "about " + ENV_ONLY_TERM + "\n")
    terms_repo.git("add", "src/a.cfg")
    proc = terms_repo.guard("staged", env=env)
    assert proc.returncode == 1, output(proc)
    assert "private terms (env) line 1" in output(proc)


# ---------------------------------------------------------- encodings and binaries


def test_utf16_with_bom_is_scanned(repo: Repo) -> None:
    content = ("owner: " + fake_email() + "\n").encode("utf-16")
    assert_rejected(repo.add_commit({"src/a.cfg": content}), "personal-data")


def test_utf16_without_bom_goes_to_gitleaks(repo: Repo) -> None:
    content = ("# charge with " + fake_gitleaks_only_token() + "\n").encode("utf-16-le")
    proc = repo.add_commit({"src/a.cfg": content})
    assert_rejected(proc, "gitleaks")
    assert fake_gitleaks_only_token() not in output(proc)


def test_utf32_is_scanned(repo: Repo) -> None:
    content = ("log " + fake_home_path() + "\n").encode("utf-32-le")
    assert_rejected(repo.add_commit({"src/a.cfg": content}), "personal-data")


def test_text_with_leading_nul_rejected_as_binary(repo: Repo) -> None:
    content = b"\x00" + ("owner: " + fake_email() + "\n").encode()
    assert_rejected(repo.add_commit({"src/a.cfg": content}), "binary")


def test_binary_rejected_unless_allowlisted(repo: Repo) -> None:
    assert_rejected(repo.add_commit({"src/weights.dat": bytes(range(256)) * 4}), "binary")
    repo.git("rm", "-q", "--cached", "src/weights.dat")
    proc = repo.add_commit({"src/logo.png": PNG_BYTES, "src/anim.GIF": b"GIF89a\x00\x01"})
    assert proc.returncode == 0, output(proc)


@pytest.mark.parametrize(
    "bom", [b"\xff\xfe", b"\xfe\xff", b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff"]
)
def test_bom_followed_by_ascii_is_rejected(repo: Repo, bom: bytes) -> None:
    proc = repo.add_commit({"src/a.cfg": bom + fake_aws_key_line().encode()})
    assert_rejected(proc, "secret")


def test_utf16_text_followed_by_raw_ascii_is_rejected(repo: Repo) -> None:
    content = ("hello world\n" * 350).encode("utf-16-le") + fake_aws_key_line().encode()
    assert_rejected(repo.add_commit({"src/a.cfg": content}), "secret")


@pytest.mark.parametrize(
    "tail",
    [
        b"".join(bytes([c]) + b"\x00" for c in fake_aws_key().encode()),
        ("key " + fake_aws_key()).encode("utf-16-be"),
        fake_aws_key()[:8].encode() + b"\x00" + fake_aws_key()[8:].encode(),
    ],
)
def test_nul_after_long_prefix_is_still_checked(repo: Repo, tail: bytes) -> None:
    proc = repo.add_commit({"src/a.cfg": b"x" * 9000 + b"\n" + tail + b"\n"})
    assert_rejected(proc, "secret")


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
    proc = terms_repo.add_commit({"src/a.cfg": content})
    assert_rejected(proc, "private-term")
    assert "private terms line 5" in output(proc)


@pytest.mark.parametrize("path", [f"notes-{PRIVATE_TERM}/x.txt", f"src/{PRIVATE_TERM}.txt"])
def test_private_term_in_path_never_printed(terms_repo: Repo, path: str) -> None:
    proc = terms_repo.add_commit({path: "x\n"})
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
    assert "green" not in output(proc), output(proc)
    assert "draft" not in output(proc), output(proc)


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
    assert "author" in output(proc)
    assert "committer" in output(proc)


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
        ("feat: x\n\nGenerated" + "-by: some tool\n", "attribution"),
        ("feat: x\n\nAssisted" + "-by: some tool\n", "attribution"),
        ("feat: x\n\nCo-developed" + "-by: someone\n", "attribution"),
        ("feat: x\n\nhelped" + "-BY: someone\n", "attribution"),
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


def test_verbose_commit_diff_below_scissors_is_checked(repo: Repo, tmp_path: Path) -> None:
    msg = tmp_path / "msg.txt"
    diff = "diff --git a/src/a.py b/src/a.py\n-TOKEN_VALUE = " + fake_github_token() + "\n"
    msg.write_text("feat: x\n" + SCISSORS + "\n" + SCISSORS_NOTE + "\n" + diff, encoding="utf-8")
    proc = repo.guard("message", str(msg))
    assert_rejected(proc, "secret")
    assert "checked as message text" in output(proc)
    msg.write_text("feat: x\n\nkey " + fake_github_token() + "\n", encoding="utf-8")
    proc = repo.guard("message", str(msg))
    assert_rejected(proc, "secret")
    assert "checked as message text" not in output(proc)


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
    commit_unchecked(repo, {"src/b.cfg": "owner " + fake_email() + "\n"})
    repo.git("checkout", "-q", "main")
    proc = repo.git("merge", "--no-ff", "-m", "Merge feature", "feature", check=False)
    assert_rejected(proc, "personal-data")


# -------------------------------------------------------------------------- pre-push


def test_no_verify_commit_rejected_at_push(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    commit_unchecked(repo, {"src/a.cfg": "owner: " + fake_email() + "\n"})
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
    commit_unchecked(repo, {"src/b.cfg": "log " + fake_home_path() + "\n"})
    assert_rejected(repo.git("push", "origin", "feature", check=False), "personal-data")


def test_stale_remote_tracking_refs_are_not_trusted(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path, "private.git")
    commit_unchecked(repo, {"src/a.cfg": "owner " + fake_email() + "\n"})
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
    commit_unchecked(repo, {"src/a.cfg": "owner " + fake_email() + "\n"})
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    proc = repo.guard("push", "origin", stdin=f"refs/heads/main {head} refs/heads/main {ZERO}\n")
    assert proc.returncode == 1, output(proc)
    delete = f"(delete) {ZERO} refs/heads/main {head}\n"
    assert repo.guard("push", "origin", stdin=delete).returncode == 0


@pytest.mark.parametrize("remote", ["origin", "-h", "--help", "--"])
def test_pre_push_hook_checks_a_push_to_any_remote_name(repo: Repo, remote: str) -> None:
    commit_unchecked(repo, {"src/a.cfg": "owner " + fake_email() + "\n"})
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    proc = repo.run([str(HOOKS / "pre-push"), remote, "url"], push_line(head))
    assert_rejected(proc, "personal-data")


def test_commit_msg_hook_accepts_any_file_name(repo: Repo) -> None:
    repo.write("-h", "feat: x\n\n" + fake_email() + "\n")
    assert_rejected(repo.run([str(HOOKS / "commit-msg"), "-h"]), "personal-data")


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


# ------------------------------------------------------------- terms of several words

WORDS_TERM = "amber" + " otter " + "launch"


@pytest.fixture
def words_repo(repo: Repo, tmp_path: Path) -> Repo:
    """A repository with a private term of three words and a regex term."""
    terms = tmp_path / "words.list"
    terms.write_text(f"{WORDS_TERM}\nre:zinc\\s+heron\n", encoding="utf-8")
    repo.env["REPO_GUARD_PRIVATE_TERMS"] = str(terms)
    return repo


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("about the Amber otter launch", 1),
        ("amber  otter \t launch", 1),
        ("amber\r\notter\r\nlaunch", 1),
        ("x = 1\n# the amber\n#   otter launch", 2),
        ("    // amber\n    // otter\n    // launch", 1),
        ("/**\n * amber otter\n * launch\n */", 2),
        ("> > amber otter\n> > launch", 1),
        ("-- amber otter\n-- launch", 1),
        ("; amber otter\n;launch", 1),
        ("# amber otter\n#\n# launch", 1),
        ('x = (\n    "the amber "\n    "otter launch"\n)', 2),
        ("'amber otter' \\\n    f' launch'", 1),
        ("echo amber \\\n  otter launch", 1),
        ("zinc heron", 1),
    ],
)
def test_term_of_several_words_matches_across_spacing(
    words_repo: Repo, text: str, line: int
) -> None:
    proc = words_repo.guard("text", stdin=text + "\n")
    assert proc.returncode == 1, output(proc)
    assert f"private-term: text:{line}: matches private terms (env) line" in output(proc)
    assert "otter" not in output(proc).lower()


@pytest.mark.parametrize(
    "text",
    [
        "The amber lamp is on.\nAn otter swims.\nThe launch is on Monday.",
        "amber otter.\nLaunch day",
        "amberotterlaunch",
        "amber otter # launch",
        "amber otter\n- launch",
        '"amber",\n"otter",\n"launch"',
        "zinc\nheron",
    ],
)
def test_term_of_several_words_ignores_unrelated_words(words_repo: Repo, text: str) -> None:
    proc = words_repo.guard("text", stdin=text + "\n")
    assert proc.returncode == 0, output(proc)


def test_wrapped_term_blocks_a_file_and_a_message(words_repo: Repo) -> None:
    wrapped = WORDS_TERM.replace(" launch", "\n# launch")
    proc = words_repo.add_commit({"src/a.py": f"x = 1\n# {wrapped}\n"})
    assert_rejected(proc, "private-term: src/a.py:2")
    words_repo.git("reset", "-q")
    message = "feat: x\n\nPrepare the " + WORDS_TERM.replace(" otter", "\notter")
    proc = words_repo.add_commit({"src/b.py": "x = 1\n"}, message)
    assert_rejected(proc, "private-term: commit-message:3")


@pytest.mark.parametrize(
    "text",
    [
        "amber" + "\n" * 300_000,
        "amber\n" + "/" * 300_000,
        "amber\n" + "# " * 150_000,
        "amber" + "' " * 150_000,
        "amber otter\n" * 30_000,
    ],
)
def test_term_of_several_words_is_linear(text: str) -> None:
    (term,) = load_guard_module().parse_private_terms(WORDS_TERM)
    start = time.monotonic()
    assert list(term.regex.finditer(text)) == []
    assert time.monotonic() - start < 2.0


def test_byte_order_marks_do_not_disable_a_term(repo: Repo, tmp_path: Path) -> None:
    terms = tmp_path / "bom.list"
    terms.write_text(f"\ufeff{PRIVATE_TERM}\n\ufeff{WORDS_TERM}\n", encoding="utf-8")
    env = dict(repo.env, REPO_GUARD_PRIVATE_TERMS=str(terms))
    proc = repo.guard("text", stdin=f"about {PRIVATE_TERM}\nand {WORDS_TERM}\n", env=env)
    assert_rejected(proc, "private-term: text:1")
    assert_rejected(proc, "private-term: text:2")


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
        "PuT" + "TY-User-Key-File-3: ssh-ed25519",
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
    commit_unchecked(repo, {"src/b.cfg": "owner " + fake_email() + "\n"})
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


# ------------------------------------------------------------- gitleaks coverage


# A tar archive is recognised by this marker at byte 257 of a file; scan files start
# with one extra line, so the marker sits at offset 256 of the text.
TAR_MARKED_TEXT = "x" * 256 + "ustar"


@pytest.mark.parametrize(
    "prefix", ["%PDF-1.4", "MZ", "{\\rtf1", "%!PS", "BZh91", "MSCF", "PK\x03\x04"]
)
def test_text_starting_with_a_format_marker_is_still_scanned(repo: Repo, prefix: str) -> None:
    token = fake_gitleaks_only_token()
    proc = repo.guard("text", stdin=prefix + "\ncharge " + token + "\n")
    assert_rejected(proc, "gitleaks")
    assert "text:2: gitleaks rule" in output(proc)
    assert "unscannable" not in output(proc)
    assert token not in output(proc)


def test_gitleaks_allow_comment_does_not_hide_a_secret(repo: Repo) -> None:
    token = fake_gitleaks_only_token()
    proc = repo.guard("text", stdin=f"charge {token} # gitleaks" + ":allow\n")
    assert_rejected(proc, "gitleaks: text:1")
    assert token not in output(proc)


def test_text_gitleaks_skips_is_unscannable(repo: Repo) -> None:
    token = fake_gitleaks_only_token()
    proc = repo.guard("text", stdin=TAR_MARKED_TEXT + "\ncharge " + token + "\n")
    assert_rejected(proc, "unscannable")
    assert token not in output(proc)


def test_format_marked_file_is_scanned_at_commit(repo: Repo) -> None:
    proc = repo.add_commit({"src/billing.rtf": "{\\rtf1\ncharge " + fake_gitleaks_only_token()})
    assert_rejected(proc, "gitleaks")
    assert "src/billing.rtf:2: gitleaks rule" in output(proc)


def test_unscannable_file_blocks_commit(repo: Repo) -> None:
    content = TAR_MARKED_TEXT + "\ncharge " + fake_gitleaks_only_token()
    proc = repo.add_commit({"src/billing.py": content})
    assert_rejected(proc, "unscannable")
    assert "src/billing.py" in output(proc)


@pytest.mark.parametrize("name", ["MZ", "%!PS Dev", "PK Dev"])
def test_name_starting_with_a_format_marker_is_accepted(repo: Repo, name: str) -> None:
    repo.git("config", "user.name", name)
    proc = repo.add_commit({"src/a.py": "x = 1\n"})
    assert proc.returncode == 0, output(proc)


def test_gitleaks_line_numbers_and_empty_text(repo: Repo) -> None:
    proc = repo.guard("text", stdin="a\nb\ncharge " + fake_gitleaks_only_token() + "\n")
    assert_rejected(proc, "gitleaks")
    assert "text:3: gitleaks rule" in output(proc)
    assert repo.guard("text", stdin="").returncode == 0


def test_real_png_passes(repo: Repo) -> None:
    proc = repo.add_commit({"src/logo.png": real_png(), "src/anim.gif": GIF_BYTES})
    assert proc.returncode == 0, output(proc)


@pytest.mark.parametrize(
    ("payload", "rule"),
    [
        ("owner " + fake_email(), "personal-data"),
        ("log " + fake_home_path(), "personal-data"),
        ("for " + PRIVATE_TERM, "private-term"),
        ("charge " + fake_gitleaks_only_token() + "\n", "gitleaks"),
    ],
)
def test_allowlisted_binary_gets_every_content_rule(
    terms_repo: Repo, payload: str, rule: str
) -> None:
    proc = terms_repo.add_commit({"src/logo.png": real_png(payload.encode())})
    assert_rejected(proc, rule)
    assert PRIVATE_TERM not in output(proc)


def test_invalid_utf8_byte_does_not_hide_utf8_term(terms_repo: Repo) -> None:
    content = ("menu: " + LATIN_TERM + "\n").encode("utf-8") + b"\xff\n"
    proc = terms_repo.add_commit({"src/a.cfg": content})
    assert_rejected(proc, "private-term")


# ------------------------------------------------------------------------- names


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        (fake_email() + ".py", "personal-data"),
        (fake_aws_key() + ".py", "secret"),
        (fake_gitleaks_only_token(), "gitleaks"),
    ],
)
def test_secret_shaped_path_is_rejected_and_never_printed(repo: Repo, name: str, rule: str) -> None:
    path = "src/" + name
    repo.write(path, "x\n")
    repo.git("add", "-f", "--", path)
    proc = repo.guard("staged")
    assert_rejected(proc, rule)
    assert name.removesuffix(".py") not in output(proc)
    if rule == "gitleaks":
        assert "<hidden path, " in output(proc)


def test_control_characters_in_path_are_escaped(repo: Repo) -> None:
    path = "src/a\nprose: forged\x1b[2J.txt"
    repo.write(path, "x\n")
    repo.git("add", "-f", "--", path)
    proc = repo.guard("staged")
    assert_rejected(proc, "prose")
    assert "\\x0a" in output(proc)
    assert "\\x1b" in output(proc)
    assert "\x1b" not in output(proc)
    assert not any(line.startswith("prose: forged") for line in output(proc).splitlines())


@pytest.mark.parametrize(
    ("ref", "value", "rule"),
    [
        ("refs/heads/" + fake_email(), fake_email(), "personal-data"),
        (
            "refs/heads/feature/" + fake_gitleaks_only_token(),
            fake_gitleaks_only_token(),
            "gitleaks",
        ),
    ],
)
def test_secret_shaped_ref_name_is_rejected_and_never_printed(
    repo: Repo, tmp_path: Path, ref: str, value: str, rule: str
) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    proc = repo.git("push", "origin", f"HEAD:{ref}", check=False)
    assert_rejected(proc, rule)
    assert value not in output(proc)


def test_home_path_in_ref_name_is_rejected_and_masked(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    proc = repo.git("push", "origin", "HEAD:refs/heads/fix" + fake_home_path(), check=False)
    assert_rejected(proc, "personal-data")
    assert "alice" not in output(proc)


@pytest.mark.parametrize(
    ("name", "rule"),
    [
        (fake_email(), "personal-data"),
        ("Dev " + fake_home_path(), "personal-data"),
        ("Dev " + fake_aws_key(), "secret"),
        ("Dev " + fake_gitleaks_only_token(), "gitleaks"),
    ],
)
def test_identity_name_is_checked(repo: Repo, name: str, rule: str) -> None:
    repo.git("config", "user.name", name)
    proc = repo.add_commit({"src/a.py": "x = 1\n"})
    assert_rejected(proc, rule)
    assert "staged author" in output(proc)
    assert name.removeprefix("Dev ") not in output(proc)


# --------------------------------------------------------------- object headers


def craft_commit(repo: Repo, extra_headers: str) -> str:
    """Write a commit object on top of HEAD with extra raw header lines; return its id."""
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    tree = repo.git("rev-parse", "HEAD^{tree}").stdout.strip()
    ident = f"Guard Tester <{IDENTITY_EMAIL}> 1700000000 +0000"
    raw = (
        f"tree {tree}\nparent {head}\nauthor {ident}\ncommitter {ident}\n"
        f"{extra_headers}\nfeat: crafted\n"
    )
    proc = repo.run(["git", "hash-object", "-t", "commit", "-w", "--literally", "--stdin"], raw)
    assert proc.returncode == 0, output(proc)
    return proc.stdout.strip()


def push_line(oid: str, ref: str = "refs/heads/main") -> str:
    return f"{ref} {oid} {ref} {ZERO}\n"


ARMOUR_BEGIN = "-----BEGIN SSH SIGNATURE-----"
ARMOUR_END = "-----END SSH SIGNATURE-----"
GOOD_SIGNATURE = (
    f"gpgsig {ARMOUR_BEGIN}\n " + "U1NIU0lH" * 8 + "\n \n " + "QUJD" * 5 + "=\n =QUJD\n"
    f" {ARMOUR_END}\n"
)
PGP_BEGIN = "-----BEGIN PGP SIGNATURE-----"
PGP_END = "-----END PGP SIGNATURE-----"
PGP_DATA = " " + "wsFcBAAB" * 8 + "\n " + "QUJD" * 5 + "=\n =QUJD\n"
# The form GitHub writes on the commits it signs: an empty line after END.
GITHUB_SIGNATURE = f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} {PGP_END}\n \n"


def armoured(*header_lines: str, blank: bool = True) -> str:
    """Return a PGP signature header with armour ``Key: value`` lines before the data."""
    lines = "".join(f" {line}\n" for line in header_lines)
    return f"gpgsig {PGP_BEGIN}\n{lines}" + (" \n" if blank else "") + f"{PGP_DATA} {PGP_END}\n"


@pytest.mark.parametrize(
    ("headers", "passes"),
    [
        ("", True),
        (GOOD_SIGNATURE, True),
        (GITHUB_SIGNATURE, True),
        (GITHUB_SIGNATURE.replace("gpgsig ", "gpgsig-sha256 "), True),
        (armoured("Version: GnuPG v1", "Comment: signed on the build host"), True),
        (armoured("Hash: SHA256") + " \n \n", True),
        (armoured("Version: GnuPG v1", blank=False), False),
        (armoured("X-Note: hello"), False),
        (armoured("Comment: café"), False),
        (armoured("Comment: " + "x" * 201), False),
        (f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} Comment: late\n {PGP_END}\n", False),
        (f"gpgsig {PGP_BEGIN}\n Version: GnuPG v1\n {PGP_END}\n", False),
        (f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} {PGP_END}\n \n trailing\n", False),
        (f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} {ARMOUR_END}\n \n", False),
        (f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} {PGP_END}\n  \n", False),
        (f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} {PGP_END}\n \t\n", False),
        (f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} {PGP_END}\r\n", False),
        (f"gpgsig {PGP_BEGIN}\n \n{PGP_DATA} {PGP_END}\n \r\n", False),
        (armoured("Version: GnuPG v1").replace("PGP SIGNATURE", "SSH SIGNATURE"), False),
        (GITHUB_SIGNATURE.replace("PGP SIGNATURE", "PGP MESSAGE"), False),
        (GITHUB_SIGNATURE.replace("PGP SIGNATURE", key_block_label()), False),
        (GITHUB_SIGNATURE.replace("PGP SIGNATURE", "SIGNED MESSAGE"), True),
        ("encoding ISO-8859-1\n", True),
        ("mergetag object " + "1" * 40 + "\n type commit\n tag v1\n", False),
        ("encoding see " + fake_email() + "\n", False),
        (f"gpgsig {ARMOUR_BEGIN}\n owner " + fake_email() + f"\n {ARMOUR_END}\n", False),
        (f"gpgsig {ARMOUR_BEGIN}\n QUJD\n", False),
        ("note owner " + fake_email() + "\n", False),
        ("X-Note hello\n", False),
    ],
)
def test_commit_headers_are_allowlisted(repo: Repo, headers: str, passes: bool) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    proc = repo.guard("push", "origin", stdin=push_line(craft_commit(repo, headers)))
    if passes:
        assert proc.returncode == 0, output(proc)
    else:
        assert_rejected(proc, "object-header")
        assert fake_email() not in output(proc)


@pytest.mark.parametrize(
    ("value", "rule"),
    [
        (fake_email(), "personal-data"),
        (fake_home_path(), "personal-data"),
        (fake_aws_key(), "secret"),
        (fake_gitleaks_only_token(), "gitleaks"),
    ],
)
def test_signature_armour_headers_get_the_name_rules(repo: Repo, value: str, rule: str) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    oid = craft_commit(repo, armoured("Version: GnuPG v1", f"Comment: {value}"))
    proc = repo.guard("push", "origin", stdin=push_line(oid))
    assert_rejected(proc, rule)
    assert "signature header" in output(proc)
    assert value not in output(proc)


def test_signature_armour_headers_get_the_private_terms(terms_repo: Repo) -> None:
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    oid = craft_commit(terms_repo, armoured(f"Comment: built for {PRIVATE_TERM}"))
    proc = terms_repo.guard("push", "origin", stdin=push_line(oid))
    assert_rejected(proc, "private-term")
    assert PRIVATE_TERM.lower() not in output(proc).lower()


def test_commit_signed_the_way_github_signs_passes_the_history_scan(repo: Repo) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    tree = repo.git("rev-parse", "HEAD^{tree}").stdout.strip()
    raw = (
        f"tree {tree}\nparent {head}\n"
        f"author Guard Tester <{IDENTITY_EMAIL}> 1700000000 +0000\n"
        "committer GitHub <noreply@github.com> 1700000000 +0000\n"
        f"{GITHUB_SIGNATURE}\nfeat: squashed change (#1)\n"
    )
    proc = repo.run(["git", "hash-object", "-t", "commit", "-w", "--stdin"], raw)
    assert proc.returncode == 0, output(proc)
    repo.git("update-ref", "HEAD", proc.stdout.strip())
    proc = repo.guard("history")
    assert proc.returncode == 0, output(proc)


def test_unprintable_and_private_header_names_are_not_printed(terms_repo: Repo) -> None:
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    oid = craft_commit(terms_repo, PRIVATE_TERM + " x\nX-" + PRIVATE_TERM + " y\n")
    proc = terms_repo.guard("push", "origin", stdin=push_line(oid))
    assert_rejected(proc, "object-header")
    assert "(unprintable name)" in output(proc)
    assert PRIVATE_TERM.lower() not in output(proc).lower()


def test_tag_name_header_is_checked(terms_repo: Repo, tmp_path: Path) -> None:
    add_remote(terms_repo, tmp_path)
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    terms_repo.git("tag", "-a", f"rel-{PRIVATE_TERM}", "-m", "release")
    proc = terms_repo.git(
        "push", "origin", f"refs/tags/rel-{PRIVATE_TERM}:refs/tags/v1", check=False
    )
    assert_rejected(proc, "private-term")
    assert PRIVATE_TERM.lower() not in output(proc).lower()


def test_malformed_tag_target_is_not_printed(repo: Repo) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    ident = f"Guard Tester <{IDENTITY_EMAIL}> 1700000000 +0000"
    raw = f"object {head}\n key {fake_aws_key()}\ntype commit\ntag v1\ntagger {ident}\n\nrelease\n"
    proc = repo.run(["git", "hash-object", "-t", "tag", "-w", "--literally", "--stdin"], raw)
    tag = proc.stdout.strip()
    proc = repo.guard("push", "origin", stdin=push_line(tag, "refs/tags/v1"))
    assert proc.returncode != 0, output(proc)
    assert fake_aws_key() not in output(proc)


def test_tag_headers_are_allowlisted(repo: Repo) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    ident = f"Guard Tester <{IDENTITY_EMAIL}> 1700000000 +0000"
    raw = f"object {head}\ntype commit\ntag v1\ntagger {ident}\nextra x\n\nrelease\n"
    proc = repo.run(["git", "hash-object", "-t", "tag", "-w", "--literally", "--stdin"], raw)
    oid = proc.stdout.strip()
    proc = repo.guard("push", "origin", stdin=push_line(oid, "refs/tags/v1"))
    assert_rejected(proc, "object-header")


# --------------------------------------------------------------- signature contents


def armour_block(label: str, data: bytes, width: int = 64) -> str:
    """Return ``data`` as an armoured block, the way gpg and ssh-keygen wrap it."""
    text = base64.b64encode(data).decode()
    lines = [text[i : i + width] for i in range(0, len(text), width)]
    if label == "PGP SIGNATURE":
        lines = ["", *lines, "=QUJD"]
    return "\n".join([f"-----BEGIN {label}-----", *lines, f"-----END {label}-----"]) + "\n"


def signer_bytes(signer: str) -> bytes:
    """Encode a signer as UTF-8; surrogate escapes stand for any other byte."""
    return signer.encode("utf-8", "surrogateescape")


def pgp_block(signer: str = "") -> str:
    """An OpenPGP signature; ``signer`` fills the subpacket gpg adds for an e-mail key id."""
    hashed = b"\x16\x21\x04" + bytes(range(0xA0, 0xB4)) + b"\x05\x02\x65\x53\xf1\x00"
    if signer:
        hashed += bytes([len(signer_bytes(signer)) + 1, 28]) + signer_bytes(signer)
    body = b"\x04\x00\x01\x08" + struct.pack(">H", len(hashed)) + hashed
    body += b"\x00\x0a\x09\x10" + bytes(range(0xAC, 0xB4)) + b"\x12\x34\x08\x00" + b"\x9d" * 256
    return armour_block("PGP SIGNATURE", b"\x89" + struct.pack(">H", len(body)) + body)


def ssh_block(signer: str = "") -> str:
    """An SSH signature by a hardware key; ``signer`` is the key id of its certificate."""

    def field(data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + data

    kind = b"sk-ssh-ed25519" + (b"-cert-v01" if signer else b"") + b"@" + b"openssh.com"
    key = field(kind) + field(b"\x9d" * 32) + field(signer_bytes(signer))
    data = b"SSHSIG\x00\x00\x00\x01" + field(key) + field(b"git") + field(b"")
    return armour_block("SSH SIGNATURE", data + field(b"sha512") + field(b"\x9d" * 83), 70)


def push_signed(repo: Repo, kind: str, block: str) -> subprocess.CompletedProcess[str]:
    """Run the push check on a commit or tag that carries a signature block."""
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    if kind == "commit":
        header = "gpgsig " + block.rstrip("\n").replace("\n", "\n ") + "\n"
        return repo.guard("push", "origin", stdin=push_line(craft_commit(repo, header)))
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    ident = f"Guard Tester <{IDENTITY_EMAIL}> 1700000000 +0000"
    raw = f"object {head}\ntype commit\ntag v1\ntagger {ident}\n\nrelease\n{block}"
    proc = repo.run(["git", "hash-object", "-t", "tag", "-w", "--stdin"], raw)
    assert proc.returncode == 0, output(proc)
    return repo.guard("push", "origin", stdin=push_line(proc.stdout.strip(), "refs/tags/v1"))


@pytest.mark.parametrize(
    ("kind", "make_block", "signer", "rule"),
    [
        ("commit", pgp_block, fake_email(), "personal-data"),
        ("commit", ssh_block, fake_email(), "personal-data"),
        ("tag", ssh_block, fake_email(), "personal-data"),
        ("tag", lambda signer: pgp_block(signer) + ssh_block(), fake_email(), "personal-data"),
        ("commit", ssh_block, "jane.doe" + "@" + "openssh.com", "personal-data"),
        ("commit", ssh_block, "ssh-jane" + "@" + "openssh.com", "personal-data"),
        ("commit", ssh_block, "x ssh-rsa-cert-v01" + "@" + "openssh.com", "personal-data"),
        (
            "commit",
            ssh_block,
            "ssh-rsa-cert-v01" + "@" + "openssh.community.io",
            "personal-data",
        ),
        ("commit", pgp_block, "".join("\0" + c for c in fake_email()), "personal-data"),
        (
            "commit",
            pgp_block,
            LATIN_TERM.encode("utf-16-be").decode(errors="surrogateescape"),
            "private-term",
        ),
        (
            "commit",
            pgp_block,
            LATIN_TERM.encode("latin-1").decode(errors="surrogateescape"),
            "private-term",
        ),
        ("commit", pgp_block, fake_aws_key(), "secret"),
        ("commit", pgp_block, PRIVATE_TERM, "private-term"),
        ("tag", ssh_block, LATIN_TERM, "private-term"),
    ],
)
def test_signature_data_gets_the_name_rules(
    terms_repo: Repo, kind: str, make_block: Callable[[str], str], signer: str, rule: str
) -> None:
    proc = push_signed(terms_repo, kind, make_block(signer))
    assert_rejected(proc, rule)
    assert "signature data" in output(proc)
    assert signer.replace("\0", "") not in output(proc)


@pytest.mark.parametrize("kind", ["commit", "tag"])
@pytest.mark.parametrize(
    "block",
    [
        pgp_block(),
        pgp_block(IDENTITY_EMAIL),
        ssh_block(),
        ssh_block(IDENTITY_EMAIL),
    ],
)
def test_signature_without_personal_data_passes(terms_repo: Repo, kind: str, block: str) -> None:
    proc = push_signed(terms_repo, kind, block)
    assert proc.returncode == 0, output(proc)


@pytest.mark.parametrize("kind", ["commit", "tag"])
@pytest.mark.parametrize(
    "block",
    [
        f"{ARMOUR_BEGIN}\nQUJDQ\n{ARMOUR_END}\n",
        f"{ARMOUR_BEGIN}\nQQ==\nQUJDQU\n{ARMOUR_END}\n",
        ssh_block().replace("U1NIU0lH", "U1NI*0lH", 1),
        ssh_block().replace(f"{ARMOUR_END}\n", ""),
        pgp_block().replace("PGP SIGNATURE", "PGP MESSAGE"),
        pgp_block() + "more\n",
    ],
)
def test_signature_that_does_not_decode_is_rejected(repo: Repo, kind: str, block: str) -> None:
    proc = push_signed(repo, kind, block)
    assert proc.returncode == 1, output(proc)
    assert_rejected(proc, "object-header")


# ------------------------------------------------------------- personal data forms


@pytest.mark.parametrize(
    ("text", "passes"),
    [
        ("\\\\wsl.localhost\\Ubuntu\\" + "home" + "\\alice\\run.log", False),
        ("\\\\wsl$\\Ubuntu\\" + "home" + "\\alice", False),
        ('{"log": "\\/' + "home" + '\\/alice\\/run.log"}', False),
        ('{"log": "\\/' + "Users" + '\\/alice"}', False),
        ('{"log": "\\/' + "home" + '\\/runner\\/work"}', True),
        ("\\\\wsl$\\Ubuntu\\" + "home" + "\\runner\\work", True),
    ],
)
def test_escaped_and_backslash_home_paths(repo: Repo, text: str, passes: bool) -> None:
    proc = repo.guard("text", stdin=text + "\n")
    if passes:
        assert proc.returncode == 0, output(proc)
    else:
        assert_rejected(proc, "personal-data")


@pytest.mark.parametrize(
    "line",
    [
        ("s" + "k-") * 66_667,
        "s" + "k-" + "a" * 200_000,
        "Generated by " + "[x]" * 66_667,
        "Generated by " + "[" * 200_000,
        "\\" * 200_000 + "home",
        "TOKEN_" * 33_334,
        "-----BEGIN" * 20_000,
        "TOKEN" * 40_000,
        "token_" * 33_334,
        "TOKEN=" + "a" * 200_000,
        "TOKEN=" * 33_334,
        "a://" * 50_000,
        "a://b:" * 33_334,
    ],
)
def test_patterns_are_linear_on_long_lines(line: str) -> None:
    guard = load_guard_module()
    scanner = guard.Scanner(guard.load_policy(), ())
    start = time.monotonic()
    scanner.check_text(line)
    assert time.monotonic() - start < 2.0


# ------------------------------------------------------------------- push shapes


def test_local_ref_expression_with_spaces_is_accepted(repo: Repo) -> None:
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    stdin = f"main@{{1 minute ago}} {head} refs/heads/main {ZERO}\n"
    proc = repo.guard("push", "origin", stdin=stdin)
    assert proc.returncode == 0, output(proc)


def test_force_push_scans_the_new_history(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    assert repo.add_commit({"src/b.py": "y = 1\n"}).returncode == 0
    assert repo.git("push", "-q", "origin", "main", check=False).returncode == 0
    repo.git("reset", "-q", "--hard", "HEAD~1")
    commit_unchecked(repo, {"src/a.cfg": "owner " + fake_email() + "\n"})
    proc = repo.git("push", "--force", "origin", "main", check=False)
    assert_rejected(proc, "personal-data")


def test_push_creating_and_updating_refs(repo: Repo, tmp_path: Path) -> None:
    add_remote(repo, tmp_path)
    assert repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    assert repo.git("push", "-q", "origin", "main", check=False).returncode == 0
    repo.git("branch", "feature")
    commit_unchecked(repo, {"src/a.cfg": "owner " + fake_email() + "\n"})
    assert_rejected(repo.git("push", "origin", "main", "feature", check=False), "personal-data")
    repo.git("reset", "-q", "--hard", "origin/main")
    assert repo.add_commit({"src/b.py": "y = 1\n"}).returncode == 0
    repo.git("checkout", "-q", "-b", "other")
    commit_unchecked(repo, {"src/b.cfg": "log " + fake_home_path() + "\n"})
    repo.git("checkout", "-q", "main")
    assert_rejected(repo.git("push", "origin", "main", "other", check=False), "personal-data")


def test_follow_tags_push_is_checked(terms_repo: Repo, tmp_path: Path) -> None:
    add_remote(terms_repo, tmp_path)
    assert terms_repo.add_commit({"src/a.py": "x = 1\n"}).returncode == 0
    assert terms_repo.git("push", "-q", "origin", "main", check=False).returncode == 0
    assert terms_repo.add_commit({"src/b.py": "y = 1\n"}).returncode == 0
    terms_repo.git("tag", "-a", "v1", "-m", "release for " + PRIVATE_TERM)
    proc = terms_repo.git("push", "--follow-tags", "origin", "main", check=False)
    assert_rejected(proc, "private-term")


# ------------------------------------------------------ staged and committed changes


def record_change(repo: Repo, how: str, env: dict[str, str] | None = None) -> list[str]:
    """Leave the index staged or commit it unchecked; return the guard command that reads it."""
    if how == "staged":
        return ["staged"]
    repo.git("commit", "-q", "--no-verify", "-m", "feat: x", env=env)
    return ["range", "HEAD~1..HEAD"]


@pytest.mark.parametrize("how", ["staged", "committed"])
def test_file_that_becomes_a_symlink_is_rejected(repo: Repo, how: str) -> None:
    commit_unchecked(repo, {"src/a.cfg": "x = 1\n"})
    path = repo.path / "src" / "a.cfg"
    path.unlink()
    path.symlink_to("target.cfg")
    repo.git("add", "-f", "--", "src/a.cfg")
    proc = repo.guard(*record_change(repo, how))
    assert_rejected(proc, "symlink: src/a.cfg")


@pytest.mark.parametrize("how", ["staged", "committed"])
def test_symlink_that_becomes_a_file_is_scanned(repo: Repo, how: str) -> None:
    path = repo.path / "src" / "a.cfg"
    path.parent.mkdir()
    path.symlink_to("target.cfg")
    repo.git("add", "-f", "--", "src/a.cfg")
    repo.git("commit", "-q", "--no-verify", "-m", "feat: link")
    path.unlink()
    repo.write("src/a.cfg", "owner " + fake_email() + "\n")
    repo.git("add", "-f", "--", "src/a.cfg")
    proc = repo.guard(*record_change(repo, how))
    assert_rejected(proc, "personal-data: src/a.cfg:1")


@pytest.mark.parametrize("how", ["staged", "committed"])
def test_submodule_is_rejected_when_git_ignores_submodules(repo: Repo, how: str) -> None:
    head = commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    repo.git("update-index", "--add", "--cacheinfo", f"160000,{head},src/module")
    args = record_change(repo, how)
    # git diff-tree applies submodule.<name>.ignore only to a submodule that .gitmodules names.
    repo.write(".gitmodules", '[submodule "module"]\n\tpath = src/module\n\turl = ./module\n')
    repo.git("config", "submodule.module.ignore", "all")
    repo.git("config", "diff.ignoreSubmodules", "all")
    assert_rejected(repo.guard(*args), "submodule: src/module")


@pytest.mark.parametrize("how", ["staged", "committed"])
def test_committer_is_checked_when_the_author_is_allowed(repo: Repo, how: str) -> None:
    commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    repo.write("src/b.py", "y = 1\n")
    repo.git("add", "src/b.py")
    env = dict(repo.env, GIT_COMMITTER_EMAIL=TEST_EMAIL)
    proc = repo.guard(*record_change(repo, how, env), env=env)
    assert_rejected(proc, "identity")
    assert "committer: e-mail is not an allowed no-reply address" in output(proc)
    assert "author" not in output(proc)


def test_content_added_only_by_a_merge_commit_is_scanned(repo: Repo) -> None:
    commit_unchecked(repo, {"src/a.py": "x = 1\n"})
    repo.git("checkout", "-q", "-b", "feature")
    commit_unchecked(repo, {"src/b.py": "y = 1\n"})
    repo.git("checkout", "-q", "main")
    commit_unchecked(repo, {"src/c.py": "z = 1\n"})
    repo.git("merge", "-q", "--no-commit", "feature")
    commit_unchecked(repo, {"src/merged.cfg": "owner " + fake_email() + "\n"})
    assert len(repo.git("rev-parse", "HEAD^@").stdout.split()) == 2
    assert_rejected(repo.guard("history"), "personal-data: src/merged.cfg:1")


# ------------------------------------------------------------------ installed copy


def run_installed(
    repo: Repo, cwd: Path, *args: str, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    installed = repo.git_dir() / "repo-guard" / "guard" / "repo_guard.py"
    return subprocess.run(
        [sys.executable, "-I", str(installed), *args],
        cwd=cwd,
        env=repo.env,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def test_installed_copy_reads_owning_repository_terms(
    terms_repo: Repo, terms_file: Path, tmp_path: Path
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    other = make_repo(tmp_path, "other", install=False)
    for cwd in (elsewhere, other.path):
        proc = run_installed(terms_repo, cwd, "text", stdin="about " + PRIVATE_TERM + "\n")
        assert_rejected(proc, "private-term")
        assert PRIVATE_TERM.lower() not in output(proc).lower()
    checkout = subprocess.run(
        [sys.executable, "-I", str(GUARD), "text"],
        cwd=elsewhere,
        env=terms_repo.env,
        input="about " + PRIVATE_TERM + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert checkout.returncode == 0, output(checkout)
    terms_file.rename(tmp_path / "moved.list")
    proc = run_installed(terms_repo, elsewhere, "text", stdin="hello\n")
    assert proc.returncode == 2, output(proc)


def test_doctor_from_installed_copy_needs_a_reference(repo: Repo) -> None:
    proc = run_installed(repo, repo.path, "doctor")
    assert proc.returncode == 1, output(proc)
    assert "no reference copy" in output(proc)


def test_install_validates_terms_before_changing_anything(repo: Repo, tmp_path: Path) -> None:
    policy = repo.git_dir() / "repo-guard" / "guard" / "policy.toml"
    policy.write_text(policy.read_text(encoding="utf-8") + "\n# local edit\n", encoding="utf-8")
    proc = repo.guard("install", "--private-terms", str(tmp_path / "missing.list"))
    assert proc.returncode == 2, output(proc)
    assert "# local edit" in policy.read_text(encoding="utf-8")
    assert repo.git("config", "--get", "guard.privateTermsFile", check=False).returncode == 1


def test_install_removes_files_outside_the_install_set(repo: Repo) -> None:
    installed = repo.git_dir() / "repo-guard"
    stale = installed / "hooks" / "post-checkout"
    stale.write_text("#!/bin/sh\n", encoding="utf-8")
    (installed / "old").mkdir()
    (installed / "old" / "x.py").write_text("x = 1\n", encoding="utf-8")
    assert repo.guard("install").returncode == 0
    assert not stale.exists()
    assert not (installed / "old").exists()
    for name in HOOK_NAMES:
        assert os.access(installed / "hooks" / name, os.X_OK)
    assert repo.guard("doctor").returncode == 0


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
