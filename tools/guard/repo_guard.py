#!/usr/bin/env python3
"""Leak-prevention guard for this repository.

Checks staged changes, commit messages, pushed history, whole trees and free text
against ``policy.toml``. The policy is always read from this script's own directory,
never from the revision being checked, so a branch cannot weaken its own checks.
``install`` copies the guard, its policy and the hook shims into the repository's
git directory, so working-tree edits and branch switches do not change the guard.

Exit codes: 0 clean, 1 violations found, 2 guard or configuration error.
Violations are printed as ``rule-id: location: reason``; matched secrets, the lines
that contain them and private terms are never printed.
"""

from __future__ import annotations

import argparse
import base64
import codecs
import fnmatch
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

EXIT_CLEAN = 0
EXIT_VIOLATIONS = 1
EXIT_ERROR = 2

GUARD_DIR = Path(__file__).resolve().parent
POLICY_FILE = GUARD_DIR / "policy.toml"
HOOK_NAMES = ("pre-commit", "pre-merge-commit", "commit-msg", "pre-push")
# Installed files, relative to the tools directory (and to the install directory).
INSTALL_FILES = (
    "guard/repo_guard.py",
    "guard/policy.toml",
    *(f"hooks/{name}" for name in HOOK_NAMES),
)
INSTALL_DIR_NAME = "repo-guard"
# The git directory that owns this script when it runs as an installed copy, else None.
OWNER_GIT_DIR = (
    GUARD_DIR.parent.parent
    if GUARD_DIR.name == "guard" and GUARD_DIR.parent.name == INSTALL_DIR_NAME
    else None
)
REFERENCE_BRANCH = "refs/heads/main"
SCISSORS_LINE = "# ------------------------ >8 ------------------------"

TERMS_ENV = "REPO_GUARD_PRIVATE_TERMS"
GITLEAKS_ENV_SCRUB = ("GITLEAKS_CONFIG", "GITLEAKS_CONFIG_TOML")
# Exit code requested from gitleaks when it finds leaks; any other non-zero code is an error.
GITLEAKS_LEAK_EXIT = 42
# Rule id of the per-run canary that proves gitleaks scanned a file.
GITLEAKS_CANARY_RULE = "repo-guard-canary"
MAX_TAG_DEPTH = 32

MODE_SYMLINK = "120000"
MODE_SUBMODULE = "160000"
REGULAR_MODES = ("100644", "100755")
OID_RE = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")
ZERO_OID_RE = re.compile(r"0{40}(0{24})?")
# Only the date that git writes, a timestamp and a time zone, may follow the address.
IDENT_RE = re.compile(r"(?P<name>[^<>\n]*?) ?<(?P<email>[^<>]*)>(?: [0-9]{1,12} [+-][0-9]{4})?")
COMMIT_HEADERS = ("tree", "parent", "author", "committer", "encoding", "gpgsig", "gpgsig-sha256")
TAG_HEADERS = ("object", "type", "tag", "tagger")
SIGNATURE_HEADERS = ("gpgsig", "gpgsig-sha256")
HEADER_NAME_RE = re.compile(r"[a-z][a-z0-9-]{0,31}")
ENCODING_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
# The signature formats git writes: OpenPGP, SSH and X.509. No other armour label is
# accepted, so a header cannot carry, say, an armoured key past the content rules.
ARMOUR_BEGIN_RE = re.compile(
    r"-----BEGIN (?P<label>PGP SIGNATURE|SSH SIGNATURE|SIGNED MESSAGE)-----"
)
ARMOUR_BODY_RE = re.compile(r"[A-Za-z0-9+/]*={0,2}|=[A-Za-z0-9+/]{4}")
# The armour header keys of RFC 4880, each with a short printable-ASCII value.
ARMOUR_HEADER_RE = re.compile(r"(?:Version|Comment|MessageID|Hash|Charset): [ -~]{0,200}")
# The SSH key types whose names are shaped like an e-mail address. Each is matched with the
# length that starts its field, so that a longer or an embedded name does not count.
_SECURITY_KEYS = ("sk-ssh-ed25519", "sk-ecdsa-sha2-nistp256", "sk-ecdsa-sha2-nistp384")
_CERTIFIED_KEYS = (
    *("ssh-rsa", "ssh-dss", "ssh-ed25519", "rsa-sha2-256", "rsa-sha2-512"),
    *("ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521", *_SECURITY_KEYS),
)
_SSH_KEY_TYPES = tuple(
    f"{name}@openssh.com".encode()
    for name in (
        *(f"{key}-cert-v01" for key in _CERTIFIED_KEYS),
        *(*_SECURITY_KEYS, *(f"webauthn-{key}" for key in _SECURITY_KEYS[1:])),
    )
)
SSH_KEY_TYPE_RE = re.compile(
    b"|".join(re.escape(len(name).to_bytes(4, "big") + name) for name in _SSH_KEY_TYPES)
)
# Latin-1 text stored with two bytes for each character, as X.509 names can be.
WIDE_TEXT_RE = re.compile(rb"(?:\0[ -~\xa0-\xff]){4,}")
# The lines git takes for the start of the signature at the end of a tag message. An armour
# label that git accepts there but never writes (PGP MESSAGE) is then rejected as malformed.
TAG_SIGNATURE_RE = re.compile(
    r"(?m)^(?=-----BEGIN (?:PGP SIGNATURE|PGP MESSAGE|SSH SIGNATURE|SIGNED MESSAGE)-----)"
)
# What may stand between two words of a private term: spaces, or a line break. Before the break
# there may be a closing quote or a backslash; after it, comment or quote markers and an opening
# quote. The possessive quantifiers and the bounds keep matching linear.
TERM_GAP = (
    r"""(?:[^\S\r\n]*+(?:["'\\][^\S\r\n]*+){0,2}+[\r\n]\s*+"""
    r"""(?:(?:[#>*;]++|/[/*]++|-{2,}+)\s*+){0,4}(?:[A-Za-z]{0,2}["']\s*+)?|[^\S\r\n]++)"""
)

RULE_IDS = (
    "top-level",
    "docs",
    "dot-path",
    "prose",
    "forbidden-name",
    "symlink",
    "submodule",
    "large-file",
    "binary",
    "secret",
    "gitleaks",
    "private-term",
    "personal-data",
    "attribution",
    "identity",
    "ref-target",
    "unscannable",
    "object-header",
)


class GuardError(Exception):
    """A guard or configuration problem; it blocks the hook with exit code 2."""


# --------------------------------------------------------------------------- policy


@dataclass(frozen=True)
class NamedPattern:
    """A compiled regex with a human-readable name used in violation reasons."""

    name: str
    regex: re.Pattern[str]


@dataclass(frozen=True)
class Policy:
    """The parsed contents of ``policy.toml``."""

    top_level_allow: frozenset[str]
    docs_allow: frozenset[str]
    dot_allow: frozenset[str]
    dot_allow_top_level: frozenset[str]
    prose_suffixes: tuple[str, ...]
    prose_allow_globs: tuple[str, ...]
    forbidden_name_globs: tuple[str, ...]
    large_file_allow_globs: tuple[str, ...]
    binary_allow_globs: tuple[str, ...]
    max_file_bytes: int
    secrets: tuple[NamedPattern, ...]
    email: re.Pattern[str]
    email_allow: tuple[re.Pattern[str], ...]
    identity_email_allow: tuple[re.Pattern[str], ...]
    home_paths: tuple[re.Pattern[str], ...]
    home_path_allow: tuple[str, ...]
    attribution: tuple[NamedPattern, ...]
    exempt: dict[str, tuple[str, ...]]


def _compile(pattern: object, where: str) -> re.Pattern[str]:
    if not isinstance(pattern, str) or not pattern:
        raise GuardError(f"policy: {where} must be a non-empty string")
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise GuardError(f"policy: {where} is not a valid regex: {exc}") from exc


def _table(data: dict[str, object], key: str) -> dict[str, object]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise GuardError(f"policy: missing table [{key}]")
    return value


def _strings(table: dict[str, object], key: str) -> tuple[str, ...]:
    value = table.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise GuardError(f"policy: {key} must be a list of non-empty strings")
    return tuple(value)


def _regexes(table: dict[str, object], key: str) -> tuple[re.Pattern[str], ...]:
    return tuple(_compile(p, key) for p in _strings(table, key))


def _positive_int(table: dict[str, object], key: str) -> int:
    value = table.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise GuardError(f"policy: {key} must be a positive integer")
    return value


def _named_patterns(data: dict[str, object], key: str) -> tuple[NamedPattern, ...]:
    entries = data.get(key)
    if not isinstance(entries, list) or not entries:
        raise GuardError(f"policy: missing [[{key}]] entries")
    result = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise GuardError(f"policy: [[{key}]] entry {index} needs name and pattern")
        result.append(NamedPattern(entry["name"], _compile(entry.get("pattern"), key)))
    return tuple(result)


def load_policy(path: Path = POLICY_FILE) -> Policy:
    """Load and validate the policy file; raise GuardError if it is missing or malformed."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise GuardError(f"cannot load policy {path.name}: {exc}") from exc
    paths = _table(data, "paths")
    limits = _table(data, "limits")
    personal = _table(data, "personal_data")
    exempt_table = _table(data, "exempt")
    exempt: dict[str, tuple[str, ...]] = {}
    for rule in exempt_table:
        if rule not in RULE_IDS:
            raise GuardError(f"policy: unknown rule id in [exempt]: {rule}")
        exempt[rule] = _strings(exempt_table, rule)
    return Policy(
        top_level_allow=frozenset(_strings(paths, "top_level_allow")),
        docs_allow=frozenset(_strings(paths, "docs_allow")),
        dot_allow=frozenset(_strings(paths, "dot_allow")),
        dot_allow_top_level=frozenset(_strings(paths, "dot_allow_top_level")),
        prose_suffixes=tuple(s.lower() for s in _strings(paths, "prose_suffixes")),
        prose_allow_globs=_strings(paths, "prose_allow_globs"),
        forbidden_name_globs=tuple(g.lower() for g in _strings(paths, "forbidden_name_globs")),
        large_file_allow_globs=_strings(paths, "large_file_allow_globs"),
        binary_allow_globs=tuple(g.lower() for g in _strings(paths, "binary_allow_globs")),
        max_file_bytes=_positive_int(limits, "max_file_bytes"),
        secrets=_named_patterns(data, "secret"),
        email=_compile(personal.get("email_pattern"), "email_pattern"),
        email_allow=_regexes(personal, "email_allow"),
        identity_email_allow=_regexes(personal, "identity_email_allow"),
        home_paths=_regexes(personal, "home_path_patterns"),
        home_path_allow=_strings(personal, "home_path_allow"),
        attribution=_named_patterns(data, "attribution"),
        exempt=exempt,
    )


# ------------------------------------------------------------------------- decoding


def decode_text(data: bytes) -> str:
    """Decode bytes as UTF-8 (strict, BOM stripped), falling back to latin-1."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def text_views(data: bytes) -> tuple[str, ...]:
    """Return the views of NUL-free text to scan.

    Strict UTF-8 (BOM stripped) gives one view. Otherwise both the UTF-8 view with
    replacement characters and the latin-1 view are returned, so a single invalid byte
    cannot hide UTF-8 text from the rules.
    """
    try:
        return (data.decode("utf-8-sig"),)
    except UnicodeDecodeError:
        return data.decode("utf-8-sig", "replace"), data.decode("latin-1")


def message_views(data: bytes) -> tuple[str, ...]:
    """Return the views of free text, an object message or an allowed binary to scan.

    Text without a NUL byte or a leading UTF-16 byte-order mark has the views of
    ``text_views``. Otherwise the views without NUL bytes and every UTF-16 and UTF-32
    decoding are added, from each possible start, because wide text can follow other text.
    Where one holds byte-order marks or NUL characters, a view without them is added too, so
    they can neither split a word nor join two.
    """
    views = text_views(data)
    marks = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
    if b"\0" not in data and not data.startswith(marks):
        return views
    narrow = data.replace(b"\0", b"")
    for mark in marks:
        narrow = narrow.replace(mark, b"")
    views += text_views(narrow)
    for encoding, width in (("utf-16", 2), ("utf-32", 4)):
        for order in ("le", "be"):
            for start in range(width):
                view = data[start:].decode(f"{encoding}-{order}", "replace")
                clean = view.replace("\ufeff", "").replace("\0", "")
                views += (clean,) if clean == view else (view, clean)
    return views


def _looks_like_text(text: str, mostly_ascii: bool) -> bool:
    sample = text[:4096]
    if not sample or "\0" in sample:
        return False
    printable = sum(1 for c in sample if c.isprintable() or c in "\t\n\r\f")
    ascii_count = sum(1 for c in sample if c < "\x80")
    return printable >= 0.95 * len(sample) and (not mostly_ascii or ascii_count >= len(sample) / 2)


def nul_free_views(data: bytes) -> tuple[str, ...]:
    """Return the latin-1 renderings of a blob that contain no NUL byte."""
    if b"\0" not in data:
        return (data.decode("latin-1"),)
    return (data.decode("latin-1"), data.replace(b"\0", b"").decode("latin-1"))


def decode_blob(data: bytes) -> tuple[str, ...] | None:
    """Return the text views of a blob to scan, or None if it is binary.

    The decision is made on the whole blob. Without any NUL byte the blob is text,
    with the views of ``text_views``. With a NUL byte anywhere, the blob is text only
    if it decodes as plausible UTF-32/UTF-16 (by byte-order mark or NUL pattern); it
    then yields the wide decoding and the views without NUL bytes, and all of them get every
    content rule. Otherwise it is binary (None).

    Invariant: every tracked blob is scanned without its NUL bytes by at least the built-in
    secret patterns, in latin-1 at least. Rejected binaries get only that, via
    ``nul_free_views``; allowed ones get every content rule and gitleaks, also on their
    ``message_views``.
    """
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        candidates: tuple[str, ...] = ("utf-32",)
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        candidates = ("utf-16",)
    elif b"\0" not in data:
        return text_views(data)
    else:
        candidates = ("utf-32-le", "utf-32-be", "utf-16-le", "utf-16-be")
    for encoding in candidates:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if _looks_like_text(text, mostly_ascii=len(candidates) > 1):
            stripped = data.replace(b"\0", b"")
            return text, *dict.fromkeys((stripped.decode("latin-1"), *text_views(stripped)))
    if b"\0" not in data:
        return text_views(data)
    return None


# ------------------------------------------------------------------------------ git


def git_run(args: list[str], stdin: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    """Run git (with replace refs disabled) and return the completed process."""
    env = dict(os.environ, GIT_NO_REPLACE_OBJECTS="1")
    try:
        return subprocess.run(
            ["git", *args], input=stdin, capture_output=True, check=False, env=env
        )
    except OSError as exc:
        raise GuardError(f"cannot run git: {exc}") from exc


def git(args: list[str], stdin: bytes | None = None) -> bytes:
    """Run git and return stdout; raise GuardError on a non-zero exit."""
    proc = git_run(args, stdin)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        reason = detail[-1] if detail else f"exit code {proc.returncode}"
        raise GuardError(f"git {args[0]} failed: {reason}")
    return proc.stdout


def git_config(key: str, bool_type: bool = False, git_dir: Path | None = None) -> str | None:
    """Return a git config value, or None when it is not set.

    Without ``git_dir`` the current directory's repository (if any) is read.
    """
    args = ["config", "--type=bool", "--get", key] if bool_type else ["config", "--get", key]
    proc = git_run(["--git-dir", str(git_dir), *args] if git_dir is not None else args)
    if proc.returncode == 1:
        return None
    if proc.returncode != 0:
        raise GuardError(f"cannot read git config {key}")
    return proc.stdout.decode("utf-8", "replace").strip()


def guard_config(key: str, bool_type: bool = False) -> str | None:
    """Return a guard setting from the current repository, else from the owning one.

    An installed copy also reads the repository it is installed in, so running it
    from another directory (or outside any repository) keeps that repository's
    private-terms settings.
    """
    value = git_config(key, bool_type)
    if value is None and OWNER_GIT_DIR is not None:
        value = git_config(key, bool_type, OWNER_GIT_DIR)
    return value


def decode_path(raw: bytes) -> str:
    """Decode a path reported by git."""
    return raw.decode("utf-8", "replace")


@dataclass(frozen=True)
class Entry:
    """One file entry from the index, a diff or a tree."""

    path: str
    mode: str
    oid: str


def parse_raw_diff(output: bytes) -> list[Entry]:
    """Parse ``--raw -z --no-renames`` output into entries for the new side."""
    tokens = output.split(b"\0")
    entries = []
    index = 0
    while index < len(tokens):
        meta = tokens[index]
        if not meta:
            index += 1
            continue
        fields = meta.split(b" ")
        if not meta.startswith(b":") or len(fields) != 5 or index + 1 >= len(tokens):
            raise GuardError("unexpected git diff output")
        new_mode, new_oid = fields[1].decode(), fields[3].decode()
        path_count = 2 if fields[4][:1] in (b"R", b"C") else 1
        path = tokens[index + path_count]
        entries.append(Entry(decode_path(path), new_mode, new_oid))
        index += 1 + path_count
    return entries


def parse_ls_tree(output: bytes) -> list[Entry]:
    """Parse ``git ls-tree -r -z`` output."""
    entries = []
    for record in output.split(b"\0"):
        if not record:
            continue
        meta, sep, path = record.partition(b"\t")
        fields = meta.split(b" ")
        if not sep or len(fields) != 3:
            raise GuardError("unexpected git ls-tree output")
        entries.append(Entry(decode_path(path), fields[0].decode(), fields[2].decode()))
    return entries


def object_sizes(oids: Iterable[str]) -> dict[str, int]:
    """Return the size of each object id."""
    unique = sorted(set(oids))
    if not unique:
        return {}
    request = "".join(f"{oid}\n" for oid in unique).encode()
    output = git(["cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"], request)
    sizes = {}
    for line in output.decode().splitlines():
        fields = line.split()
        if len(fields) != 3:
            raise GuardError(f"git object not found: {fields[0] if fields else '?'}")
        sizes[fields[0]] = int(fields[2])
    return sizes


def read_objects(oids: Iterable[str]) -> dict[str, bytes]:
    """Return the raw contents of each object id."""
    unique = sorted(set(oids))
    if not unique:
        return {}
    output = git(["cat-file", "--batch"], "".join(f"{oid}\n" for oid in unique).encode())
    contents = {}
    pos = 0
    while pos < len(output):
        end = output.index(b"\n", pos)
        fields = output[pos:end].split()
        if len(fields) != 3:
            raise GuardError("git object not found while reading contents")
        size = int(fields[2])
        contents[fields[0].decode()] = output[end + 1 : end + 1 + size]
        pos = end + 1 + size + 1
    return contents


def parse_object(raw: bytes) -> tuple[dict[str, list[str]], bytes]:
    """Split a raw commit or tag object into its headers and its message.

    A header value continues on following lines that start with a space; those lines
    are joined to it with a newline. The message is returned as raw bytes.
    """
    head, _, body = raw.partition(b"\n\n")
    headers: dict[str, list[str]] = {}
    values: list[str] | None = None
    for line in decode_text(head).split("\n"):
        if line.startswith(" ") and values:
            values[-1] += "\n" + line[1:]
            continue
        key, _, value = line.partition(" ")
        values = headers.setdefault(key, [])
        values.append(value)
    return headers, body


def object_type(oid: str) -> str:
    """Return the type of an object."""
    return git(["cat-file", "-t", oid]).decode().strip()


def commit_exists(oid: str) -> bool:
    """Return True if the object exists locally and peels to a commit."""
    return git_run(["cat-file", "-e", f"{oid}^{{commit}}"]).returncode == 0


def require_oid(value: str, what: str) -> str:
    """Validate a full hexadecimal object id."""
    if not OID_RE.fullmatch(value):
        raise GuardError(f"malformed {what}")
    return value


def rev_list(args: list[str]) -> list[str]:
    """Return the commit ids selected by ``git rev-list``."""
    return git(["rev-list", *args]).decode().split()


# ---------------------------------------------------------------------- private terms


@dataclass(frozen=True)
class PrivateTerm:
    """A private term; plain terms match as case-insensitive substrings."""

    label: str
    regex: re.Pattern[str]
    may_wrap: bool = False  # several words: searched in the whole text, not by line


def parse_private_terms(text: str, source: str = "private terms") -> tuple[PrivateTerm, ...]:
    """Parse a private terms file: one term per line, ``re:`` prefix for a regex.

    Each term is labelled with its line number only, so output never reveals it. Byte-order
    marks are dropped, also inside the file, where joining two files can leave one.
    """
    terms = []
    for number, raw in enumerate(text.replace("\ufeff", "").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        label = f"{source} line {number}"
        words: list[str] = []
        if line.startswith("re:"):
            try:
                regex = re.compile(line[3:], re.IGNORECASE)
            except re.error as exc:
                raise GuardError(f"{label}: invalid regex ({exc.msg})") from exc
        else:
            words = line.split()
            regex = re.compile(TERM_GAP.join(map(re.escape, words)), re.IGNORECASE)
        terms.append(PrivateTerm(label, regex, may_wrap=len(words) > 1))
    return tuple(terms)


def private_terms_sources() -> list[tuple[Path, str]]:
    """Return every configured terms file: the environment file and the git-config file."""
    sources = []
    from_env = os.environ.get(TERMS_ENV)
    if from_env:
        sources.append((Path(from_env).expanduser(), "private terms (env)"))
    from_config = guard_config("guard.privateTermsFile")
    if from_config:
        path = Path(from_config).expanduser()
        if not sources or sources[0][0].resolve() != path.resolve():
            sources.append((path, "private terms"))
    return sources


def read_terms_file(path: Path, label: str) -> tuple[PrivateTerm, ...]:
    """Read and parse one private terms file."""
    try:
        return parse_private_terms(path.read_text(encoding="utf-8"), label)
    except (OSError, UnicodeDecodeError) as exc:
        raise GuardError(f"cannot read a configured private terms file: {exc}") from exc


def read_private_terms() -> tuple[PrivateTerm, ...] | None:
    """Return the union of all configured terms, or None when none is configured."""
    sources = private_terms_sources()
    if not sources:
        return None
    return tuple(term for path, label in sources for term in read_terms_file(path, label))


def load_private_terms(require: bool) -> tuple[PrivateTerm, ...]:
    """Load private terms; fail if they are required or configured but unusable."""
    required = require or guard_config("guard.requirePrivateTerms", bool_type=True) == "true"
    terms = read_private_terms()
    if terms is None:
        if required:
            raise GuardError("private terms are required but no terms file is configured")
        return ()
    if required and not terms:
        raise GuardError("private terms are required but the terms files are empty")
    return terms


# ---------------------------------------------------------------------------- gitleaks


def gitleaks_config(canary: str) -> str:
    """Return a gitleaks config: the default rules plus one rule matching the canary."""
    return (
        "[extend]\n"
        "useDefault = true\n\n"
        "[[rules]]\n"
        f'id = "{GITLEAKS_CANARY_RULE}"\n'
        'description = "scan canary"\n'
        f'regex = "{canary}"\n'
    )


def run_gitleaks(texts: dict[str, str]) -> tuple[list[tuple[str, int, str]], set[str]]:
    """Scan texts (keyed by hex id) with gitleaks.

    Returns the findings as (key, line, gitleaks rule id) and the keys gitleaks did
    not scan. Each text is written as UTF-8 to a fresh temporary directory under its
    hex key, so no scanned content can act as a gitleaks config or ignore file.
    Gitleaks' own allow comments are ignored and its config environment variables
    removed. Gitleaks skips files whose content looks like an application format.
    Every file therefore starts with an empty line, so the text itself cannot begin
    with a format marker, and ends with a random per-run canary on its own line that
    the config flags; a file without a canary finding was not scanned. Canary
    findings are not returned, and line numbers are those of the original text.
    """
    executable = shutil.which("gitleaks")
    if executable is None:
        raise GuardError("gitleaks not found on PATH")
    env = {k: v for k, v in os.environ.items() if k not in GITLEAKS_ENV_SCRUB}
    canary = "repoguardcanary" + secrets.token_hex(20)
    with tempfile.TemporaryDirectory(prefix="repo-guard-") as tmp:
        root = Path(tmp)
        scan_dir, work_dir, report = root / "scan", root / "work", root / "report.json"
        config = root / "config.toml"
        scan_dir.mkdir()
        work_dir.mkdir()
        config.write_text(gitleaks_config(canary), encoding="utf-8")
        for key, text in texts.items():
            if not re.fullmatch(r"[0-9a-f]+", key):
                raise GuardError("internal error: non-hex scan key")
            separator = "\n" if text and not text.endswith("\n") else ""
            content = f"\n{text}{separator}{canary}\n"
            (scan_dir / key).write_text(content, encoding="utf-8")
        command = [
            executable,
            "dir",
            "--no-banner",
            "--no-color",
            "--redact",
            "--ignore-gitleaks-allow",
            "--log-level=error",
            f"--config={config}",
            f"--exit-code={GITLEAKS_LEAK_EXIT}",
            f"--gitleaks-ignore-path={work_dir}",
            "--report-format=json",
            f"--report-path={report}",
            str(scan_dir),
        ]
        try:
            proc = subprocess.run(command, cwd=work_dir, env=env, capture_output=True, check=False)
        except OSError as exc:
            raise GuardError(f"cannot run gitleaks: {exc}") from exc
        if proc.returncode not in (0, GITLEAKS_LEAK_EXIT):
            raise GuardError(f"gitleaks failed with exit code {proc.returncode}")
        try:
            findings = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GuardError("gitleaks report is missing or unreadable") from exc
    if not isinstance(findings, list) or (proc.returncode == GITLEAKS_LEAK_EXIT) != bool(findings):
        raise GuardError("gitleaks report does not match its exit code")
    results = []
    scanned = set()
    for finding in findings:
        if not isinstance(finding, dict):
            raise GuardError("gitleaks report is malformed")
        key = Path(str(finding.get("File", ""))).name
        if key not in texts:
            raise GuardError("gitleaks reported an unexpected file")
        rule = str(finding.get("RuleID", "?"))
        if rule == GITLEAKS_CANARY_RULE:
            scanned.add(key)
        else:
            results.append((key, max(int(finding.get("StartLine", 0)) - 1, 0), rule))
    return results, set(texts) - scanned


# ----------------------------------------------------------------------------- scanner


@dataclass(frozen=True)
class Target:
    """Where a text came from: a label for output and, for files, the path."""

    label: str
    path: str | None = None


@dataclass
class TextItem:
    """A text to scan and every place it appears."""

    text: str
    targets: list[Target] = field(default_factory=list)


@dataclass
class NameItem:
    """A name (path, ref, tag or identity name) queued for gitleaks, and where it appears."""

    name: str
    kind: str
    targets: list[Target] = field(default_factory=list)


def text_key(text: str) -> str:
    """Return the hex key used for a non-blob text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def name_key(name: str) -> str:
    """Return the hex key used for a name; its length (65) differs from every text key."""
    return "0" + text_key(name)


def parse_armour(value: str) -> tuple[list[str], bytes] | None:
    """Return the ``Key: value`` lines and the data of an armoured block, or None if malformed.

    A well-formed block is a BEGIN line with a signature label, base64 lines and the
    matching END line. An OpenPGP signature may start with ``Key: value`` lines closed by
    an empty line (older clients write ``Version:`` and ``Comment:`` there). Empty lines
    after the END line are accepted: GitHub ends the signature of every commit it signs
    with one. Base64 data that does not decode is malformed; only missing or surplus
    padding at its end is tolerated, because all of the data is still read.
    """
    lines = value.rstrip("\n").split("\n")
    begin = ARMOUR_BEGIN_RE.fullmatch(lines[0])
    if begin is None or len(lines) < 2 or lines[-1] != f"-----END {begin.group('label')}-----":
        return None
    body = lines[1:-1]
    count = 0
    while count < len(body) and ARMOUR_HEADER_RE.fullmatch(body[count]):
        count += 1
    if count and (
        begin.group("label") != "PGP SIGNATURE" or count == len(body) or body[count] != ""
    ):
        return None
    if not all(ARMOUR_BODY_RE.fullmatch(line) for line in body[count:]):
        return None
    data = [line for line in body[count:] if line]
    if data and data[-1].startswith("=") and len(data[-1]) == 5:  # the checksum
        data.pop()
    text = "".join(data).rstrip("=")
    try:
        return body[:count], base64.b64decode(text + "=" * (-len(text) % 4), validate=True)
    except ValueError:
        return None


def header_value_ok(key: str, value: str) -> bool:
    """Return True if an allowed header's value has the expected shape.

    Identity headers and tag names are checked by the identity and name rules.
    Signatures must be well-formed armour; the name rules check their contents. Git writes
    no NUL byte in a header, and one could hide text from those rules.
    """
    if "\0" in value:
        return False
    if key in ("tree", "parent", "object"):
        return OID_RE.fullmatch(value) is not None
    if key == "type":
        return value in ("commit", "tree", "blob", "tag")
    if key == "encoding":
        return ENCODING_RE.fullmatch(value) is not None
    if key in SIGNATURE_HEADERS:
        return parse_armour(value) is not None
    return True


class Scanner:
    """Collects paths, texts and identities, applies every rule and records violations."""

    def __init__(self, policy: Policy, terms: tuple[PrivateTerm, ...]) -> None:
        self.policy = policy
        self.terms = terms
        self.violations: list[tuple[str, str, str, int | None]] = []
        self._recorded: set[tuple[str, str, str, int | None]] = set()
        self.items: dict[str, TextItem] = {}
        self.names: dict[str, NameItem] = {}
        self.hidden: dict[str, str] = {}

    def report(
        self,
        rule: str,
        location: str,
        reason: str,
        path: str | None = None,
        line_number: int | None = None,
    ) -> None:
        """Record one violation unless the path is exempt from the rule.

        Exemptions match the real path. The location (path, ref or commit label) is
        redacted when the violations are formatted; the rule id, the fixed reason
        wording and the line number are never redacted.
        """
        if path is not None and self._exempt(rule, path):
            return
        record = (rule, location, reason, line_number)
        if record not in self._recorded:
            self._recorded.add(record)
            self.violations.append(record)

    def redact(self, text: str) -> str:
        """Return text that is safe to print.

        Names flagged by gitleaks become a placeholder; private-term, built-in secret,
        e-mail and home-directory matches become ``***``; control characters are
        escaped so a name cannot forge an output line.
        """
        for name in sorted(self.hidden, key=len, reverse=True):
            text = text.replace(name, self.hidden[name])
        regexes = [t.regex for t in self.terms]
        regexes += [p.regex for p in self.policy.secrets]
        regexes.append(self.policy.email)
        regexes += list(self.policy.home_paths)
        return escape_control(mask_spans(text, regexes))

    def format_violations(self) -> list[str]:
        """Return the recorded violations as redacted ``rule: location: reason`` lines."""
        lines: dict[str, None] = {}
        for rule, location, reason, line_number in self.violations:
            shown = self.redact(location)
            if line_number is not None:
                shown = f"{shown}:{line_number}"
            lines[f"{rule}: {shown}: {reason}"] = None
        return list(lines)

    def add_text(self, key: str, text: str, target: Target) -> None:
        """Queue a text for the content rules and gitleaks."""
        item = self.items.setdefault(key, TextItem(text))
        if target not in item.targets:
            item.targets.append(target)

    def add_views(self, key: str, views: tuple[str, ...], target: Target) -> None:
        """Queue every view of one text; the first view uses ``key``."""
        self.add_text(key, views[0], target)
        for index, view in enumerate(views[1:], 1):
            self.add_text(text_key(f"{key}:{index}:{view}"), view, target)

    def add_message(self, data: bytes, target: Target) -> None:
        """Queue every view of a message or of free text."""
        views = message_views(data)
        self.add_views(text_key(views[0]), views, target)

    def _email_allowed(self, address: str) -> bool:
        return any(allow.search(address) for allow in self.policy.email_allow)

    def _home_path_allowed(self, found: str) -> bool:
        """Return True if a home path, with escaping and backslashes normalised, is allowed."""
        candidate = re.sub(r"/+", "/", found.replace("\\/", "/").replace("\\", "/")) + "/"
        return any(candidate.startswith(a) for a in self.policy.home_path_allow)

    def _secret_reasons(self, text: str) -> list[str]:
        """Return a reason for each built-in secret pattern that a line or name matches."""
        return [f"possible {p.name}" for p in self.policy.secrets if p.regex.search(text)]

    def _personal_data_reasons(self, text: str) -> list[str]:
        """Return a reason for each e-mail address and home path that is not allowed."""
        found = []
        if "@" in text:
            for match in self.policy.email.finditer(text):
                if not self._email_allowed(match.group(0)):
                    found.append("e-mail address")
        for regex in self.policy.home_paths:
            for match in regex.finditer(text):
                if not self._home_path_allowed(match.group(0)):
                    found.append("home-directory path")
        return found

    def check_name(self, label: str, name: str, kind: str, path: str | None = None) -> None:
        """Check a name with the secret, e-mail, home-path and private-term rules.

        The name is also queued for gitleaks; a name gitleaks flags is never printed.
        """
        if not name:
            return
        self.check_name_rules(label, name, kind, path)
        item = self.names.setdefault(name_key(name), NameItem(name, kind))
        target = Target(label, path)
        if target not in item.targets:
            item.targets.append(target)

    def check_name_rules(self, label: str, name: str, kind: str, path: str | None = None) -> None:
        """Apply the built-in name rules only, without queueing the name for gitleaks."""
        for reason in self._secret_reasons(name):
            self.report("secret", label, f"{kind}: {reason}", path)
        for reason in self._personal_data_reasons(name):
            self.report("personal-data", label, f"{reason} in {kind}", path)
        for term in self.terms:
            if term.regex.search(name):
                self.report("private-term", label, f"{kind} matches {term.label}", path)

    def check_signature(self, label: str, value: str) -> None:
        """Check the armour headers and the decoded data of a signature with the name rules.

        A signature can name its signer, for example by the e-mail address of the key. The
        binary data does not go to gitleaks, which skips binary files.
        """
        armour = parse_armour(value)
        if armour is None:
            self.report("object-header", label, "malformed signature")
            return
        lines, data = armour
        for line in lines:
            self.check_name(label, line, "signature header")
        data = SSH_KEY_TYPE_RE.sub(b"\0", data)
        wide = b"\n".join(WIDE_TEXT_RE.findall(data)).replace(b"\0", b"")
        for view in (*text_views(data), wide.decode("latin-1")):
            self.check_name_rules(label, view, "signature data")

    def check_identity(self, label: str, ident: str) -> None:
        """Check a ``Name <e-mail> ...`` identity against the identity and name rules."""
        match = IDENT_RE.fullmatch(ident.strip())
        if match is None:
            self.report("identity", label, "malformed identity")
            return
        name, email = match.group("name"), match.group("email")
        if not any(allow.search(email) for allow in self.policy.identity_email_allow):
            self.report("identity", label, "e-mail is not an allowed no-reply address")
        for term in self.terms:
            if term.regex.search(email):
                self.report("private-term", label, f"identity matches {term.label}")
        self.check_name(label, name, "identity name")

    def check_headers(
        self, label: str, headers: dict[str, list[str]], allowed: tuple[str, ...]
    ) -> None:
        """Allow only the expected object headers, each with a well-formed value.

        The contents of a signature are also checked by the name rules.
        """
        for key, values in headers.items():
            shown = self.redact(key) if HEADER_NAME_RE.fullmatch(key) else "(unprintable name)"
            if key not in allowed:
                self.report("object-header", label, f"unexpected header {shown}")
            elif not all(header_value_ok(key, value) for value in values):
                self.report("object-header", label, f"malformed {shown} header")
            elif key in SIGNATURE_HEADERS:
                for value in values:
                    self.check_signature(label, value)

    def _glob_any(self, path: str, globs: Iterable[str], lower: bool = False) -> bool:
        candidate = path.lower() if lower else path
        return any(fnmatch.fnmatchcase(candidate, g) for g in globs)

    def _exempt(self, rule: str, path: str) -> bool:
        return self._glob_any(path, self.policy.exempt.get(rule, ()))

    def _prose_allowed(self, path: str) -> bool:
        policy = self.policy
        return (
            ("/" not in path and path in policy.top_level_allow)
            or path in policy.docs_allow
            or path.rsplit("/", 1)[-1] == "README.md"
            or self._glob_any(path, policy.prose_allow_globs)
        )

    def _binary_allowed(self, path: str) -> bool:
        globs = self.policy.binary_allow_globs
        return self._exempt("binary", path) or self._glob_any(path, globs, lower=True)

    def _large_allowed(self, path: str) -> bool:
        return self._glob_any(path, self.policy.large_file_allow_globs)

    def check_path(self, path: str, mode: str, size: int | None) -> None:
        """Apply the path rules to one added or modified path."""
        policy = self.policy
        parts = path.split("/")
        if parts[0] not in policy.top_level_allow:
            self.report("top-level", path, "top-level entry is not allowlisted", path)
        if parts[0] == "docs" and path not in policy.docs_allow:
            self.report("docs", path, "document is not in docs_allow", path)
        for depth, part in enumerate(parts):
            if part.startswith(".") and not (
                part in policy.dot_allow or (depth == 0 and part in policy.dot_allow_top_level)
            ):
                self.report("dot-path", path, "hidden path component is not allowlisted", path)
                break
        if path.lower().endswith(policy.prose_suffixes) and not self._prose_allowed(path):
            self.report("prose", path, "prose file outside the allowed places", path)
        if self._glob_any(parts[-1], policy.forbidden_name_globs, lower=True):
            self.report("forbidden-name", path, "file name looks like a key or credential", path)
        if mode == MODE_SYMLINK:
            self.report("symlink", path, "symbolic links are not allowed", path)
        elif mode == MODE_SUBMODULE:
            self.report("submodule", path, "submodules are not allowed", path)
        if size is not None and size > policy.max_file_bytes and not self._large_allowed(path):
            reason = f"{size} bytes exceeds the {policy.max_file_bytes} byte limit"
            self.report("large-file", path, reason, path)
        self.check_name(path, path, "path", path)

    def scan_entries(self, entries: Iterable[Entry]) -> None:
        """Apply path rules to entries and queue their text for the content rules.

        Contents are left out only when a path rule rejects the entry. An exemption lifts
        that rule alone, so an exempt large file, binary or symbolic link is read in full,
        whatever its size, and gets every content rule.
        """
        policy = self.policy
        unique = sorted(set(entries), key=lambda e: (e.path, e.oid))
        sizes = object_sizes(e.oid for e in unique if e.mode != MODE_SUBMODULE)
        readable = []
        for entry in unique:
            size = sizes.get(entry.oid)
            self.check_path(entry.path, entry.mode, size)
            if (
                entry.mode in REGULAR_MODES
                or (entry.mode == MODE_SYMLINK and self._exempt("symlink", entry.path))
            ) and (
                (size or 0) <= policy.max_file_bytes
                or self._large_allowed(entry.path)
                or self._exempt("large-file", entry.path)
            ):
                readable.append(entry)
        contents = read_objects(e.oid for e in readable)
        for entry in readable:
            data = contents[entry.oid]
            views = decode_blob(data)
            target = Target(entry.path, entry.path)
            if views is None and self._binary_allowed(entry.path):
                views = tuple(dict.fromkeys(nul_free_views(data) + message_views(data)))
            if views is not None:
                self.add_views(entry.oid, views, target)
            else:
                for view in nul_free_views(data):
                    self.check_secrets_only(entry.path, view)
                self.report("binary", entry.path, "binary file is not allowlisted", entry.path)

    def check_secrets_only(self, path: str, text: str) -> None:
        """Apply only the built-in secret patterns (used for rejected binaries)."""
        for number, line in enumerate(text.split("\n"), 1):
            for reason in self._secret_reasons(line):
                self.report("secret", path, reason, path, number)

    def scan_commits(self, commits: Iterable[str]) -> None:
        """Check every file change, the message and the identities of each commit."""
        commit_list = sorted(set(commits))
        if not commit_list:
            return
        diff = git(
            [
                "diff-tree",
                "--stdin",
                "-r",
                "--root",
                "-m",
                "--no-commit-id",
                "-z",
                "--raw",
                "--no-abbrev",
                "--no-renames",
                "--diff-filter=ACMRT",
                "--ignore-submodules=none",
            ],
            "".join(f"{c}\n" for c in commit_list).encode(),
        )
        self.scan_entries(parse_raw_diff(diff))
        for commit, raw in read_objects(commit_list).items():
            headers, body = parse_object(raw)
            label = f"commit {commit[:12]}"
            self.add_message(body, Target(f"{label} message"))
            self.check_headers(label, headers, COMMIT_HEADERS)
            for role in ("author", "committer"):
                idents = headers.get(role) or [""]
                for ident in idents:
                    self.check_identity(f"{label} {role}", ident)

    def peel_ref(self, oid: str, ref: str) -> str | None:
        """Check every tag object along a ref's peel chain; return the commit, or None."""
        kind = object_type(oid)
        for _ in range(MAX_TAG_DEPTH):
            if kind != "tag":
                break
            headers, body = parse_object(read_objects([oid])[oid])
            label = f"tag {oid[:12]}"
            self.add_message(body, Target(f"{label} message"))
            self.check_headers(label, headers, TAG_HEADERS)
            for block in TAG_SIGNATURE_RE.split(decode_text(body))[1:]:
                self.check_signature(label, block)
            for name in headers.get("tag", []):
                self.check_name(f"{label} name", name, "tag name")
            for ident in headers.get("tagger", []):
                self.check_identity(f"{label} tagger", ident)
            oid = require_oid((headers.get("object") or [""])[0], "tag target")
            kind = object_type(oid)
        if kind == "tag":
            raise GuardError("tag chain of a pushed ref is too deep")
        if kind != "commit":
            kind = mask_private_terms(kind, self.terms)
            self.report("ref-target", f"ref {ref}", f"points to a {kind}, not a commit")
            return None
        return oid

    def check_text(self, text: str) -> list[tuple[str, int, str]]:
        """Apply the built-in content rules; return (rule, line number, reason)."""
        findings = []
        line_terms = [term for term in self.terms if not term.may_wrap]
        for number, line in enumerate(text.split("\n"), 1):
            findings += [("secret", number, reason) for reason in self._secret_reasons(line)]
            findings += [
                ("personal-data", number, reason) for reason in self._personal_data_reasons(line)
            ]
            for pattern in self.policy.attribution:
                if pattern.regex.search(line):
                    findings.append(("attribution", number, pattern.name))
            for term in line_terms:
                if term.regex.search(line):
                    findings.append(("private-term", number, f"matches {term.label}"))
        for term in self.terms:
            if term.may_wrap:
                number, position = 1, 0
                for match in term.regex.finditer(text):
                    number += text.count("\n", position, match.start())
                    position = match.start()
                    findings.append(("private-term", number, f"matches {term.label}"))
        return findings

    def hide(self, item: NameItem) -> None:
        """Never print this name again; locations show a placeholder instead."""
        self.hidden[item.name] = f"<hidden {item.kind}, {len(item.name)} characters>"

    def finish(self) -> list[str]:
        """Run content rules and gitleaks over every queued text; return all violations."""
        for item in self.items.values():
            for rule, number, reason in self.check_text(item.text):
                for target in item.targets:
                    self.report(rule, target.label, reason, target.path, number)
        texts = {key: item.text for key, item in self.items.items()}
        texts.update({key: name.name for key, name in self.names.items()})
        findings, unscanned = run_gitleaks(texts)
        for key, number, gitleaks_rule in findings:
            reason = f"gitleaks rule {mask_private_terms(gitleaks_rule, self.terms)}"
            if key in self.names:
                name = self.names[key]
                self.hide(name)
                for target in name.targets:
                    self.report("gitleaks", target.label, f"{name.kind}: {reason}", target.path)
            else:
                for target in self.items[key].targets:
                    self.report("gitleaks", target.label, reason, target.path, number)
        for key in sorted(unscanned):
            if key in self.names:
                name = self.names[key]
                self.hide(name)
                reason = f"{name.kind} could not be scanned by gitleaks"
                for target in name.targets:
                    self.report("unscannable", target.label, reason, target.path)
            else:
                reason = "content could not be scanned by gitleaks"
                for target in self.items[key].targets:
                    self.report("unscannable", target.label, reason, target.path)
        return self.format_violations()


# ---------------------------------------------------------------------------- commands


def mask_spans(text: str, regexes: Iterable[re.Pattern[str]]) -> str:
    """Replace every match of any regex in a string with ``***``.

    Match spans of all regexes are found on the original string and merged before
    masking, so overlapping matches cannot leave part of a match visible.
    """
    spans = sorted(
        (m.start(), m.end()) for r in regexes for m in r.finditer(text) if m.end() > m.start()
    )
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    for start, end in reversed(merged):
        text = text[:start] + "***" + text[end:]
    return text


def mask_private_terms(text: str, terms: Iterable[PrivateTerm]) -> str:
    """Replace every private-term match in a string with ``***``."""
    return mask_spans(text, (t.regex for t in terms))


def escape_control(text: str) -> str:
    """Escape control, format and line-separator characters (newline and escape included)."""
    escaped = []
    for c in text:
        if unicodedata.category(c) in ("Cc", "Cf", "Cs", "Zl", "Zp"):
            c = f"\\x{ord(c):02x}" if ord(c) < 0x100 else f"\\u{ord(c):04x}"
        escaped.append(c)
    return "".join(escaped)


def terms_for_masking() -> tuple[PrivateTerm, ...]:
    """Best-effort load of the private terms, used to mask error messages."""
    try:
        return read_private_terms() or ()
    except Exception:  # noqa: BLE001 - masking must never raise
        return ()


def run_scan(args: argparse.Namespace, collect: Callable[[Scanner], None]) -> int:
    """Load policy and terms, collect inputs, apply all rules and print violations."""
    policy = load_policy()
    terms = load_private_terms(args.require_private_terms)
    scanner = Scanner(policy, terms)
    collect(scanner)
    violations = scanner.finish()
    for line in violations:
        print(line, file=sys.stderr)
    if violations:
        print(f"repo-guard: {len(violations)} violation(s); blocked", file=sys.stderr)
        return EXIT_VIOLATIONS
    return EXIT_CLEAN


def cmd_staged(args: argparse.Namespace) -> int:
    """Check the staged index and the commit identities (pre-commit, pre-merge-commit)."""

    def collect(scanner: Scanner) -> None:
        diff = git(
            [
                "diff",
                "--cached",
                "--raw",
                "-z",
                "--no-abbrev",
                "--no-renames",
                "--diff-filter=ACMRT",
                "--ignore-submodules=none",
            ]
        )
        scanner.scan_entries(parse_raw_diff(diff))
        for role, variable in (
            ("author", "GIT_AUTHOR_IDENT"),
            ("committer", "GIT_COMMITTER_IDENT"),
        ):
            scanner.check_identity(f"staged {role}", decode_text(git(["var", variable])))

    return run_scan(args, collect)


def cmd_message(args: argparse.Namespace) -> int:
    """Check a whole commit message file (commit-msg); comment lines are checked too."""
    try:
        raw = Path(args.file).read_bytes()
    except OSError as exc:
        raise GuardError(f"cannot read commit message file: {exc}") from exc
    code = run_scan(args, lambda s: s.add_message(raw, Target("commit-message")))
    # The first view is the message as text, which is also the first one that was scanned.
    if code == EXIT_VIOLATIONS and SCISSORS_LINE in text_views(raw)[0].split("\n"):
        print(
            "repo-guard: hint: the diff that git commit -v shows below the scissors line "
            "is checked as message text",
            file=sys.stderr,
        )
    return code


def push_commits(lines: Iterable[str], scanner: Scanner) -> list[str]:
    """Parse pre-push input, check refs and tags, and return the commits to scan.

    Updates of a ref whose old value is known locally scan ``old..new``. New refs
    (or unknown old values) scan the full history, excluding only commits that this
    push itself names as already on the remote.
    """
    updates = []
    remote_known = []
    for line in lines:
        fields = line.rsplit(None, 3)
        if not fields:
            continue
        if len(fields) != 4:
            raise GuardError("malformed pre-push input line")
        _, local_oid, remote_ref, remote_oid = fields
        require_oid(local_oid, "local object id")
        require_oid(remote_oid, "remote object id")
        if not ZERO_OID_RE.fullmatch(remote_oid) and commit_exists(remote_oid):
            remote_known.append(remote_oid)
        if not ZERO_OID_RE.fullmatch(local_oid):
            updates.append((local_oid, remote_ref, remote_oid))
    commits: list[str] = []
    for local_oid, remote_ref, remote_oid in updates:
        scanner.check_name(f"ref {remote_ref}", remote_ref, "ref name")
        commit = scanner.peel_ref(local_oid, remote_ref)
        if commit is None:
            continue
        if remote_oid in remote_known:
            commits += rev_list([f"{remote_oid}..{commit}"])
        elif remote_known:
            commits += rev_list([commit, "--not", *remote_known])
        else:
            commits += rev_list([commit])
    return commits


def cmd_push(args: argparse.Namespace) -> int:
    """Check everything a push would publish (pre-push)."""

    def collect(scanner: Scanner) -> None:
        scanner.scan_commits(push_commits(sys.stdin.read().splitlines(), scanner))

    return run_scan(args, collect)


def cmd_range(args: argparse.Namespace) -> int:
    """Check every commit in a revision range."""
    return run_scan(args, lambda s: s.scan_commits(rev_list(["--end-of-options", args.rev_range])))


def cmd_history(args: argparse.Namespace) -> int:
    """Check every commit reachable from HEAD."""
    return run_scan(args, lambda s: s.scan_commits(rev_list(["HEAD"])))


def cmd_tree(args: argparse.Namespace) -> int:
    """Check every path and blob in the full tree of a revision."""
    if args.rev.startswith("-"):
        raise GuardError("revision must not start with '-'")

    def collect(scanner: Scanner) -> None:
        scanner.scan_entries(parse_ls_tree(git(["ls-tree", "-r", "-z", "--full-tree", args.rev])))

    return run_scan(args, collect)


def cmd_text(args: argparse.Namespace) -> int:
    """Check free text from stdin (titles, bodies, branch names, release notes)."""
    return run_scan(args, lambda s: s.add_message(sys.stdin.buffer.read(), Target(args.label)))


def install_dir() -> Path:
    """Return ``<git common dir>/repo-guard`` for the current repository."""
    common = git(["rev-parse", "--git-common-dir"]).decode().strip()
    return (Path.cwd() / common).resolve() / INSTALL_DIR_NAME


def source_files() -> dict[str, Path]:
    """Return the files next to the running script, keyed by their install path."""
    return {rel: GUARD_DIR.parent / rel for rel in INSTALL_FILES}


def replace_file(destination: Path, data: bytes, mode: int) -> None:
    """Write a file through a temporary file in the same directory and ``os.replace``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".tmp-", delete=False) as tmp:
        tmp.write(data)
    temporary = Path(tmp.name)
    try:
        temporary.chmod(mode)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def remove_stale(target: Path, keep: Iterable[str]) -> None:
    """Remove every file and directory under target that is not part of the install set."""
    keep_files = set(keep)
    keep_dirs = {rel.rsplit("/", 1)[0] for rel in keep_files if "/" in rel}
    for root, dirs, files in os.walk(target, topdown=False):
        base = Path(root)
        for name in files:
            if (base / name).relative_to(target).as_posix() not in keep_files:
                (base / name).unlink()
        for name in dirs:
            path = base / name
            if path.is_symlink():
                path.unlink()
            elif path.relative_to(target).as_posix() not in keep_dirs:
                path.rmdir()


def cmd_install(args: argparse.Namespace) -> int:
    """Copy the guard into the git directory and point core.hooksPath at the copy."""
    if git_run(["rev-parse", "--is-inside-work-tree"]).stdout.strip() != b"true":
        raise GuardError("not inside a git work tree")
    terms = None
    if args.private_terms:
        terms = Path(args.private_terms).expanduser().resolve()
        if not terms.is_file():
            raise GuardError(f"private terms file not found: {terms}")
    try:
        payload = {rel: path.read_bytes() for rel, path in source_files().items()}
    except OSError as exc:
        raise GuardError(f"cannot read guard files: {exc}") from exc
    target = install_dir()
    try:
        for rel, data in payload.items():
            replace_file(target / rel, data, 0o644 if rel.endswith(".toml") else 0o755)
        remove_stale(target, payload)
    except OSError as exc:
        raise GuardError(f"cannot install guard files: {exc}") from exc
    hooks = str(target / "hooks")
    git(["config", "--local", "core.hooksPath", hooks])
    print(f"installed guard copy in {target}")
    print(f"set core.hooksPath = {hooks}")
    if terms is not None:
        git(["config", "--local", "guard.privateTermsFile", str(terms)])
        git(["config", "--local", "guard.requirePrivateTerms", "true"])
        print(f"set guard.privateTermsFile = {terms}")
        print("set guard.requirePrivateTerms = true")
    return EXIT_CLEAN


def reference_bytes(rel: str, installed: Path) -> bytes | None:
    """Return the reference copy of an installed file: main's version, else the local file.

    The local file is used only when it is not the installed file itself; otherwise
    there is no reference and None is returned.
    """
    proc = git_run(["cat-file", "blob", f"{REFERENCE_BRANCH}:tools/{rel}"])
    if proc.returncode == 0:
        return proc.stdout
    local = source_files()[rel]
    try:
        if local.resolve() == installed.resolve():
            return None
        return local.read_bytes()
    except OSError:
        return None


def cmd_doctor(args: argparse.Namespace) -> int:
    """Verify the installed copy, hooks, gitleaks and (optionally) private terms."""
    checks: list[tuple[bool, str]] = []
    top = git_run(["rev-parse", "--show-toplevel"])
    inside = top.returncode == 0
    checks.append((inside, "inside a git work tree"))
    target = install_dir() if inside else None
    hooks_dir = target / "hooks" if target else None
    hooks_path = git_config("core.hooksPath") if inside else None
    resolved = None
    if hooks_path:
        resolved = (Path(top.stdout.decode().strip()) / Path(hooks_path).expanduser()).resolve()
    checks.append((hooks_dir is not None and resolved == hooks_dir, "core.hooksPath -> copy"))
    for name in HOOK_NAMES:
        hook = hooks_dir / name if hooks_dir else None
        ok = hook is not None and hook.is_file() and os.access(hook, os.X_OK)
        checks.append((ok, f"hook {name} is executable"))
    if target is not None:
        for rel in INSTALL_FILES:
            installed = target / rel
            reference = reference_bytes(rel, installed)
            ok = installed.is_file() and installed.read_bytes() == reference
            message = f"installed {rel} is current"
            if reference is None:
                message += " (no reference copy: main has none; run doctor from a checkout)"
            elif not ok:
                message += " (re-run install from an up-to-date main checkout)"
            checks.append((ok, message))
    checks.append((shutil.which("gitleaks") is not None, "gitleaks is on PATH"))
    if args.expect_private_terms:
        # Hooks also run in shells without the environment variable, so the file named in
        # the git configuration must be usable on its own.
        try:
            configured = git_config("guard.privateTermsFile")
            ok = bool(configured and read_terms_file(Path(configured).expanduser(), "terms"))
            ok = ok and bool(read_private_terms())
        except GuardError:
            ok = False
        checks.append(
            (
                ok,
                "private terms files (guard.privateTermsFile) are set, readable and non-empty",
            )
        )
    for ok, description in checks:
        print(f"{'ok  ' if ok else 'FAIL'} {description}")
    return EXIT_CLEAN if all(ok for ok, _ in checks) else EXIT_VIOLATIONS


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(prog="repo_guard.py", description="Leak-prevention guard.")
    sub = parser.add_subparsers(dest="command", required=True)
    scan = argparse.ArgumentParser(add_help=False)
    scan.add_argument(
        "--require-private-terms",
        action="store_true",
        help="fail with exit code 2 unless a non-empty private terms file is configured",
    )
    sub.add_parser("staged", parents=[scan], help="check the staged index")
    message = sub.add_parser("message", parents=[scan], help="check a commit message file")
    message.add_argument("file")
    push = sub.add_parser("push", parents=[scan], help="check a push (reads pre-push stdin)")
    push.add_argument("remote")
    rng = sub.add_parser("range", parents=[scan], help="check every commit in a range")
    rng.add_argument("rev_range")
    sub.add_parser("history", parents=[scan], help="check every commit reachable from HEAD")
    tree = sub.add_parser("tree", parents=[scan], help="check the full tree of a revision")
    tree.add_argument("rev", nargs="?", default="HEAD")
    text = sub.add_parser("text", parents=[scan], help="check text from stdin")
    text.add_argument("--label", default="text")
    install = sub.add_parser("install", help="install the guard copy and hooks")
    install.add_argument("--private-terms", metavar="PATH")
    doctor = sub.add_parser("doctor", help="verify the local guard setup")
    doctor.add_argument("--expect-private-terms", action="store_true")
    return parser


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "staged": cmd_staged,
    "message": cmd_message,
    "push": cmd_push,
    "range": cmd_range,
    "history": cmd_history,
    "tree": cmd_tree,
    "text": cmd_text,
    "install": cmd_install,
    "doctor": cmd_doctor,
}


def main(argv: list[str] | None = None) -> int:
    """Run the guard; any unexpected failure exits 2 so hooks fail closed."""
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except GuardError as exc:
        print(f"guard-error: {mask_private_terms(str(exc), terms_for_masking())}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - any unexpected failure must block (fail closed)
        print(f"guard-error: unexpected {type(exc).__name__}", file=sys.stderr)
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
