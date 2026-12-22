# Contributing

Thank you for your interest in redgreen-lm. The project is in early development, so please open
an issue to discuss a larger change before you start on it.

## Setup

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and
[gitleaks](https://github.com/gitleaks/gitleaks) on your `PATH`.

```sh
uv sync --locked
python3 tools/guard/repo_guard.py install
```

The second command installs the leak guard's git hooks. They check every commit and push.
The hooks run an installed copy of the guard, so run the command again after you pull changes
to `tools/guard/` or `tools/hooks/`. Run it again after you move or rename the repository
folder too: until then, git skips the hooks without a message.
`python3 tools/guard/repo_guard.py doctor` shows whether the hooks run and are current.

## Checks

Run all checks before you open a pull request:

```sh
make check
```

This runs `ruff` (lint and formatting), `mypy` in strict mode, the tests with branch coverage,
a smoke test that builds the package and imports it from the wheel, an audit of the locked
dependencies and the leak guard. The coverage floor applies to `make test`: once to the combined
total and once to each core area on its own (`CORE_AREAS` in the `Makefile`), so well-covered code
cannot hide a weak area. A plain `uv run pytest` on a single test does not measure coverage.
`make test` also repeats the mutation tests on a newer Python (`NEWER_PYTHON` in the `Makefile`),
because Python releases differ in the syntax trees they build.
`make format` applies the formatter and safe lint fixes. `make` with no target lists every
target.

`make test` needs network access the first time, to download the newer Python and the locked
packages for it. `make smoke` may need network access: it builds the package and installs it in a
clean environment, resolving the build and runtime dependencies afresh rather than from the
lockfile, as a user's install would. `make audit` needs network access and a uv version with the
`audit` command (0.12.17 or later; the command is still a preview feature).

## Commits

- Use a conventional subject: `feat:`, `fix:`, `chore:`, `docs:`, `test:` or `refactor:`.
- Commit with your GitHub no-reply e-mail address (`<id>+<username>@users.noreply.github.com`).
  The guard rejects commits whose author or committer address is anything else.
- Switch on "Keep my email addresses private" in your GitHub e-mail settings. GitHub writes
  your account e-mail address into the test merge commit that CI checks and into the squash
  commit, and the guard rejects any address but the no-reply one.
- Do not add co-author trailers or lines crediting a tool. The guard rejects co-author
  trailers and common attribution lines.

## Pull requests

Keep pull requests small and focused on one change. Changes to shared files such as
`pyproject.toml`, `uv.lock` or the guard policy are easier to review in their own pull request.

Continuous integration runs the `make` targets above on every pull request, with Python 3.12
except where noted, and scans the tree and the full history with the leak guard. For a pull
request, the guard and its policy are taken from the default branch, not from the pull request.
A change to `tools/guard/` therefore applies to later pull requests, not to the one that makes it.

A pull request that changes a sensitive path waits for the maintainer's `owner-approved`
label. Sensitive paths are `.github/`, the leak guard and its hooks, `.gitignore` and
`.gitattributes` files at any depth, the `Makefile`, the licence files, the evaluation
protocol, the sandbox package and the redaction code; the exact list is in
`.github/workflows/pull-request-gates.yml`. Only the act of adding that label passes the check,
and only for the commit the pull request had at that moment. Each of these removes the label:
new commits (including a merge of `main`), opening or reopening the pull request, and adding or
removing any other label. The maintainer then adds it again. A label added within seconds of
another such change can be removed by the check that the change started; add it again, on its
own, once that check has finished.

The `review` check is a required commit status that the maintainer sets after reviewing the
pull request. You do not need to do anything for it.

Pull requests are merged by squash, so `main` gets one commit per pull request, named after
the pull request title. Give the title a conventional subject, as for commits. The leak guard
checks the title too (the `pr-title` check).

## Repository settings

The branch rules and the Actions policy that the checks above depend on are kept in the
repository as the request bodies of GitHub's REST API:

- `.github/rulesets/main.json` is the ruleset for the default branch: changes only through pull
  requests, squash merges only, a linear history, no force pushes or deletion, and the nine
  required checks (eight from GitHub Actions and the `review` status). Nobody can bypass it.
- `.github/rulesets/allow-pull-request-gates.json` is the repository's Actions policy. The
  `sensitive-paths` and `pr-title` checks run on `pull_request_target`, so that they always run
  from the default branch and a pull request cannot change the check that gates it. GitHub
  blocks that trigger on public repositories by default. The policy allows it for those two
  workflow files only. Without it, neither check starts, both stay missing, and no pull request
  can be merged.

The files describe what is applied. A change to them goes through a pull request like any
other, and the maintainer applies it once that pull request is merged. To set them up on a
repository that has neither yet:

```sh
gh api --method POST repos/OWNER/REPO/rulesets --input .github/rulesets/main.json
gh api --method POST repos/OWNER/REPO/actions/policies --input .github/rulesets/allow-pull-request-gates.json
```

A gate run that GitHub refused to start, for example before the policy existed, cannot be
re-run. Close and reopen the pull request, or push to it, to start the checks again.

## The leak guard

The installed copy of `tools/guard/repo_guard.py` enforces the policy in
`tools/guard/policy.toml` on every commit and push. In practice:

- **Top-level paths are default-deny.** Only the files and directories listed in the policy may
  be committed at the top level; `.gitignore` carries the same list. Under `docs/`, only the
  listed documents are allowed.
- **Hidden paths are mostly rejected.** Only `.gitignore`, `.gitattributes` and `.gitkeep` are
  allowed at any depth, and `.github/` only at the top level.
- **Prose files only at listed places.** Markdown, HTML, text and similar files are allowed
  only as the listed top-level files, the listed `docs/` documents, a `README.md` in any
  directory, the pull request and issue templates under `.github/`, and `.txt` files under
  `fixtures/logs/`.
- **No secrets.** Content is scanned with gitleaks and with the policy's own patterns for keys
  and tokens. Files named like keys, certificates or environment files are rejected.
- **No personal data.** E-mail addresses are rejected unless they are `example.com`,
  `example.org`, `example.net` or GitHub no-reply addresses. Home-directory paths are rejected,
  apart from a few generic CI and container homes.
- **Binaries only by allowlist.** Binary files are allowed only for the listed suffixes
  (currently PNG and GIF), and files over 1 MiB are rejected apart from `uv.lock`.

If the guard flags something that is not a real problem, change the content. If the policy
itself is wrong, propose the change to `tools/guard/policy.toml` in its own pull request so it can
be reviewed. Never bypass the hooks.

## Licence

By contributing, you agree that your contributions are licensed under the Apache License,
Version 2.0, the licence of this project.
