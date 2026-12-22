# redgreen-lm

redgreen-lm is a project to build two small specialist LoRA adapters that share one small
open-weight base model:

- **CI failure diagnosis.** Given the log of a failed CI job, this adapter is meant to name the
  failure category, the evidence lines, the file most likely at fault and a suggested action.
- **Mutant-killing tests.** Given a surviving mutant from a mutation-testing run, this adapter is
  meant to write a test that passes on the original code and fails on the mutant.

## Status

The project is in early development. There are no results, no trained adapters and no released
packages yet. The repository currently holds the parts that the data and evaluation pipelines
will be built on: a sandbox for running untrusted code, mutation testing for Python, the record
and report schemas, and the development tooling.

## Repository layout

```
src/redgreen_lm/
  common/          record schemas, content ids, JSONL files and cost metering
  backends/        the interface to inference backends, with a stub for tests
  sandbox/         runs untrusted code in locked-down Docker containers
  mutation/        makes mutants of Python code, runs tests on them and reports the results
  report/          the schema of evaluation reports
tests/             the test suite
tools/             scripts that time a training run, locally or on Modal
tools/guard/       the leak guard and its policy
tools/hooks/       git hooks that run the leak guard
```

## Development

Requirements: Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and
[gitleaks](https://github.com/gitleaks/gitleaks) on your `PATH`. The tests that start real
sandbox containers also need Docker, and are skipped without it.

```sh
uv sync --locked
make check
```

`make` with no target lists the available targets. `make check` runs the linter, the type
checker, the tests with coverage, a packaging smoke test, a dependency audit and the leak
guard. Continuous integration runs the same checks on every pull request.

Install the leak-guard git hooks:

```sh
python3 tools/guard/repo_guard.py install
```

The hooks run an installed copy of the guard, so run the command again after you pull
changes to `tools/guard/` or `tools/hooks/`. Run it again after you move or rename the
repository folder too: until then, git skips the hooks without a message.
`python3 tools/guard/repo_guard.py doctor` shows whether the hooks run and are current.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute and
[SECURITY.md](SECURITY.md) for how to report a vulnerability.

## Licence

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
