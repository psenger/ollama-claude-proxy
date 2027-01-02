# Contributing to ollama-claude-proxy

Thanks for contributing! This guide is the operational contract for both
**human developers** and **AI coding agents**, covering everything from opening
an issue to shipping a tagged release.

For project overview and usage, see [README.md](./README.md). For security
reports, see [SECURITY.md](./SECURITY.md). All contributions are licensed under
the [MIT License](./LICENSE).

## Raising issues and logging bugs

Use the GitHub issue forms in [`.github/ISSUE_TEMPLATE/`](./.github/ISSUE_TEMPLATE/):

- **Bug report:** [`.github/ISSUE_TEMPLATE/bug_report.yml`](./.github/ISSUE_TEMPLATE/bug_report.yml)
  — include summary, steps to reproduce (or a `curl` snippet), expected vs
  actual behavior, logs/HTTP status codes, and environment details.
- **Feature request:** [`.github/ISSUE_TEMPLATE/feature_request.yml`](./.github/ISSUE_TEMPLATE/feature_request.yml)
  — include problem statement, proposed solution, and alternatives considered.
- **Security vulnerability:** **never** open a public issue; follow
  [SECURITY.md](./SECURITY.md).

Blank issues are disabled (see [`.github/ISSUE_TEMPLATE/config.yml`](./.github/ISSUE_TEMPLATE/config.yml)).

## Feature and bug workflow

All code changes go through a pull request targeting `main` and are reviewed
under [`.github/CODEOWNERS`](./.github/CODEOWNERS) (`* @psenger`).

```mermaid
flowchart LR
  A["Issue / Bug Report"] --> B["Triage & CODEOWNERS Feedback"]
  B --> C["Short-lived Branch from main"]
  C --> D["Implement + Tests (>=90% cov)"]
  D --> E["PR to main (CI + Signed Commits)"]
  E --> F["Review & Squash Merge"]
  F --> G["Auto-delete Branch / Tag Release"]
```

- **New feature:** open a feature request → get scope feedback from `@psenger`
  → cut a branch from `main` → implement with unit tests → open a PR linking
  the issue (`Closes #<n>`) → pass CI → squash merge.
- **Bug fix:** log a bug report → reproduce with a failing test in
  [`tests/test_proxy.py`](./tests/test_proxy.py) → cut a branch from `main` →
  fix and verify → open a PR linking the issue → pass CI → squash merge.

## Branching strategy and cutting branches

This repository uses **trunk-based development** on **`main`** (the only
long-lived branch; the former `dev` branch has been retired).

### GitHub repository rules (verified via `gh`)

- **Default branch:** `main` (ruleset `main`, ID `11183762`)
- **Protection rules:** blocks deletion and force-push, requires pull requests
  (1 approving review, dismiss stale reviews on push, require review thread
  resolution, require extra approval for unattributed changes), requires
  **signed commits**, and allows Admin bypass (`always`).
- **Merge strategy:** **squash merge only** (merge commits and rebase disabled).
- **Delete on merge:** enabled (`deleteBranchOnMerge: true`).

### Cutting a branch

Always start from an up-to-date `main`:

```bash
git checkout main
git pull --prune
git checkout -b <type>/<short-description>
```

Common branch prefixes: `feat/`, `fix/`, `docs/`, `refactor/`, `chore/`.
Include the issue number when relevant (for example, `fix/42-chat-timeout`).

### Commit conventions

Use Conventional Commits with **signed commits** (`-S`):

```bash
git commit -S -m "fix: handle empty Claude content block"
```

## Getting started with development

### Prerequisites

- Python **3.10+** (CI and Docker use Python **3.12**)
- [`uv`](https://docs.astral.sh/uv/) for dependency management and locked installs
- Git with GPG or SSH commit signing configured

### Setup and local verification

```bash
git clone https://github.com/psenger/ollama-claude-proxy.git
cd ollama-claude-proxy
uv sync
```

Run the proxy locally:

```bash
export ANTHROPIC_API_KEY="your-anthropic-api-key"
uv run ollama-claude-proxy
```

Verify lint, tests, and coverage (matches CI):

```bash
uv run ruff check .
uv run pytest --cov=ollama_claude_proxy --cov-report=term-missing --cov-fail-under=90
```

Open a PR using [`.github/PULL_REQUEST_TEMPLATE.md`](./.github/PULL_REQUEST_TEMPLATE.md)
and reference the related issue (for example, `Closes #12`).

## Agentic SDLC

This repository does not currently ship a dedicated `AGENTS.md`, `CLAUDE.md`,
or `.agent-os/` configuration. When AI coding agents contribute:

- Follow the exact branching, signing, testing, and PR rules in this guide.
- **Autonomous:** inspect files, run local lint/tests, draft branches, edits,
  and PRs scoped to the requested issue.
- **Requires human / `@psenger` approval:** changing GitHub rulesets or repo
  settings, closing/merging PRs, deleting branches, or pushing release tags.

## Specs and artifacts

- No separate `specs/`, `rfcs/`, or `adr/` directory is currently maintained.
- Track plans, bug reports, and checklists directly in GitHub Issues and PRs.
- Build artifacts (`dist/`, `build/`), virtual environments (`.venv/`, `venv/`),
  caches (`.pytest_cache/`, `.coverage`), and local secrets (`.env`) are
  gitignored (see [`.gitignore`](./.gitignore)).

## Documentation layout

Keep documentation concise and avoid duplicating content across root files:

| Path | Responsibility |
| --- | --- |
| [`README.md`](./README.md) | Landing page, quickstart, configuration, API usage |
| [`CONTRIBUTING.md`](./CONTRIBUTING.md) | Operational contract for humans and AI agents |
| [`SECURITY.md`](./SECURITY.md) | Supported versions and vulnerability reporting |
| [`LICENSE`](./LICENSE) | MIT license text |
| `docs/assets/` | Brand assets (`.svg` source and `.png` exports) |

## Testing, quality gates, and Definition of Done

- **Testing style:** unit tests with `pytest` and `unittest.mock` (no live
  Anthropic API calls in tests).
- **Test suite:** [`tests/test_proxy.py`](./tests/test_proxy.py)
- **Lint config:** `[tool.ruff]` in [`pyproject.toml`](./pyproject.toml)
  (`select = ["E", "F", "I"]`, line length 120, Python 3.10 target).
- **Coverage gate:** `fail_under = 90` configured in
  [`pyproject.toml`](./pyproject.toml) and enforced by
  [`.github/workflows/ci.yml`](./.github/workflows/ci.yml).
- **CI checks:** `uv sync --frozen`, `uv run ruff check .`, and
  `uv run pytest --cov=ollama_claude_proxy --cov-report=term-missing --cov-fail-under=90`.

### Definition of Done

- [ ] Changes are surgical and scoped strictly to the linked issue.
- [ ] Commits are signed and follow Conventional Commits.
- [ ] `uv run ruff check .` passes with zero errors.
- [ ] **All** unit tests pass and coverage meets the **90%** gate.
- [ ] Documentation (including `README.md` and `CONTRIBUTING.md`) is updated
      if behavior, configuration, or workflow changed.
- [ ] PR is filled out using [`.github/PULL_REQUEST_TEMPLATE.md`](./.github/PULL_REQUEST_TEMPLATE.md)
      and linked to the issue.

## Deployment, artifact storage, and distribution

- **Versioning:** Semantic Versioning (`vMAJOR.MINOR.PATCH`) sourced from
  `project.version` in [`pyproject.toml`](./pyproject.toml) and exposed as
  `ollama_claude_proxy.__version__`.
- **Dependency updates:** weekly Dependabot PRs for `uv` and `github-actions`,
  assigned to `@psenger` (see [`.github/dependabot.yml`](./.github/dependabot.yml)).
- **Container image:** built from [`Dockerfile`](./Dockerfile) (Python
  3.12-slim, locked `uv` deps, non-root user, stdlib `HEALTHCHECK`).
- **Release process:** manual signed tag push triggers
  [`.github/workflows/release.yml`](./.github/workflows/release.yml), which
  verifies the tag matches `pyproject.toml`, runs `ruff` and `pytest` (90% gate),
  builds wheel (`.whl`) and source tarball (`.tar.gz`) artifacts via `uv build`,
  and publishes them to
  [GitHub Releases](https://github.com/psenger/ollama-claude-proxy/releases)
  with auto-generated notes. No PyPI or container registry publish pipeline is
  configured yet.

```bash
git checkout main && git pull --prune
git tag -s v0.1.0 -m "Release v0.1.0"
git push origin v0.1.0
```

> Bump `project.version` in `pyproject.toml` on a PR to `main` before creating
> the next tag (for example, `v0.1.1` for fixes or `v0.2.0` for new features).
