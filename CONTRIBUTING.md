# Contributing to Ollama-Claude-Proxy

We love your input! We want to make contributing to Ollama-Claude-Proxy as easy and transparent as possible, whether it's:

- Reporting a bug
- Discussing the current state of the code
- Submitting a fix
- Proposing new features
- Becoming a maintainer

## Any contributions you make will be under the MIT Software License
In short, when you submit code changes, your submissions are understood to be under the same [MIT License](http://choosealicense.com/licenses/mit/) that covers the project. Feel free to contact the maintainers if that's a concern.

## Report bugs using Github's [issue tracker](https://github.com/psenger/ollama-claude-proxy/issues)
We use GitHub issues to track public bugs. Report a bug by [opening a new issue](https://github.com/psenger/ollama-claude-proxy/issues/new); it's that easy!

## Write bug reports with detail, background, and sample code

**Great Bug Reports** tend to have:

- A quick summary and/or background
- Steps to reproduce
  - Be specific!
  - Give sample code if you can.
- What you expected would happen
- What actually happens
- Notes (possibly including why you think this might be happening, or stuff you tried that didn't work)

## Pull Requests & Branching

This repository uses **trunk-based development** on **`main`**:

- Create a short-lived branch from `main` for each change (for example, `fix/...`, `feat/...`, or `docs/...`).
- Open a pull request directly against `main`.
- Keep commits signed (GPG/SSH).
- Pull requests are **squash-merged** into `main`, and branches are automatically deleted after merge.

## Releasing

Releases use Semantic Versioning (`vMAJOR.MINOR.PATCH`) triggered by pushing a signed tag on `main`:

1. Update `version` in `pyproject.toml` on a short-lived branch and merge the PR into `main`.
2. Pull the latest `main`:
   ```bash
   git checkout main && git pull
   ```
3. Create and push a signed version tag matching `pyproject.toml`:
   ```bash
   git tag -s v0.1.0 -m "Release v0.1.0"
   git push origin v0.1.0
   ```
4. GitHub Actions (`.github/workflows/release.yml`) will verify the tag matches `pyproject.toml`, run `ruff` and `pytest` (90% coverage gate), build the package (`uv build`), and publish a GitHub Release with auto-generated notes.

## License
By contributing, you agree that your contributions will be licensed under its MIT License.

## References
This document was adapted from the open-source contribution guidelines for [Facebook's Draft](https://github.com/facebook/draft-js/blob/a9316a723f9e918afde44dea68b5f9f39b7d9b00/CONTRIBUTING.md).