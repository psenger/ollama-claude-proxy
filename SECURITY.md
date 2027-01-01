# Security policy

## Supported versions

Security fixes are applied to the latest commit on `main` and the most recent
tagged release.

| Version | Supported |
| --- | --- |
| `main` / latest `v*` release | Yes |
| Older releases | No |

## Reporting a vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, report them privately using GitHub's Security Advisories feature:

1. Go to the repository's **Security** tab on GitHub.
2. Click **Report a vulnerability**.
3. Include as much detail as possible:
   - Affected endpoint, file, or dependency
   - Steps to reproduce or proof of concept
   - Expected impact and any suggested mitigation

If private advisory reporting is unavailable for you, contact the maintainer
via the GitHub profile [@psenger](https://github.com/psenger).

## Response expectations

- **Acknowledgement:** within 5 business days
- **Triage & status update:** within 10 business days
- **Fix & disclosure:** coordinated privately before any public advisory or
  release note is published

## Deployment security notes

This proxy forwards requests using a single `ANTHROPIC_API_KEY` environment
variable and does **not** implement client authentication or rate limiting on
its own. When running it:

- Bind or expose it only on `localhost` or a trusted private network.
- Never commit `.env` files or API keys (`.env` is gitignored).
- Keep dependencies up to date via `uv.lock` and Dependabot PRs.
- Avoid running with `LOG_LEVEL=DEBUG` in shared environments where request or
  response previews may be captured in logs.
