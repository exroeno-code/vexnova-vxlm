# Security Policy

VEXNOVA LABS takes security, privacy, and responsible disclosure seriously.

## Reporting a vulnerability

Do not disclose suspected vulnerabilities in a public issue, pull request, discussion, or commit. Report them privately through the repository maintainer contact options on the VEXNOVA LABS GitHub profile. Include the affected repository, path or commit, impact, safe reproduction steps, and a suggested mitigation where available.

Do not include live credentials, personal data, or weaponizable exploit details in the initial report. If sensitive material is required, request a private channel first.

## Supported versions

The default supported target is the current `main` branch unless a repository README states otherwise. Older commits, forks, archived previews, experiments, and third-party dependencies may not receive security fixes.

## Security requirements

- Never commit secrets or private data.
- Use least-privilege credentials and isolated test environments.
- Preserve authentication, authorization, validation, CSP, RLS, and dependency protections.
- Review new dependencies and external assets for provenance and licensing.
- Do not weaken controls to make a test pass.
- Require explicit maintainer authorization for production changes, account changes, data exports, payments, or external messages.

This project does not currently publish a formal response-time SLA. Security review and validation do not guarantee that a system is secure or production-ready.
