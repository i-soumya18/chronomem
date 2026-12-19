# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability, exposed credential, or safety issue in ChronoMem, please **do not** open a public issue with sensitive details.

Instead, report it privately via **GitHub Security Advisories**:
- https://github.com/i-soumya18/chronomem/security/advisories/new

Include a concise description, reproduction steps, and potential impact. Maintainers will acknowledge and triage reports promptly.

## Credential & Secret Hygiene

ChronoMem connects to external and local LLM APIs. Contributors and users must follow these rules:

- **Never commit `.env` or secret files.** Keep real API keys (`GOOGLE_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `CHRONOMEM_LOCAL_API_KEY`) strictly in local `.env` (permissions `600`) or your deployment secret manager.
- **Keep `.env.example` placeholder-only.** Never place live keys, private tunnel URLs, or personal identifiers in `.env.example`, tests, scripts, or docs.
- **Inspect benchmark outputs before committing.** Committed JSON/CSV files under `results/` must contain only synthetic benchmark data, model identifiers, metrics, and evaluation text — never API keys, request headers, or personal conversations.
- **Rotate compromised keys immediately** if a secret is ever accidentally pushed to a remote repository.
