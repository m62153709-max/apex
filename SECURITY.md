# Security policy

## Scope of this project

APEX is a research codebase and a local, read-only web terminal for probabilistic sports forecasting. It is research
output only. It offers **no betting advice and no wagering functionality**, and none will be accepted: no stake sizing,
no tips, no connections to sportsbooks or exchanges, no automated wagering, no spending of money. Forecasts carry no
guarantee of accuracy.

## Reporting a vulnerability or a leak

Please report privately rather than in a public issue:

- Use GitHub's "Report a vulnerability" (private security advisory) on this repository's Security tab.
- If that is unavailable, open a minimal public issue that says only "security contact requested", without details, and a
  maintainer will arrange a private channel.

Examples of what to report: a secret, token or credential committed anywhere in the history; personal data or private
paths; a way to make the web terminal read files outside the repository (path traversal) or execute code; a flaw that
lets someone rewrite the forecast ledger undetected; a dependency with a known exploitable vulnerability.

You can expect an acknowledgement within a week. This is a volunteer research project and has no bug bounty.

## No secrets in the repository

- The repository must contain no API keys, tokens, passwords, cookies or private keys. No part of APEX needs a paid or
  authenticated API; all data sources are free and public, accessed without logging in.
- Do not commit `.env` files, credentials, or files copied from a personal machine.
- If you find one, report it privately as above. Treat any exposed credential as compromised and revoke it; deleting it
  from the latest commit does not remove it from history.
- The release tooling in `ops/release/` scans for secret-like patterns, email addresses and local paths before a public
  build is produced.

## Hardening notes for users

- The web terminal binds to `127.0.0.1` by default (`npm start`). Do not expose it to a network without adding your own
  authentication; it was designed as a single-user local tool.
- The forecast ledger's tamper evidence is a SHA-256 hash chain plus anchors. It detects edits, deletions and
  truncation, but only relative to anchors you have stored somewhere an attacker cannot rewrite (for example a public git
  history). It is not a substitute for access control.
- Downloaded files and web text are treated as data, never as instructions.

## What is not a security issue

Disagreements about a statistical method or a result are welcome as a research question (use the "Research question"
issue template), not as a security report.
