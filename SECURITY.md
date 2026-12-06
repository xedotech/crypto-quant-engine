# Security Policy

## Security-First Architecture

`crypto-quant-engine` is designed strictly for **offline backtesting, quantitative research, and simulated paper trading** by default:

- **No hardcoded credentials**: Legacy `secrets_default.py` has been removed. Optional API variables in `.env.example` are empty and ignored by Git.
- **Explicit dry-run guardrails**: All execution paths default to `mode="paper"` (`dry_run=True`, `allow_live=False`). Live order routing is intentionally disabled unless explicitly unlocked with environment checks, preventing accidental real-money order placement.
- **Secret redaction**: Configuration representations redact any loaded key/secret material before logging or serialization.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.2.x   | Yes       |
| < 0.2   | No (legacy upstream scripts archived) |

## Reporting a Vulnerability

If you discover a security vulnerability, please **do not** open a public GitHub issue with sensitive details.

Instead, report it privately via GitHub Security Advisories on the repository (`xedotech/crypto-quant-engine`) or contact the maintainer at `Oviezibe.official@gmail.com` with:

1. A description of the issue and potential impact.
2. Steps to reproduce or a minimal proof of concept.
3. Any suggested remediation if known.

We will acknowledge receipt promptly and work on a coordinated fix.
