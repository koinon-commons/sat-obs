# Downstream consumers

This repository is published under `phylas-integrity` (`github.com/phylas-integrity/sat-obs`). That remains its only publish target. Publishing stays a human step through `scripts/export_public.sh`; no remote is configured and nothing is pushed from here.

`github.com/koinon-commons` is a separate organization for community-facing apps (school-screen, civic-monitor, field-kit, open-ledger). Those apps depend on this package. It is a downstream consumer only: no code, remote, branding or CI of this repository points at it.

## Constraint

sat-obs must run end to end with no Phylas account, data or closed weights. Every gated test uses open code and synthetic or human-downloaded open products; nothing in `src/satobs` may require a Phylas-only service, dataset or model file.
