# Reporting a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/JH427/SIN/security/advisories/new). Do not file public issues or post exploit details in a PR. Include the revision, affected component, impact and smallest safe reproduction. Use synthetic inputs; never attach credentials, customer data, weights or full core dumps.

The review targets `main` and the latest stable release. Earlier tags are historical; no response SLA or ongoing backports are promised. Please coordinate disclosure with the maintainer.

## Running SIN safely

- Use a trusted checkout as a regular user. Review build scripts and `local.mk`; Make can execute code at parse time. Do not run arbitrary forks on a machine that holds credentials or private data.
- Treat model files, tokenizers, caches and tuning profiles as untrusted unless their provenance is verified. A checksum checks identity, not safety. A parser crash, out-of-bounds access or cross-request data disclosure belongs in a private report.
- Keep the development API on loopback. It is not a hardened multi-tenant service. Never trust model-generated tool arguments: enforce your own allowlist, workspace boundaries and authorization outside the model.
- Public CI uses disposable hosted machines, read-only repository permissions and no model or GPU access. Do not connect an unattended self-hosted runner with GPU or personal filesystem access to untrusted PRs.
