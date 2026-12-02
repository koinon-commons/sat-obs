# Security policy

## Supported versions

sat-obs is pre-1.0 research software. Only the latest release on `main` receives fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through
GitHub's private vulnerability reporting: open the repository's **Security** tab, choose
**Report a vulnerability**, and describe the problem with a minimal reproduction and the
affected version. We aim to acknowledge a report within seven days.

Vulnerabilities in dependencies (JAX, NumPy and others) should be reported upstream. Tell us
as well if the version pinned in `uv.lock` is affected, so we can update the lock.

## Safety statement

sat-obs is research software. Its outputs are model estimates with stated uncertainty. They
never imply that a structure is safe to occupy, and they must not be used as the sole basis
for an occupancy, evacuation or engineering decision. Such decisions need a qualified
engineer and independent evidence.
