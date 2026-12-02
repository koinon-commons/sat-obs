# Changelog

All notable changes to sat-obs are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor versions may
change public interfaces.

## [Unreleased]

### Pending

- Phase 01 verifier sign-off. The Phase 01 items below are implemented and pass their gate
  criteria, but they are not called verified until the independent verifier signs off.

## [0.0.1] - Unreleased

First tagged snapshot. It lists only what exists in the tree.

### Added

- **Harness**: the import of the build harness (gate runner, guard tests, license gate,
  provenance and table checks, CI workflows for the fast, nightly and docs tiers).
- **Interfaces**: the core protocols and contracts in `satobs.core` and `satobs.contracts`.
- **Registry**: a reference registry with provenance and a VERIFIED or UNVERIFIED status per
  entry. Tolerances and constants come only from the registry and `satobs.testing.tolerances`.
- **Geometry, conventions and observation data model**: `satobs.geometry` (frames, CRS,
  sensors, frozen conventions) and `satobs.obs` (observation containers, mask, downsample).
- **Reference keys**: nine reference keys (23 values: speed of light, WGS84, Sentinel-1 C-band, NISAR L-band, OPERA DISP-S1 and static conventions, Mogi 1958, Terzaghi, thermal expansion) verified against their primary sources.

[Unreleased]: https://github.com/koinon-commons/sat-obs/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/koinon-commons/sat-obs/releases/tag/v0.0.1
