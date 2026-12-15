# Harness import record

Source: github.com/phylas-integrity/cfdlab at `0284b8e5b74661884684eac0eb8ec644f40fb418` (fetched at that commit).
Substitutions: cfdlab to satobs, CFDLAB_ to SATOBS_, openfoam to oracle, `licensed_data` added to the fast-tier exclusion, cfdlab registry keys removed from test_provenance.py (key sets start empty), mkm1999 wheel assertion removed from test_wheel.py, hook test paths renamed.
Not imported unchanged: scripts/autorun.sh, init.sh and the hooks are written from KICKOFF_FULL.md Appendix A. Hashes below are of the files as imported and adapted; files later hand-edited by the human must be re-recorded.

| adapted file | cfdlab source | source SHA | sha256 of adapted file (LF-normalized) |
|---|---|---|---|
| `scripts/gate.py` | `scripts/gate.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `ce131f4c81ce16d315e23f0fd870b40c3cb560313f49dbf1f8f91ae1de68e1b1` |
| `scripts/guard_tests.py` | `scripts/guard_tests.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `7a9cd5dae2aa66f96f6697d33f644e167dbf33e0fbcf2c912294c3c7a22c478f` |
| `scripts/regen_golden.py` | `scripts/regen_golden.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `3cda5341edd15dc78e17b1b21aec133720f857fe545ec42b70e7931a97a9c0d9` |
| `scripts/vast/run_queue.sh` | `scripts/vast/run_queue.sh` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `02f6d153d2309755a5470c506bb4533153ecee62a202b96bb12adf32ab9bc884` |
| `src/satobs/testing/tolerances.py` | `src/cfdlab/testing/tolerances.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `49f3ef3cb35bf568b13aeed4df46603fa2af4d69f0b0753658d0794bdca80bb4` |
| `src/satobs/testing/provenance.py` | `src/cfdlab/testing/provenance.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `19dd8b2a21d9b9f17a00850ab4d8a0b45a252fbe2628832427fd1a44393db8ff` |
| `src/satobs/testing/jaxprs.py` | `src/cfdlab/testing/jaxprs.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `926cfcc0fe20e3ee9b136fe523f514eded454050a449b0541d27810b0cf96f8d` |
| `tests/conftest.py` | `tests/conftest.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `137c0e46e561b2b2d4fe8fedce34274e480abedc028ce1432d6c0b69b78753fe` |
| `.pre-commit-config.yaml` | `.pre-commit-config.yaml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `4c3c427e2d376f9809df2266dd9435a23f6ecf3187716903b31190f7638ebfb4` |
| `.gitattributes` | `.gitattributes` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `9002b9b9209b583654fd09dacd59ccaaa4c19df6f2a266c313c8a6f8262c8ddb` |
| `.python-version` | `.python-version` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `02e735b3dfe1c32833eb550b7ff8ffa17f5f2bc3fa1e7bae61a8f5a3883ce398` |
| `docs/conf.py` | `docs/conf.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `ce446a4b9d474f09e43092c65050c00b7b696c617f207ae6d55938f8c4a7348f` |
| `docs/dev/CODING_STANDARDS.md` | `docs/dev/CODING_STANDARDS.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `6b69f8e4674774722024f80b1e1146843334ae5eeeefeb6504255dffe4ad8f1e` |
| `docs/dev/TESTING_STANDARDS.md` | `docs/dev/TESTING_STANDARDS.md` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `e3d1fc3887c45ba3a0d4d5665c266096525d1b7faf58940261daec0cf9e9fd3b` |
| `.github/workflows/fast.yml` | `.github/workflows/fast.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `957e7d9ec7311c5ee3593a914bbe3899143c3b61d23135aac3f464a67304b901` |
| `.github/workflows/nightly.yml` | `.github/workflows/nightly.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `11715d7bc57a8951c1942f880b212595442b0f9ee8179db7ee57bba56ab894a8` |
| `.github/workflows/docs.yml` | `.github/workflows/docs.yml` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `a10884493f42743c1c081a608ab3c64af0bd281ba75e287c5a39d6255a762188` |
| `tests/unit/testing/test_tolerances.py` | `tests/unit/testing/test_tolerances.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `54f71118d3794cd5371bc55114d3d687ec6f1267d236a740d21cf419805175b2` |
| `tests/unit/testing/test_jaxprs.py` | `tests/unit/testing/test_jaxprs.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `c341a31f0a99225d7b12bd2270858152c0d8d77fb382a5fa7260fea01ffc7001` |
| `tests/harness/_bash.py` | `tests/harness/_bash.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `55e9821f371b8610c930230fa5f3534ac1f843a165d625aebeaca16cf9fe9a6c` |
| `tests/harness/test_gate_script.py` | `tests/harness/test_gate_script.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `e08360d5bd4935d89b8bc1c7cec7b89e870f7a050c6f14d091f6acdc5e39ea3a` |
| `tests/harness/test_guard_selftest.py` | `tests/harness/test_guard_selftest.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `bf0f839837f772dc53cd069dbac245e3ae433eb2e769c6159595465be16159e1` |
| `tests/harness/test_hooks.py` | `tests/harness/test_hooks.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `b717ff6a8e5a1f4c6c0ba3a95eccffded3fa5caf4d2b4b6888a18a2a17d15c41` |
| `tests/harness/test_init.py` | `tests/harness/test_init.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `b54ca1e4eb4960cc9b17f42886bb301b0bf730ba8e3878dcb1544e65d4593c02` |
| `tests/harness/test_jaxtyping_hook.py` | `tests/harness/test_jaxtyping_hook.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `1d718d96dd698d19db57813ec88089bbc45f4b9cdf736555fa81bb67999bdd4d` |
| `tests/harness/test_provenance.py` | `tests/harness/test_provenance.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `e398ecf7ab1ecebe8c8170fd08f02d8ff2ff91071cbc74b9ab41a634cd8f3156` |
| `tests/harness/test_regen_golden.py` | `tests/harness/test_regen_golden.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `69046af46ed7554a94895e948909fc4a7fed3952edd30eed394c69b734d84813` |
| `tests/harness/test_docs_build.py` | `tests/harness/test_docs_build.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `c5b519c1a462a166ed5af9ff5bf78cae64c1d390954d08334e025e7225b49c97` |
| `tests/harness/test_wheel.py` | `tests/harness/test_wheel.py` | `0284b8e5b74661884684eac0eb8ec644f40fb418` | `90e5ac77b2d852fea58c6e34a4a430f9c1a04cd13f9a8e7c2a0d87f22468d562` |

Update 2026-12-02: the hash of `tests/harness/test_provenance.py` was refreshed after commit 39de229 added the verified reference keys (speed_of_light, wgs84, sentinel1_cband, nisar_lband) to its VERIFIED_KEYS set, as the substitution rules expect. Previous hash `153e9ec105cc8c6ce90a5559acb6e9f33553a997638489225ac965a8edd13ee8`. Updated by the conductor at the user's request.

Update 2026-12-02 (public presentation pass): `docs/conf.py` 87dd88b0... to 0c3a6a13...; `.github/workflows/fast.yml` 54203ae4... to 957e7d9e.... `docs/conf.py` was rewritten to the cfdlab documentation layout (book parts, theme buttons, koinon-commons URLs) and `.github/workflows/fast.yml` gained CI skips for the tests that need files the public tree omits (init.sh, AGENTS.md). Updated by the conductor at the user's request.

Update 2026-12-02 (references verified): `tests/harness/test_provenance.py` 4f337a9e... to a3c50285.... The VERIFIED_KEYS, ADDED_KEYS and SPLIT_KEYS sets were extended for the newly verified OPERA, Mogi, Terzaghi and thermal-expansion keys, as gates.md rule 1 requires. Updated by the conductor at the user's request.

Update 2026-12-02 (more references verified): `tests/harness/test_provenance.py` a3c50285... to d9156322.... VERIFIED_KEYS, ADDED_KEYS and SPLIT_KEYS extended for the Okada checklist leaves, okada1985.limits (added, UNVERIFIED), and the Phase 04 to 08 literature keys (gates.md rule 1). bamler_hartl1998 stays UNVERIFIED (paper not read). Updated by the conductor at the user's request.

Update 2026-12-05: `tests/harness/test_provenance.py` d9156322... to 75e97631.... VERIFIED_KEYS gained okada1985.limits (derived, rule 1) so the registry and the test sets agree. Updated by the conductor.

Update 2026-12-07: `tests/harness/test_provenance.py` 75e97631... to 82c75642.... VERIFIED_KEYS and ADDED_KEYS gained wright2004_case1 and wright2004_table1 (gates.md rule 1). Updated by the conductor.

Update 2026-12-07: `tests/harness/test_provenance.py` 82c75642... to e398ecf7.... ADDED_KEYS gained touzi1999 (UNVERIFIED: paper closed access, not read). Updated by the conductor.

Update 2026-12-14 (docs expansion): `docs/conf.py` 0c3a6a13... to ce446a4b.... `BOOK_PARTS` gained `forward_models`, `noise` and `verification` for the new book parts; nothing else changed. Updated at the user's request.
