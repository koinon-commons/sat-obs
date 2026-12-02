## Summary

<!-- What does this change and why? Link the issue if there is one. -->

## Evidence

<!-- Tests added or changed, and the measured numbers they produce (absolute values, with the
tolerance). -->

## Checklist

- [ ] Tests were written first, and `uv run pytest` (fast tier) passes locally.
- [ ] No tolerance is loosened and no test is deleted, skipped, xfailed or mocked to make it pass. Tolerances and constants come only from the registry and `satobs.testing.tolerances`.
- [ ] Every judgement call or deviation is recorded with reason and evidence.
- [ ] No em-dashes in prose (docs, comments, commit messages).
- [ ] Commit messages carry no trailers (no `Co-Authored-By`, no `Generated with`).
- [ ] `CHANGELOG.md` has an entry under "Unreleased" for user-visible changes.
