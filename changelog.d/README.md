# Changelog fragments

A pull request that changes what the app does adds its CHANGELOG line here, as a file of its own, rather than
editing `CHANGELOG.md`: two pull requests then never conflict over the changelog, and each merges once its own
checks pass.

- One file a change, named for its branch: `changelog.d/<branch>.md`.
- It holds the line as it will read under *Unreleased*: one bullet, `- `, wrapped at 120 columns, with the
  issue it's for, `(#915)`.
- `uv run python scripts/changelog.py` folds the fragments into `CHANGELOG.md`'s *Unreleased*, oldest first
  (by when each was added in git), and deletes them; run it before a release renames *Unreleased* to its version,
  or whenever the file should catch up. `--check` only checks them (`tests/test_docs.py` runs it).
- A version bumped and dated before its last pull requests merged takes theirs with
  `--into <version> --date <tag's day>`, so its release notes list everything its build holds.
