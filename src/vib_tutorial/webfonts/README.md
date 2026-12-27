# The notes' web fonts

The exported notes (`course/notes_export.py`) use these fonts instead of the app's `.otf` files in `../fonts`.
They are the same fonts at the same versions, in WOFF2, and come to about half the size. Each is the project's own
release file, **unmodified**:

- IBM Plex Sans, version 3.006 (Regular, Bold, Italic, Bold Italic): `fonts/complete/woff2/` of the npm package
  `@ibm/plex-sans` 2.0.0. The license is `OFL-IBMPlexSans.txt` (SIL OFL 1.1, Reserved Font Name "Plex").
- STIX Two Text, version 2.13 b170 (the same four styles): `fonts/static_otf_woff2/` of
  github.com/stipub/stixfonts at tag v2.13. The license is `OFL.txt` (SIL OFL 1.1). STIX Fonts™ is a trademark of
  The Institute of Electrical and Electronics Engineers, Inc.

Keep the files unmodified: under the OFL, a subset or any other change is a Modified Version, which may not use a
Reserved Font Name. To update the fonts, take the new release files and match `../fonts`' versions.
