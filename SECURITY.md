# Security

Report a vulnerability privately through the repository's Security tab, with
"Report a vulnerability". Please do not open a public issue for it.

Include the affected crate or element, the version or commit, and an input
that reproduces the problem if you have one.

Parsers, demuxers and network elements read untrusted input. A crash, a hang or
an unbounded allocation caused by crafted input counts as a vulnerability, as
does a remote source accepting data it should refuse.

g2g is pre-release. Fixes land on `master` and ship in the next crates.io
release.
