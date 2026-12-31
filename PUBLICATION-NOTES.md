# Publication and future updates

Canonical original history and assets remain local. This repository has an
independent initial snapshot, with no original Git objects, refs or alternates.
PUBLICATION.json maps the canonical source commit and each canonical/public file
hash. Replaced host paths and personal emails do not change numerical results.
Original historical checksums refer to the original private artifacts, not their
sanitized derivatives. Do not substitute public hashes into historical claims.

The public base provenance is a labeled derivative: model_dir is repository-
relative. Run the CLI/API/Lab from this source root with separately acquired
pinned assets. The only runtime changes are the manifest hash pin and Lab's
matching runtime hash pin. Prompt, decoding and scoring algorithms are unchanged.
Canonical frozen benchmark replay requires original canonical sources/artifacts;
public sanitized launch records are evidence, not promises of identical hashes.

Future updates: commit reviewed canonical work locally; invoke
`rtk proxy python3 scripts/prepare_public_snapshot.py DESTINATION` from the
canonical checkout against this separate public checkout; review its complete
staged diff, PUBLICATION.json and privacy scan; commit incremental meaningful
changes here with GitHub no-reply metadata; normal non-force push main. Never
add this public remote to the canonical repository or copy its .git directory.
The exporter does not delete stale files: review tracked deletions explicitly
before publishing, and never stage ignored local model assets. No automatic push.
Source publication is not an off-device backup of excluded trained adapters.
