# M21-A — verified public source publication

**PROCEED to M21-B.** Owner explicitly approved public visibility, MIT for
original code and a separate privacy-reviewed snapshot. Earlier preflight
blockers are resolved; original preflight is retained as dated evidence.

Repository: https://github.com/Sharvil9/fine-tuning-small-local-language-models
Public default branch main. Initial snapshot
`8ab223461dbbae7d67b499bcde6f4f23cfcc9ac0`; canonical source
`2d653c5e254816be1344b8d52e1e6be16286febf`; annotated tag
`massive-snapshot-v0.1.0` resolves to that public snapshot. They are independent
histories, not tree-identical commits or recreated historical development.

Existing canonical ten commits/identities remain reachable and unchanged; no
public remote is attached there. Isolated public checkout lives under the
ignored `runs/m21-publication/public/`; its Git has no alternates or canonical
objects/refs. Reviewed193-file initial tree matches remote recursively. Public
root commit has no parents; author and committer use the ID-based no-reply
address derived from authenticated GitHub account92010337/Sharvil9 and the
[official format](https://docs.github.com/en/account-and-profile/reference/email-addresses-reference).
CLI authentication and normal non-force push succeeded. No tokens were logged.

GitHub API verified owner, public visibility, default branch, commit/tree and
no-reply metadata; git ls-remote verified main and peeled tag; anonymous raw
HTTP200 byte comparisons verified README, LICENSE and inference source. No model
release assets, Git LFS, external backups, deployment or real actions occurred.
Full machine-bound environments, model weights, adapters, data, optimizer states
and private run logs remain excluded. Compact dataset-derived examples retain
separate notices, not an MIT relicense. See THIRD_PARTY_NOTICES.md.

The exporter maps every included canonical/public file hash in PUBLICATION.json,
redacts personal emails and owner-machine paths, and labels these as public
representations. Thirty files differ from canonical input, including public
README framing. Historical artifact checksums are retained as references to
original artifacts, never falsely changed to sanitized bytes. The public model
manifest uses a repository-relative model_dir, requiring source-root invocation;
its integrity pin and Lab runtime pin are updated in the public copy only.
Prompt, decoder and scoring algorithms stay unchanged. Canonical frozen sources
and full experiment evidence remain available locally.

One necessary public-copy CLI regression used existing dependencies/assets,
`PYTHONPATH=PUBLIC_ROOT/src`, offline flags, original M13 and a normal development
light command. Exit0 after9.069s, stop,112 tensors verified. Its raw record and
logs are ignored local artifacts. No historical benchmark or training was run.
A bounded scan of all193 selected public files found no known owner-home paths,
private emails, credential-pattern matches or prohibited artifacts; it is not
a universal privacy guarantee. All exported Python files parsed. Exporter
regex self-redaction was caught and fixed before publication, in an honest
canonical correction commit; no failed public history was rewritten.

MIT was added using authenticated owner's public display name and current year;
its scope excludes Gemma/FunctionGemma, MASSIVE, Spider and dependencies. Source
links/notices retain dataset attribution and applicable share-alike conditions.
The standard license text is available from the
[Open Source Initiative](https://opensource.org/license/mit).

Future publication uses `scripts/prepare_public_snapshot.py`: commit reviewed
canonical changes, export tracked source to the same isolated public checkout,
review full diff/privacy/hash mapping, incrementally commit with no-reply
metadata, normal push main, and verify remote tree/ref/content. Never copy .git,
attach the public remote to private history, force-push or recreate the public
repo. The helper does not delete stale files; review legitimate removals
explicitly, and force-add only allowlisted historical scripts. A public
snapshot mapping stores source commit and per-file canonical/public hashes.

Same-disk M15 preservation remains; GitHub is not a backup of owner-only trained
artifacts. No independent off-device adapter recovery or other-machine inference
claim is made. The historical snapshot/tag remains stable while M21-B adds a
separate reviewed documentation commit. Initial verification, launch, exact
commands, export/regression records are under `runs/m21-publication`;
compact verified facts are in m21-a-publication.json. Current final canonical
and public commit identities are saved in completion.json after final commits.

Focused public-source Lab/API fixture checks passed26, skipped1 in6.94s. The
skip requires excluded external M14 raw artifacts. No model generation occurred
in those tests. Canonical diff validation and all exported Python AST checks
passed. No full historical suite or repeat inference was performed.
