# M21-A — publication preflight; blocked before external mutation

**Status: BLOCKED. Nothing published. M21-B has not begun.**
The owner authorized GitHub publication followed by FunctionGemma-first
investigation, in that order. The brief separately requires public-visibility
confirmation when not explicit, and a stop when sensitive committed history is
found. These gates remain unresolved. This is a preflight record, not a
successful publication or specialization-feasibility report.

## Inspected source and GitHub state

Source root is the assigned Project 01 repository. Branch `master`, initially
clean at `29aa4c301c904a6f8654139d01f80d4194b3080d`; ten reachable commits;
no remotes or tags. No unrelated local project was inspected or modified.
The linked GitHub connector identifies owner `Sharvil9`. A read-only listing
returned 24 accessible owner repositories; none matched this Project 01 identity.
The recommended `Sharvil9/fine-tuning-small-local-language-models` lookup
returned HTTP404. This does not prove the absence of repositories inaccessible
to the connector. No repository was created or visibility changed.
Local `gh auth status` returned1; its token/account details were suppressed.
The connector authenticates successfully, but Git CLI push authentication was
not verified. No authentication secret was requested or exposed in this report.

## Bounded reachable-history review

Commands used `rtk proxy git status`, `git rev-parse`, `git remote -v`,
`git log --all`, `git tag --list`, `git rev-list --objects --all`,
`git cat-file -t` and `git cat-file blob`, orchestrated with Python. All ten
commits and237 distinct reachable blobs (6,570,893 bytes) were inspected.
High-specificity patterns covered private-key headers, Hugging Face tokens,
GitHub tokens and AWS access-key identifiers. Zero pattern matches, zero blobs
over10MiB and zero prohibited weight/environment/cache/dataset paths were found.
This is a bounded pattern/path review, not proof that every possible secret,
private detail or license issue is absent. Legitimate historical evidence and
six intentionally tracked run scripts remain included.

**Privacy blocker:** all ten existing commits contain non-no-reply author or
committer email metadata. Thirty-four historical blobs contain owner-machine
paths. These are personal metadata requiring an explicit disclosure decision,
not detected access credentials. Examples include the model provenance JSON,
training console/launch evidence, M18 quantitative evidence and its Lab snapshot.
Actual email values and machine-path values are deliberately omitted here.
Removing a file or changing Git identity in a new commit does not remove the
old reachable values. No history rewrite, filtering, deletion or force-push ran.
GitHub documents that changing commit email affects future commits and leaves
previous commits associated with the previous address:
[GitHub commit-email documentation](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/setting-your-commit-email-address).

## Licensing and publication preparation

No project source-code license is present. Recommend MIT for owner-authored
code as an option, subject to owner approval and third-party review. No license
was granted or silently applied. GitHub distinguishes public visibility from
an open-source license; absent a license, default copyright restrictions remain,
while GitHub's platform viewing/forking provisions still apply:
[GitHub licensing documentation](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).

M19 README/release notes already document Gemma model conditions, MASSIVE
CC BY4.0 attribution, MASSIVE/SLURP citations, source/artifact separation and
portable-inference limits. Historical Spider material needs its applicable
attribution/share-alike notices retained in any publication package. These
existing notices are not a blanket grant over mixed code/data/model material.
Before final publication, finish the exact package's third-party notice review;
no model or adapter distribution is proposed. No installation, lockfile,
packaging, inference or benchmark change was needed at this gate. Existing
M19 executed inference evidence remains applicable and was not rerun.

## Preservation and recovery

M13 step1440 remains the established MASSIVE release. Its weights were rehashed
and match `dc585c7c960a1f3257836ca1c481290ba99024ee3141a68113e80809f2853b90`.
The M15 source archive and preservation directory remain present. The recorded
M15 inventory covers12,333 copied artifact files; this preflight did not repeat
that full backup/hash operation. Existing copies are on the same physical disk,
not independent disaster recovery. Owner-held M12/M13 adapters require those
local artifacts; source Git alone cannot recreate them. Upstream base weights
are revision/hash identified, subject to access conditions; labels can be
restored or derived from pinned train/validation inputs. M17/M18 later evidence
remains local and versioned/ignored according to existing conventions; full
independent off-device coverage has not been established. No large copy,
external asset upload, deletion, model download or Git LFS migration ran.

## Decisions needed and exact continuation

1. Explicitly confirm public visibility or choose private publication. The brief
   authorizes publication but describes public as a recommendation subject to
   confirmation; do not infer public consent from portfolio intent.
2. Decide whether existing personal email and historical machine-path metadata
   may be disclosed as-is. If not, agree a separate reviewed publication plan
   that preserves the canonical local history. Do not automatically rewrite it,
   fabricate history or claim a later deletion sanitizes earlier commits.
3. Approve MIT for original code or choose another/no source license. An unlicensed
   repository can be visible, but must not be labeled unrestricted/open source.

After decisions, finalize a concrete publication tree and history review,
verify push authentication, use or create the authorized owner repository,
non-force push the reviewed branch/tag if approved, and verify remote identity,
commit, visibility and accessible files. Only then start M21-B. No FunctionGemma
cache discovery, compatibility investigation, workflow selection, dataset work,
benchmark or training was performed. Group A and FunctionGemma270M are accepted
future direction, not implemented capabilities. M20 remains deferred.

Published repository URL/visibility/branch/commit/tag: **none**. No remote or
canonical history changes. This report plus PLAN/HANDOFF are the only intended
local updates; they are left uncommitted pending owner publication decisions.
No approval-review rejection occurred; the blockers arise from M21's explicit
publication/privacy gates.
