# Offline operator checks

Run from the project root. `python3.13` may be an absolute executable path.
Use an owner-only local filesystem outside Git, not network storage. In these
commands `H` is the authenticated read-only handoff and `L` the private root.
Supply absolute paths and SHA-256 pins from a separate trusted checkpoint,
**not** a request, a candidate bundle or a hash supplied by its author. Check the
operator's current route, budget, role, release applicability and revocations
first. No command issues, signs, consumes or renews authority.

## Source downloads

Git ZIP and tar archives include the reviewed source paths listed in
`.gitattributes`. Keep the literal file entries in `.gitignore` and
`.gitattributes` in sync. Include the parent directories in both lists.
The archive test checks the bytes of every included file and verifies that
unlisted files stay out even if someone adds them to the index.

Archive rules only affect downloads. Anyone with repository access can
read tracked files and history. Keep private handoffs and evidence outside
Git. The release checks below still apply independently.

## One private sequence

```sh
ledger() { python3.13 -BEs release/ledger.py --db "$L/ledger.sqlite3" "$@"; }
# Once on a NEW ledger only, after authenticating the complete projection:
# ledger import --input "$H/register.json" --pin "$REGISTER_PIN"
ledger verify --head "$HEAD_PIN" --input "$H/register.json" --pin "$REGISTER_PIN"
# Export once to a NEW private name; review independently before any selection.
# ledger index --head "$HEAD_PIN" --out "$NEW_PENDING_FILE"
```

Keep each returned head independently, including after import. A write takes a
SQLite `BEGIN IMMEDIATE` lock, replays the linked events, checks the expected
head and commits once with full synchronization. A losing writer stops. Recheck
the authoritative history before retrying. On lost acknowledgement, conflicting
pins, a missing entry or an incomplete import, **hold** and reconcile with the
independent register; never truncate, reseed, guess the next number or replay
an uncertain submission. SQL guards and chaining are not protection against a
storage owner replacing both the journal and its independent checkpoint.

The import preserves metadata, not bodies. Keep originals, client data and
Gateway history in dedicated private storage. Compare source, prompt, client,
history and response digests in their own byte domains. Preserve UTC, native
identifiers and `finalLFomitted` exactly. Do not normalize or infer a digest
from a different digest. No user event means no recorded prompt, even if a
reservation had a prepared digest. Missing outcomes remain unknown. A later
operator annotation is not the native event time. An earlier rejection is not
removed by a correction. Synthetic pending entry (no text or identifiers):

```json
{"position":1,"kind":"turn","state":"reserved","prompt":"unknown"}
```

Only the trusted operator may reconcile a **real** record. Provide a separately
verified metadata file and its trusted byte pin for one operation at a time:

```sh
ledger outcome --head "$HEAD_PIN" --input "$OUTCOME_FILE" --pin "$OUTCOME_PIN"
# Checkpoint the returned head, then verify against the original import again.
```

`outcome` takes `{id,value}`; value has `native`, `reportedUSD`, `tools` in
projection format (exact keys in `ledger.py`). For `decision`, value is the
separately checked review verdict, bound to both response digests and the
corrected root. For `interrupt` use `utc,evidence_sha256` instead; the slot
stays consumed. A later real outcome may reconcile an interruption. Use the
same command form with the appropriate operation, new head, file and pin.
For a separately authorized assignment only:

```sh
ledger reserve --head "$HEAD_PIN" --input "$RESERVATION_FILE" --pin "$RESERVATION_PIN"
```

Supply exactly `BASE` from `ledger.py` plus `kind` (`turn`, `child`, `review`,
`correction`), with a fresh private reference, no ID, outcome, prompt text or
status. Set `parentOC` for children, reviews and corrections; a review targets a
completed response, a correction targets its negative review. Save the returned
allocation and checkpoint **before** dispatch. Use one live allocator only.

## Review the reserved first tree

```sh
export LAB_INTENT="$L/intent.json" LAB_MANIFEST="$L/manifest.json"
export LAB_INTENT_PIN LAB_MANIFEST_PIN
python3.13 -BEs release/evidence.py --db "$L/ledger.sqlite3" --head "$HEAD_PIN" \
  --handoff "$H" --intent "$LAB_INTENT" --pin "$LAB_INTENT_PIN" \
  --bindings "$L/checks.json" --bindings-pin "$BINDINGS_PIN"
python3.13 -BEs release/control.py verify
python3.13 -BEs -m unittest discover -s release -p 'test_*.py' -v
```

`evidence.py` reproduces the historical first-write check through the open
reservation, **not** a fresh destination inspection or a future acceptance.
Record the prospective parent, exact sorted paths, scope, authenticated recheck
and time outside Git before edits. `control.py manifest` creates a new private
review candidate from that pinned intent, never an approval. The manifest lists
all source paths, modes, lengths and SHA-256 digests. `verify` requires an empty
index and unborn `main` with no refs in this mode. Leave both parent-proof
variables unset. The first tree still accepts only the original path grammar.
Record all outcomes, including refusals, unsuccessful attempts and skips.

## Separately reviewed successor (local, unpushed main only)

This gate describes the original private integration workflow. A successor
can inventory a root `LICENSE` that was already present in its signed parent.
The initial tree still excludes it. Neither this gate nor an archive check
permits adding, replacing or removing a license. The historical controls
retain their original sensitive-path exclusions. They cannot certify a
published checkout or grant permission to publish.

Never rerun bootstrap, import history again or initialize another repository.
The ledger, event encoding, replay, external head and single-writer discipline
are unchanged. For **every** acceptance the operator independently checks the
reviewer's actual model family against the author's, including provider aliases;
different strings do not establish independence. No physical/device authority
is available. Author acceptance and separate release-control review are both
required. Nothing below is dispatch, signing or delivery permission.

Only the operator supplies private inputs and authenticates their exact byte
pins out of band. Use the four variables above plus `LAB_PARENT_PROOF` and
`LAB_PARENT_PROOF_PIN`. No private input, receipt, backup, name or allocation
number belongs in Git. Use new private filenames and `common.save` encoding
(compact sorted JSON plus one LF); pins hash the actual file including LF.

1. **Before edits**, pin the successor intent outside Git. Its exact fields are:
   - `recorded` (UTC), `parent` (full approved object ID), `branch`
     (`refs/heads/main`), `refs` (that one full name mapped to `parent`), and
     `hooks` (unchanged effective `git config --path --get core.hooksPath`).
   - `identity`: SHA-256 of the exact UTF-8 `Name <email>` bytes without LF or
     timestamp, identical for effective author and committer. `signer`: SHA-256
     of the independently approved parent signer's canonical fingerprint bytes.
   - `recheck` with `remoteRefs` (empty array) and `destination`: positive
     numeric repository `id` and `owner` ID, `full_name`, `private` and
     `verifiedByNameAndId` true, `default_branch` main, `clone_url`,
     `intendedFetch` and `intendedPush` identical. Verify all private identity,
     ownership, permissions and remote state independently; Git checks only
     local observations, including the sole origin's effective URLs.
   - `paths`: **complete** resulting tree; `changes`: **only** additions and
     edits. Both are sorted, unique literal file lists. No deletion or rename.
     Only the two hook files, `.gitignore`, `release/control.py`,
     `release/test_control.py`, `release/OPERATIONS.md` and individually
     reviewed source under `measurement/`, `grading/` or `openclaw/` can
     change. Keep all other parent files byte-identical. No blanket grants.
     Include any required `.gitignore` edit in both reviews: reopen each
     ancestor, re-ignore its children, then unignore the exact file, e.g.
     `!/grading/`, `/grading/*`, `!/grading/rubric.py` on separate lines.
     Never force-add. Use ordinary UTF-8 files (0644; tracked hooks 0755).
2. The independent **external offline gate** verifies the signed parent and
   exact tree against the approved signer and trust store, including validity,
   revocation and signer identity, and rechecks the intent, branch, all refs,
   identity, private destination and installed hooks. Only after acceptance
   issue and separately authenticate the parent proof: `intent` (intent file
   pin), `parent`, `tree` (Git tree object ID), `signer`, `signature` VERIFIED,
   `verdict` ACCEPT, `issued` and `expires` (UTC, after intent, at most 120 s
   apart). Renew by rechecking, never by extending a stale receipt. The proof
   binds the full intent, not approval of the proposed bytes. The gate also
   requires native `git verify-commit` success each time; exit status alone
   cannot identify the approved signer. Use audited offline Git, verifier,
   configuration and PATH, no automatic key lookup or repository-supplied
   verifier. No network lookup is a substitute for the independent checkpoint.
3. With exclusive access and independently authenticated gate and dependency
   bytes, use `control.py manifest` for a new private candidate. Compare the
   entire result (including parent, intent pin, file set, modes, lengths and
   SHA-256) independently before exporting `LAB_MANIFEST_PIN` and running
   `verify`. These require the complete parent index, not an empty or mixed
   index. Only a separately authorized human may then use `stage`; it adds
   just the literal changes and checks every staged blob. On any failure stop
   and reconcile the index; do not assume a failed stage changed nothing.

### Hook handoff and recovery

Keep the previously approved `core.hooksPath` **unchanged** throughout. Never
redirect, disable or bypass either hook. Under exclusive access, first verify
and save a private, restorable copy of the original pair, modes, control files,
index and ref checkpoint. Verify the replacement pair and all gate dependencies
independently before use. For `release/hooks` in the tree the reviewed files
replace the old ones there. For a separate installation, the old pair may stay
through `stage`; replace both with the exact approved executable bytes at that
same location before `index`. Use complete executable replacements, not edits
in place. No concurrent Git operation is safe during the switch. Check the
installed pair before invoking anything. The old pair is not a successor gate.

Require `control.py index` and both configured hooks. Each hook authenticates
the manifest pin and runs the staged, approved common and control modules in
isolated Python, not a worktree import. Both recheck the whole tree and index;
`commit-msg` also checks the actual Conventional Commit message. The installed
launchers and interpreter remain external trust roots. For a failed handoff,
freeze writes, verify the unchanged parent/refs and account for every byte;
restore the verified old pair, modes, files and index at their original paths
only if no intervening change would be lost. Recheck all bytes and refs. Hold
on ambiguity or any new commit; never reset history or reuse an approval.

For either mode, require signing enabled and an independently authorized human
signing step with both hooks active. A hook or setting is **not** a signature.
Before any further action the operator must verify the actual new signature and
approved signer, sole expected parent (none on first tree), exact signed tree,
identity, refs and destinations. The native tests use disposable repositories,
unsigned synthetic commits and a fixture-only verifier response; they verify
neither a live signer nor private remote state.

The Git allowlist and default archive exclusions are defense in depth, not a
packaging process. Keep prompt kits, transcripts, credentials, auth state,
policies, holdouts, data, weights, engines and caches outside Git and exports.
The scanner detects common patterns, not arbitrary secrets. Inspect the exact
bytes independently. Never package a working directory or the private store.

### Single root documentation transition

`README.md` remains protected except for this sequence. P is the fixed signed
base in `control.py`. A must be its sole-parent child modifying **only**
`release/OPERATIONS.md`, `release/control.py` and `release/test_control.py`.
B would be a separate successor of the independently accepted A, changing
only `README.md` from `OLD_README` to `NEW_README` (exact UTF-8 bytes, LF
including final LF, mode 0644). No other path, mode or byte may change in B.
Neither the exception nor a successful check grants either operation.

1. Before A, independently authenticate P, its tree and signer, both document
   entries, the reviewed replacement bytes and the exclusive author. Preserve
   P's verified `common.py` and `control.py` together outside the checkout.
   With the prospective A intent and fresh proof, run **that copy** for
   `manifest` and `verify` against the candidate, not its staged replacement.
   For example, with `G` the authenticated module directory and `R` the
   absolute repository root, use this form for each operation:

   ```sh
   python3.13 -IBS -c 'import sys; sys.path.insert(0, sys.argv.pop(1)); root = sys.argv.pop(1); import common, control; common.cli(lambda: control.main(root))' "$G" "$R" manifest
   ```

   Independently compare the entire manifest and pin it before `verify` and
   any staging. Reproduce `A_DELTA` as SHA-256 of `common.encode` of the three
   A entries in `A_PATHS` order, computing just the control module entry with
   its single embedded digest replaced by 64 ASCII zeroes. Use **unmodified**
   bytes for every actual manifest, stage, hook, tree and signature check.
   Both unchanged hooks authenticate and execute staged modules; their success
   is not evidence that P's original gate admitted A.
2. Require independent cross-family and separate release-control reviews,
   complete offline suites, dependency and sensitive-material clearance for
   each exact tree. Only after separate authorization and human integration
   of A, verify and checkpoint its actual signed commit, sole parent P, tree,
   exact control delta, identity and approved signer outside Git. The source
   digest does not identify a commit or substitute for that checkpoint.
3. Stop unless B is independently allocated and authorized to the same author.
   Bind its **new** intent and fresh authenticated proof (at most 120 seconds)
   to the exact checkpointed A commit and tree, never a lookalike. Recheck
   both signatures, all normal preconditions, the full manifest and both hooks.
   An intervening commit, reversal or replay is ineligible; hold rather than
   reset or renew an old approval. Ordinary successors retain the normal rules.

## Other evidence checks (no dispatch)

```sh
python3.13 -BEs release/routes.py --routes "$H/routes.json" --bindings "$L/checks.json" \
  --catalog "$CATALOG" --pin "$CATALOG_PIN" --bundle "$BUNDLE" --stage pre
```

Use only a current, independently authenticated operator catalog. It pins raw
`routes` and `bindings` bytes, the canonical `selection` digest and an active
`receipts` map of key to canonical proof digest. Canonical here means sorted
compact UTF-8 JSON (`common.encode`, no trailing LF). The untrusted bundle has
`selection` and `receipts` (key to proof). Selection binds kind, name, candidate,
release (nullable), exact artifact, attempt, previous attempt (nullable), variant,
classes, devices and source. The attempt digest covers the complete scoped
operation and applicable profile, boot, treatment and fencing context. Each
proof binds its key, selection digest, issuer, distinct reviewer, evidence and
review digests, explicit verdict, UTC issue time and expiry. Admit only externally
verified records for that exact context, including independent route, grant,
lease, signer and revocation checks. A self-authored pin is not authentication.
See `test_routes.py` for the synthetic wire shapes. New conditional prose or
changed bindings require human review before pinning; prose is never executed.

`pre` checks a task's **accepted** closure, a scoped candidate, a milestone's
inputs, or an action's prerequisites. `certify` additionally requires the exact
positive certification. Actions alone have `ready`, `execute` and `post` checks:
positive readiness, then separate explicit grant and retry reconciliation, then
actual attempt, post-receipts and verified result. Each stops at its own stage.
An upload receipt can qualify a different scope; an action cannot require its
own future receipt to start. Unselected capabilities grant nothing. The result
is an offline evidence match, never operational permission or a runtime contract.
