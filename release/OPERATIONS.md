# Offline operator checks

Run from the project root. `python3.13` may be an absolute executable path.
Use an owner-only local filesystem outside Git, not network storage. In these
commands `H` is the authenticated read-only handoff and `L` the private root.
Supply absolute paths and SHA-256 pins from a separate trusted checkpoint,
**not** a request, a candidate bundle or a hash supplied by its author. Check the
operator's current route, budget, role, release applicability and revocations
first. No command issues, signs, consumes or renews authority.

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
index. Record the outcomes after the checks. No inherited parent is supported.

Only after independent acceptance and a fresh identity/refs recheck may the
human integrator use `control.py stage` with the approved pins, signing enabled
and exclusive access. It refuses a mixed index, stages literal paths only and
checks the actual staged blobs. Keep hooks as reviewed source. In the human's
signing environment use `commit.gpgSign=true`, `-S`, and a one-command
`-c core.hooksPath=release/hooks` for the reviewed Conventional Commit. Do not
bypass hooks. A setting is not a signature: verify the resulting commit with
`git verify-commit` against the approved signer and compare the signed tree to
the manifest before any delivery. Recheck ownership, immutable private identity,
parent, refs and **every** effective destination at each delivery. Stop on drift.

The Git allowlist and default archive exclusions are defense in depth, not a
packaging process. Keep prompt kits, transcripts, credentials, auth state,
policies, holdouts, data, weights, engines and caches outside Git and exports.
The scanner detects common patterns, not arbitrary secrets. Inspect the exact
bytes independently. Never package a working directory or the private store.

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
