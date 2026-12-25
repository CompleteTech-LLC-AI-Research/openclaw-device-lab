# Experiment evidence · P15

Python 3.13 standard library, local POSIX filesystem. `measurement` records **claims and
receipts**, not commands. It does not issue authority, authenticate a signer, run a
workload, allocate administrative IDs, change a target or publish data. No active
release, verifier, keys, real evidence or production paths are included. Use the
approved route edges, never a plan ID or wave number, for administrative eligibility
(the P44 depth advisory is 21, not 22).

## API and boundaries

Import from the directory containing `measurement/`. The trusted host provisions an
existing, private, nonsymlink base **outside source control and export trees**, on a
local filesystem supporting directory `flock`, atomic rename and file/directory
`fsync`. It controls the path and excludes unrelated writers, mount changes and
renames. Realm is exactly `fixture` or `live`; no automatic fallback or migration.

```python
from measurement import Journal

j = Journal.create(private_base, 'fixture')  # once, exclusive initialization
# Subsequently: j = Journal(private_base, 'fixture')
proof = j.put_raw(private_bytes)             # sha256 of exact bytes
head = j.append(before_event)                # persist before any external change
# Link the next event for this attempt with cause=head. Append each receipt in turn.
assert j.verify(expected_tip=head) == head  # pin here is illustrative, not a signature
sanitized_bytes = j.project()                # no approved points by default
```

`measurement/tests/support.py` constructs complete synthetic events. `append` returns
a **record digest**, not an event ID. An exact retry returns the old digest, not
necessarily today's head. An ID conflict or an invalid transition raises `Invalid`
before prepare. `records()` returns the decoded **private** journal for inspection;
it verifies the chain, not raw availability. Never export it. `verify()` also checks
all referenced private bytes. `project()` returns canonical JSON plus LF; no export
file, side history, cache or network access. A received export is not permission to
release it. Serialization is deterministic; creation assigns a fresh journal nonce,
so two independent histories should *not* have identical private chain hashes.

## Wire contract

`schema.py` is the executable closed schema (`COMMON`, `PAYLOADS`, `validate`),
`replay.py` enforces cross-event constraints. Version `lab/experiment/1.0.0`.
`SCHEMA_DIGEST` commits to the wire grammar, patterns and event size limit; pin the
reviewed implementation separately for transition semantics. Unsupported schema,
digest, field, unit, enum, missing key, implicit coercion or invalid clock fails
closed. Optional values use explicit JSON `null` (not zero). Events are at most
65,536 canonical bytes. Sorted keys, ASCII JSON escapes, compact separators,
integers only, no duplicate keys or noncanonical stored encodings. Numbers on input
are signed/unsigned 64-bit as specified; booleans are not integers. SHA-256 references
are lowercase 64-hex. Opaque private IDs are not paths.

Every event has `schema`, `event_id`, `measurement_id`, `producer`, `cause`, `utc`,
`clock_id`, `monotonic_ns`, `kind`, `data`. `cause` is the last record digest of this
attempt (null only at `before`); interleaving does not break the separate global
predecessor chain. Use a unique clock domain per monotonic epoch, not just a host
name. UTC requires a valid `...T...Z` instant with optional microseconds. Attempt
nanoseconds are `after - before` on one monotonic clock only. UTC adjustments never
affect elapsed time. Cross-epoch interruption has unknown elapsed time, not zero.

| Kind | Meaning / additional constraints |
|---|---|
| `before` | Permanent attempt context: request, logical session, transaction, plan and revision, registry, lane, controller ID and digest, group, seeds, input hashes, environment digest, model route and revision, requested treatment and resource budget. Independent `build_id` hashes the candidate **without** final evidence. `release_id` is the distinct final manifest hash or null for qualification. Never backfill a release into old bytes. |
| `decision`, `next_decision` | Same type: `{choice, reason, inputs}` with digest lineage. The event ID identifies the decision. Initial choices: measure once, abstain or report. Dispositions: hold, stop, reject, next candidate or retain where allowed. None is a grant. |
| `authority`, `lease` | Recorded grant/denial/missing and private proof; then, only for recorded grants, lease ID, target, boot, increasing target fence and proof. |
| `snapshot`, `action` | Durable entry object and recovery-armed receipt, then a distinct job ID, binding and resolved treatment. The action producer must differ from the authority producer. Record dispatch intent before external work. No retry of physical activity is implied. |
| `after` | Outcome, origin, reason, basis, optional result. Preserve actual observed treatment and readback separately from requested and resolved. `reported` is for external/source/estimated information, not local execution. |
| `restoration`, `recovery` | Match the actual entry object, not a repeated control. A mismatch/unknown quarantines. A separate independent clearance and proof can record recovery to **abort only**. |
| `grade` | Rubric digest, verdict, verified-positive and negative-failure counts, uncertainty (samples, method, relative ppm) and private proof. Missing facts remain null. |
| `confirmation` | Explicit status, current grade record digest, separate long-run evidence and proof. The confirmer must differ from controller, actor and grader. A claim alone is not admission. |
| `correction` | Reason, `supersedes` = current grade **record** digest, full replacement grade. Old bytes survive. Revoke the old projection's confirmation and next decision; require new ones. Corrections can be chained, not forked. For incorrect immutable context, revoke and start a fresh attempt. |
| `revoke` | Reason and proof; sticky invalidation of the attempt and any use of that grant proof. No un-revoke via regrading. |

A `revoke` blocks the attempt immediately. A later `authority` records evidence,
not reinstatement. As soon as both records exist, in either order, the non-null
authority proof is revoked across this journal: earlier points using it leave the
frontier and future leases using it are blocked. Missing proofs do not match.
Replay enforces the same checks as append; a stored action by its own authority
producer fails verification without rewriting history.

Local dispatch uses `dry_run` only in fixture and `measured_here` only in live.
Other origins: `estimated` (assumptions basis, never observed settings),
`source_verified` (source basis), `measured_elsewhere` (external evidence basis),
`unknown` (reason, no numbers). A denial or no-run has no action, result, grade or
execution duration. A recorded administrative interval is not occupied time.
Failed and interrupted work can preserve known costs without becoming a success.

Resources distinguish engine, occupied and operator nanoseconds. Occupied includes
preparation, validation, failures, negative controls and cleanup. Other units: peak
bytes, microjoules with domain, millidegrees Celsius, integer tokens. A derived
verified-units/minute ratio is `[numerator, denominator]`, reduced exactly from
`60_000_000_000 * verified_positive / occupied_ns`; lineage is the current grade and
result. It does not imply correctness or confirmation. No short-run comparison,
optimizer or automatic promotion is performed here.

## Recovery and storage

Each realm has one private `events.jsonl`, separate `tip.json`, and `raw/<sha256>`
objects. Directories are 0700 and files 0600 subject to umask. Raw objects are
content-addressed, never supplied paths: store proofs, entry, armed receipt, binding,
basis, readbacks, clearance and long-run evidence **before** referencing them.
Build, registry, plan, model, controller, input, environment and rubric digests are
external commitments the independent verifier must resolve. Do not put credentials,
prompts or sensitive identifiers into exported data or source control.

A raw object can be visible after rename even if the directory sync failed.
Retry `put_raw` with identical bytes before referencing it. For an existing object,
the journal verifies the bytes and syncs the raw directory again under lock;
a sync failure propagates without acknowledging or replacing the object.

Before preparing a new record with raw references, `append` independently checks
all referenced bytes and syncs `raw/` under lock. If that sync fails, the error
propagates without changing the tip or log, even if the caller skipped the
`put_raw` retry.

1. Take the exclusive nonblocking directory lock. Verify the committed prefix,
   canonical bytes, schema, realm, journal nonce, sequence, predecessor, payload and
   whole-record digests and causal transitions. `BlockingIOError` means busy.
2. Atomically replace the checksummed tip with the prior committed head plus **one**
   prepared record. Sync the scratch file before rename and directory after. `.next`
   is disposable under lock, never a history or evidence of a commit.
3. Append the canonical line with `O_APPEND`, handling short writes, and sync it.
   Atomically commit the new sequence, size and digest with no pending record.
4. After an uncertain acknowledgement, reopen and verify. On `Interrupted`, call
   `recover()` to complete only an exact prefix of that prepared line (including
   empty or complete). Sync and advance the tip once. Check the event ID/receipt
   before retrying **the recording only**. Recovery never truncates, adopts an
   unknown tail, replays work, or infers an outcome from an action. On corruption,
   missing tip, unsafe storage or unresolved I/O failure, stop and preserve evidence
   for independent reconciliation. Never initialize over it.

A pre-lease rejection closes through `after` and a disposition. After a lease and
before a snapshot, mutation is prohibited. Require independent `unchanged` proof
with null readback, else quarantine. With a snapshot, record `match` against entry
or quarantine. Missing reconciliation blocks another lease for the same target or
group. A grade correction removes the prior disposition and blocks conflicting leases
until a new disposition is recorded. Only after reconciliation can a new candidate
use a fresh measurement, job, lease and higher fence. The journal checks
**reported** state. The external controller must independently verify signatures,
lease enforcement, restoration, receipts and fences before acting.

The local tip detects log-only rewriting and truncation. A party controlling both
files can roll both back; compare `verify(expected_tip=...)` with a separately
protected, authenticated **current** checkpoint. Checksums are not signatures.
Full replay is intentional (linear scan plus validation per call; suitable for
bounded lab histories, not a throughput or power-loss guarantee).

## Sanitized view and confirmed frontier

`lab/experiment-export/1.0.0` contains only realm, first-intent-ordered summary rows
and frontier ordinals. Only closed enums, flags, counts, durations and ratios are
mapped. No arbitrary strings, UTC, IDs, digests, paths, messages or raw bytes. Records
with missing raw evidence are marked and excluded; corrupt bytes stop rendering.

`Review` is an immutable **trusted host input**, never a model/tool field. It must
come from an independent verifier that checks current scope, signatures, grant,
lease, restoration, raw proof semantics, uncertainty and long-run confirmation.
Its `tip`, active release/build, registry and plan revision must match. `confirmations`
is the allowlist of verified confirmation **record digests**; `revoked` denies
record, proof and context commitments. Supply a fresh snapshot on each read; no
snapshot means no confirmed frontier. This library cannot establish the freshness
or truth of a caller's trust inputs on its own.

Only closed, retained, unrevoked live local completions with a recorded grant,
matching requested/resolved/observed treatment, readback, restoration, complete
required clocks, budget compliance, passing grade, positive count, zero negative
failures, uncertainty and current long-run confirmation can enter. Fixture, report,
pre-release, missing, failed, quarantined and merely claimed points cannot. Within
each comparable scope/lane/group/controller build/environment/model/input/seed/
budget/rubric cohort, maximize exact verified rate and minimize peak bytes; equal
points tie. A frontier is a projection, never permission to act.

## Reproduce offline

Run the suite serially from the repository root.

```sh
python3.13 -B -m unittest discover -s measurement/tests -t . -v
```

Tests create only synthetic data in `measurement/tests/.scratch/` and remove it on
cleanup. The live-format positive control uses synthetic bytes and a mock trust
snapshot, not a real grant, observation or confirmation. Foreground `-I -B` children
exercise cold rebuilds and abrupt process exits. Fault injection tests filesystem
protocol behavior, not real storage power loss, controller restart or device safety.

## Offline inference comparison

`measurement.inference.verify(packet, *, pins=None)` returns a verdict; malformed input
raises `measurement.Invalid`. The CLI reads **one UTF-8 JSON packet on stdin** and writes
one JSON line: exit 0 for a decision (including `hold`), 2 for an input/usage error.
No extra fields, duplicate keys, floats or packets larger than 512 KiB. From the source
root, this reproducible **dry-run fixture only** needs no installation or worker:

```sh
python3.13 -BEs -c 'import json; from measurement.tests.test_inference import fixture; print(json.dumps(fixture()))' | python3.13 -BEs -m measurement.inference
```

Expected: `prefer_candidate`, `fixture_only`, no action or confirmation. The first
command prints the entire example input. Its times and known answers are invented.

**Wire format** (`lab/inference-pair/1.0.0`): `realm` is `fixture` or `live`; `_sha256`
values are lowercase SHA-256. Object links use `measurement.digest` (canonical JSON,
no LF); external capture links name immutable private evidence, not paths to open.

- `contract` seals common experiment context (release/build, plan/lane, controller
  and group), workload, model revision, rubric, seed, units, ordered input and expected
  answer commitments, positive/negative case kinds and latency/occupancy/memory/batch
  limits. This adapter uses exact answer commitments, not a caller's quality score.
- `capability` binds the machine, environment, contract and origin. Each unique
  `(backend,batch)` profile names the target, runtime, immutable probe capture and
  answer readback for the contract's **first positive case**. A matching readback is
  required at that exact setting. The adapter understands CPU, CUDA, ROCm, Metal and
  Vulkan identifiers; none is support by name. If the requested profile is unknown,
  missing or incompatible, only an independently evidenced CPU profile at the same
  batch can substitute. The candidate must actually have used the selected profile.
- `baseline` and `candidate.run` bind the same contract and complete capability snapshot.
  `candidate` also seals the original baseline and names the requested backend and batch.
  Each completed result names a distinct capture and observed profile. Its serial samples
  must cover *all* inputs in order. Negative controls consume time but earn no useful units.
  Denial/no-run is `unknown` with a null result, never zero cost. Incomplete runs cannot win.
- The verifier regrades both arms, enforces worst-case latency, occupied time and peak
  bytes, and uses the exact grading rate: verified positive units per **occupied** minute.
  `time_error_ns` is a nonnegative absolute bound on each reported latency and total
  occupancy. A candidate's lower rate must beat the baseline's upper rate. A wrong answer
  or failed limit rejects the candidate; a tie, loss or unresolved gain keeps the incumbent.

**Trust and scope:** fixture comparisons are always simulations. A live-format local
completion (`measured_here`) or imported report (`measured_elsewhere`) needs a fresh,
independently authenticated host `MeasurementPins(origin, baseline_sha256, pair_sha256)`.
The host seals the incumbent *before* the candidate, verifies the private capture and
oracle semantics, device/adapter identity, scope, origin and revocation, then pins the
exact pair. Computing pins from an incoming packet does **not** verify provenance. The
CLI accepts no trust file or embedded approvals: absent independent pins, live claims
are held. Estimates, source checks and unknowns are not benchmarks. No verdict confirms
a frontier point, proves restoration, grants a lease, runs a worker or changes a journal.
