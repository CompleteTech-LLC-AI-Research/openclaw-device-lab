---
name: device-lab
description: Measure a small synthetic text classifier on a local Linux CPU, inspect what costs time, and optionally compare one exact retrieval strategy without changing settings.
---

# Device Lab: one CPU inference experiment

Use this for a quick, offline tuning demonstration. Copy **just this directory** anywhere. No install, network, weights, LLM, device access or configuration is needed. Use stock Linux Python 3.11+ in isolated, no-bytecode mode.

## Quickstart

Set `BENCH` to the absolute path of the installed `scripts/bench.py`. Run from any directory. In a private working directory, choose a fresh filename for the baseline:

```sh
python3 -I -B "$BENCH" --help
python3 -I -B "$BENCH" baseline > scan.json
```

**Stopping here is a complete baseline-only experiment.** Nothing was tuned. To see the bottleneck without editing the sealed line:

```sh
python3 -I -B -c 'import json,sys; r=json.load(sys.stdin)["record"]; print(r["grading"]); print(r["after"]["result"]["phases_ns"], r["after"]["result"]["signal"])' < scan.json
```

Choose **zero or one** treatment from that evidence. When query work is a substantial part of occupied time:

- If the scan repeatedly splits the same documents and many documents match, try **cached**. It splits each document once but still visits every document. Avoid it if storing token sets or the one-time build is too expensive.
- If `nonzero_matches` is a small fraction of `possible_pairs` and the full scan examines many nonmatches, try **index**. It visits postings for query terms instead. Dense matches or a short run may not repay its build cost.
- If preparation, validation or grading dominates, resources are tight, quality is imperfect, or you do not need an optimization, **stop**. There is no prescribed winner or automatic second trial.

For example, **only if you chose cached**:

```sh
python3 -I -B "$BENCH" compare --candidate cached < scan.json
```

For an index trial use `index` **instead of** `cached` in that command. The CLI writes one bounded JSON line to stdout, no files; redirection is yours. Do not reformat the baseline. Delete your redirected file when finished. Bad inputs/options exit nonzero with a short error on stderr and no benchmark result.

## How to read the result

The model ranks 160 generated labeled documents by binary token overlap; the first three positive matches vote for the class. Equal scores break by ascending document ID, equal votes by ascending class. An independent enumerating oracle checks **ordered IDs and class** on 48 fixed-seed queries: 40 positives (including 8 ties), 8 no-matches. All cases cost time; only correct positives earn work. No raw text or host IDs are exported.

`record.grading` reports quality counts, inference p50/p95 (nearest rank), peak traced Python bytes (not RSS), and exact `[numerator, denominator]` verified positives per occupied minute. Occupied wall time includes input/reopen checks, shared data and oracle preparation, control probes, build, all predictions, hashing, grading and restoration. Final wire projection and human/model choice are outside that span. Selection overhead and independent confirmation are unknown, not zero.

One locally timed pass is exploratory. The ±5% time sensitivity (at least two clock ticks) is an **estimate**, not a confidence interval or an estimate of run-to-run variance. `exploratory_keep` requires all cases correct, limits met and candidate lower rate strictly above scan upper rate. `keep_scan` means tie, no gain or overlap; `reject_candidate` means failed quality or resource criteria. None persists a change. The original scan object is restored and read back on regular, tie and no-match queries; this is not physical recovery.

Each invocation has a 12-second watchdog, an 8-second occupied cap, a 750-ms per-query cap and an 8-MiB traced allocation cap. Use the same install and declared interpreter context for both commands. Exact bytes, build, workload, oracle, plans, limits and grade are checked before candidate work. A SHA-256 seal detects changes; it **does not authenticate** who produced plausible timings or establish host identity. Use your own baseline. These outputs never grant authority, establish a confirmed frontier or justify claims about other workloads.
