# OpenClaw Device Lab

CompleteTech LLC · Innovation at Every Integration

This branch covers only the offline, synthetic part of the lab. It does not
run OpenClaw, call a model, control a device or publish results.

- [Release controls](release/OPERATIONS.md) check review records, routing
  rules and staged Git content. A report is not a pass or permission to act.
- [Measurement](measurement/README.md) records events and receipts in a local
  journal, verifies the history and produces a sanitized summary.
- [Grading](grading/README.md) checks answers, mock actions and final states
  against synthetic tasks and records the results in that journal.

## Try the demo

Run all commands **from the repository root** of a private, writable copy,
one at a time. On Lighthouse, use `ct-ci run --` as shown. You need Python
3.13.18 (standard library including SQLite) and a local POSIX filesystem with
directory `flock`, atomic rename and `fsync` for files and directories. No
project package installation is needed.

```sh
ct-ci run -- python3.13 -BEs -m grading.demo
```

The demo prints one JSON report comparing two scripted runs of the same tasks.
The direct run follows prescribed tool choices. The fresh run uses requests
in natural language and fails some checks by design. All timings are
simulated and have no benchmark value.

## Reproduce the tests

Put `python3.13` and Git (with `git hook run`) on `PATH`. Export `LAB_SCRATCH`
as the absolute path of a new, empty, owner-only directory (mode `0700`)
outside the project and any Git worktree. It must allow hook execution.
Check that `measurement/tests/.scratch/` does not already exist.

```sh
ct-ci run -- python3.13 -BEs -m unittest discover -s release -p 'test_*.py' -v
ct-ci run -- python3.13 -B -m unittest discover -s measurement/tests -t . -v
ct-ci run -- python3.13 -BEs -m unittest discover -s grading -t . -v
```

Release tests use disposable Git repositories and SQLite databases under
`LAB_SCRATCH`. Successful signature checks are simulated. Do not install
hooks, supply credentials or sign anything.

Measurement uses `measurement/tests/.scratch/`. Grading and the demo use
`grading/.fixture-*/`. Each suite and the demo remove their own fixtures.
Check for leftovers, then remove the empty `LAB_SCRATCH` directory you created.
