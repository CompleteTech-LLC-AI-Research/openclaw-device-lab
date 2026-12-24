# OpenClaw Device Lab

CompleteTech LLC · Innovation at Every Integration

Device Lab is an OpenClaw skill for planning, measuring and replaying bounded
local inference experiments. It includes a generated CPU workload and supports
operator-provisioned models through pinned manifests. The skill runs in
unprivileged Linux workers and keeps recommendations local.

## Install the skill

Download the source ZIP or tar archive from GitHub and extract it. You can
also use a local Git checkout. Start in the directory containing this README.
The [MIT license](LICENSE) covers the source in this repository. Model weights
and third-party runtimes are separate and have their own terms.

Copy the whole [device-lab skill directory](openclaw/skills/device-lab/) into
a trusted OpenClaw skills location. Read [SKILL.md](openclaw/skills/device-lab/SKILL.md)
for operation, authorization and recovery guidance. The
[model guide](openclaw/skills/device-lab/MODELS.md) covers GGUF next-token
inference, ONNX classifiers and portable integer classifiers. Model files,
runtimes and expected answers must be provisioned separately.

CPU is the default. CUDA and ROCm experiments require explicit authorization,
compatible provisioned runtimes and successful admission checks. Hardware
inventory and a plan do not establish accelerator readiness or performance.
The separate [host controls guide](openclaw/skills/device-lab/HOST.md) describes
the additional enrollment and authorization for machine-wide trials.

## Plan and measure a CPU baseline

You can try the CLI directly from the extracted source on Linux with Python
3.11 or later. Run as an unprivileged user. The example uses the generated
classifier and a private disposable directory. It plans one trial, measures a
baseline and verifies the evidence. It downloads nothing and stops before tuning.

**Using an installed skill from another directory?** Replace the `TUNE=...`
line **inside the block** with the absolute path to your trusted installation,
for example `TUNE="/opt/OpenClaw Skills/device-lab/scripts/tune.py"`.
Setting the variable before running the block has no effect.

```sh
(
  set -eu
  umask 077
  TUNE="$(pwd -P)/openclaw/skills/device-lab/scripts/tune.py"
  test -f "$TUNE"
  scratch=$(mktemp -d /tmp/device-lab.XXXXXXXX)
  cleanup_baseline() {
    if [ -f "$scratch/baseline.jsonl" ]; then
      unlink "$scratch/baseline.jsonl"
    fi
    rmdir "$scratch"
  }
  trap cleanup_baseline EXIT
  cd "$scratch"
  set -C
  python3 -IB "$TUNE" plan --trials 1 < /dev/null
  python3 -IB "$TUNE" baseline < /dev/null > baseline.jsonl
  python3 -IB "$TUNE" verify < baseline.jsonl
)
```

Inspect the verified result before reporting it. The scratch directory and
evidence are removed on exit. To retain evidence, use a private working
directory and follow the skill's guidance for retaining the stream and its tip.
For a real model, use the pinned manifest workflow in the model guide. Its
worker uses a clean environment, so provision a trusted isolated interpreter
and native libraries that remain discoverable without ambient library paths.

## Offline synthetic components

The following components are separate from the installed skill workflow.

- [Release controls](release/OPERATIONS.md) check review records, routing
  rules and staged Git content. A report is not a pass or permission to act.
- [Measurement](measurement/README.md) records events and receipts in a local
  journal, verifies the history and produces a sanitized summary.
- [Grading](grading/README.md) checks answers, mock actions and final states
  against synthetic tasks and records the results in that journal.

## Try the grading demo

Run all commands **from the repository root** of a private, writable copy,
one at a time. The synthetic demo and offline suites use Python
3.13.18 (standard library including SQLite) and a local POSIX filesystem with
directory `flock`, atomic rename and `fsync` for files and directories. No
project package installation is needed.

```sh
python3.13 -BEs -m grading.demo
```

The demo prints one JSON report comparing two scripted runs of the same tasks.
The direct run follows prescribed tool choices. The fresh run uses requests
in natural language and fails some checks by design. All timings are
simulated and have no benchmark value.

## Reproduce the tests

From the repository root, run the skill tests with Python. The tests use
synthetic workloads and mocked integrations. If your development environment
requires a local CI wrapper, prefix each test or demo command with it.

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_*.py' -v
```

For the original release, measurement and grading suites, use the setup below.

Put `python3.13` and Git (with `git hook run`) on `PATH`. Export `LAB_SCRATCH`
as the absolute path of a new, empty, owner-only directory (mode `0700`)
outside the project and any Git worktree. It must allow hook execution.
Check that `measurement/tests/.scratch/` does not already exist.

```sh
python3.13 -BEs -m unittest discover -s release -p 'test_*.py' -v
python3.13 -B -m unittest discover -s measurement/tests -t . -v
python3.13 -BEs -m unittest discover -s grading -t . -v
```

Release tests use disposable Git repositories and SQLite databases under
`LAB_SCRATCH`. Successful signature checks are simulated. Do not install
hooks, supply credentials or sign anything.

Measurement uses `measurement/tests/.scratch/`. Grading and the demo use
`grading/.fixture-*/`. Each suite and the demo remove their own fixtures.
Check for leftovers, then remove the empty `LAB_SCRATCH` directory you created.
