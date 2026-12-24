# CompleteTech LLC · Reversible Linux experiments

**Innovation at Every Integration**

Start with [the ordinary skill](SKILL.md). It can compare CPU, GPU, model and process settings without a system service. Use this optional lane only on a separately enrolled, dedicated Linux machine with a tested recovery path and a specific operator request for machine-wide changes. Never run the skill as root. Keep a host already governed by another controller on its existing recovery and authorization path.

## What gets measured

| Axis | Kernel setting | Allowed range |
| --- | --- | --- |
| `vm_swappiness` | `/proc/sys/vm/swappiness` | Integer from 0 to 200 |
| `sched_autogroup_enabled` | `/proc/sys/kernel/sched_autogroup_enabled` | 0 or 1 |

Only the enrolled subset is available. A controller can permit up to 16 distinct values per setting. Each axis starts at the observed value. A missing kernel interface is unavailable. An explicitly named unavailable axis, no permitted alternative, a changed starting value or an absent controller stops the request. Without an axis filter the service offers its available subset alongside the engine and process axes. A higher score never leaves a setting applied. Restoring a value cannot undo side effects such as page eviction. Evaluate cold caches, differences in memory pressure and external load before accepting a comparison.

## Operator workflow

1. Inspect the request and the ordinary baseline first. The following preview checks arguments without opening a socket. `host.state=pending_lease` means the enrolled values remain unknown. Substitute the absolute installed path for `TUNE`. For a pinned workload, follow [the model guide](MODELS.md) and use the same manifest and pin in the preview and run.
2. When a live comparison is authorized, examine the initial plan line for the actual `host.axes`, `plan.base` and `plan.space`. Keep the JSONL and its last SHA-256 separately in private storage. A command-line option cannot grant access.
3. Check `verified_transactions`, `coverage`, per-arm results and trial decisions during replay. For a partial record or an unexpected stop keep the hold.

```sh
umask 077
set -C
python3 -IB "$TUNE" plan --host-controls --axes vm_swappiness --trials 1 --seconds 60
# Only on the separately authorized host
python3 -IB "$TUNE" run --host-controls --axes vm_swappiness --trials 1 --seconds 60 > host.jsonl
python3 -IB "$TUNE" verify < host.jsonl
```

Each measured arm, including the control, acquires a transaction. The service checks peer and policy, records the original values durably, arms recovery, applies the exact values and reads them back. The model worker receives only its own inference and process options. At least three seconds of the arm budget are reserved for shutdown and restoration. The measured arm time includes transaction overhead. No second trial may start until all original values have been read back. Each `host_restore` line records the two sets of settings and a unique transaction digest. Replay checks order, uniqueness, applied values and restoration against the plan. A retained external tip is necessary to detect a fully replaced transcript.

## Deployment boundary for the host administrator

These are enrollment prerequisites for the trusted administrator. They are outside the agent workflow. The supplied policy template is deliberately invalid. This repository does not enroll a machine or enable a service.

1. Use a single systemd instance with no competing writers, a local durable filesystem, a dedicated non-root account and exclusive group `openclaw-device-lab`. Only that account may submit controls. Run only trusted model libraries under this UID. A UID is the authorization boundary for all its processes. For untrusted workloads, isolate the submitter from them or leave this lane off.
2. Review and pin a release. Independently place **only** the five files below from that release in `/opt/openclaw-device-lab/controller/`. Use regular root-owned files and root-owned directories without group or world write permission. The service must never import an agent-writable copy, checkout or plugin. Keep the unit, interpreter and operating system trusted. Check the release digest using the installed helper before creating the policy.

```text
host_authority.py
host_bridge.py
host_controls.py
host_service.py
host_supervisor.py
```

```sh
/usr/bin/python3 -IBS -c 'import sys; sys.path.insert(0, "/opt/openclaw-device-lab/controller"); import host_authority; print(host_authority.release_digest())'
```

3. Create `/etc/openclaw-device-lab/host-policy.json` privately from [the template](host-policy.template.json). Use a protected parent directory, root ownership and mode 0600. Pin the SHA-256 of the lowercase 32-character machine ID without a newline, the current kernel boot UUID, the numeric non-root peer UID, the five-file release digest, an absolute expiry in Unix seconds and an exact nonempty list of approved integer settings per allowed axis. Remove unsupported axes. Keep this file and all machine identifiers outside Git. After expiry only restoration and recovery remain eligible. Each boot needs fresh enrollment. Never replace an enrollment while a transaction is pending.
4. Review [the service unit](device-lab-controls.service) on the target. The controller needs Linux procfs and isolated system Python 3.11+ at the configured path. Enforce one instance, watchdog notification only from the parent, whole-group termination, hard final kill, automatic restart and the unit's path restrictions. Check the exact kernel interfaces are writable under that confinement. Leave the lane disabled if these guarantees cannot be verified. The [systemd service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html) and [process termination](https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html) manuals describe the manager behavior. The worker termination deadline is supervised in userspace. A stalled parent depends on the manager watchdog and restart, which can take longer.
5. Verify the transient directory `/run/openclaw-device-lab` is root-owned at 0711, its service socket `controls.sock` is root-owned at 0660 with the dedicated group, and the private state directory `/var/lib/openclaw-device-lab` is root-owned at 0700. The journal and lock must each be regular, unshared files at 0600. Require a supervised interruption and recovery drill on an isolated test host before authorizing production work. The offline socketpair tests use synthetic control files and cannot certify a live host.

## Recovery and refusal

The parent first fences previous service workers and checks for a pending journal. Recovery checks the content checksum, enrollment and permitted target values before restoring the recorded original values. A stale or corrupt journal, a changed policy or release, an unknown third value, unverifiable readback, or a failed recovery requires administrator investigation. Preserve the evidence and stop. Do not delete the transaction file, bypass the lock, force a write, relax the policy or retry a campaign. A manager restart limit or stopped service may require local intervention.

For a normal interrupt the client attempts to finish the active arm. A disconnected client leaves restoration to the service. The parent withholds the final success reply until it has ended the lease, fenced the privileged worker and checked the journal. A missing reply leaves no usable outcome. The controller never installs a winner, edits the boot configuration, flashes firmware or accepts a path, script, command or execution policy from the agent.

[Built by CompleteTech LLC · Innovation at Every Integration](https://www.complete.tech)
