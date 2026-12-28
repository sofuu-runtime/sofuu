# Testing

Choose checks based on the changed behavior and the interfaces it affects. A
focused run is fast feedback, not a substitute for affected integration tests
or a claim that the full suite or a release passed. The maintainer remains
responsible for choosing the relevant tests; no automatic file mapping can
infer every dependency.

## Focused Rust Tests

```sh
make test-area AREA=kaze
make test-area AREA=memory
make test-rust-filter FILTER=domains::kaze::parser::
```

The explicit area names and Rust name filters are:

| Area | `sofuu-core` library filter |
| --- | --- |
| `kaze` | `domains::kaze::` |
| `robotics` | `domains::robotics::` |
| `memory` | `domains::memory::` |
| `inference` | `domains::infer::` |
| `compiler` | `compiler::` |
| `mcp` | `mcp::` |
| `policy` | `rt::policy::` |
| `sandbox` | `rt::sandbox::` |
| `runtime` | `rt::` |
| `diagnostics` | `rt::diag_contract::` |
| `rlm` | `rlm::` |

> **Opt-in / frozen feature isolation (`2026-12-27`):** Default `./sofuu` and
> `default-members` (`sofuu-alloc`, `sofuu-core`, `sofuu-ffi`, `sofuu-capi`)
> exclude standalone companions (`sofuu-web`, `sofuu-emu`) and off-by-default
> features (`infer` / `infer-tests`, `robotics`, `web-legacy`, `pqc-lan`).
> Test subsystems in isolation with:
> - `cargo test -p sofuu-web` / `cargo test -p sofuu-emu`
> - `cargo test -p sofuu-core --features robotics --lib domains::robotics`
> - `cargo check -p sofuu-core --bins --features infer,robotics,web-legacy`
> - Custom inference (`domains/infer/`) remains **frozen since `2026-12-06`** —
>   run only intentionally with `--features infer-tests` and `SOFUU_RUN_FROZEN_INFER=1`.

These use the existing offline preflight Rust gate and its scripted-model
exclusions. They compile the `sofuu-core` library test binary and execute only
matching test names; `runtime` is intentionally broad. Cargo can still compile
shared dependencies. The output includes the selected filter, passed, failed,
ignored and filtered counts. No passing tests, an unknown area, or a missing
filter is not a successful check. A skipped scripted-model test is a reported
coverage gap, not a pass. Direct Cargo filters are also available when an even
narrower or different crate test is needed; use `SOFUU_ALLOW_LOOPBACK=1` for
tests that require the local transport policy. `SOFUU_RUST_FILTER` is accepted
only for an explicit `preflight.sh rust` run, preventing an inherited filter
from silently narrowing a full or multi-section preflight.

Names do not follow dependencies automatically. For example, a Kaze change
affecting standalone compilation also requires `AREA=compiler`, and possibly
`script_cmd` tests (`make test-rust-filter FILTER=script_cmd::`). A memory
change touching its JS binding, WAL, C ABI, or agent consumer needs those
additional tests. Shared runtime, FFI, protocol and security changes can need
several areas or the complete suite. Add a regression test for the actual bug.

## Integration And Contracts

```sh
./sofuu test self-tests --strict
./sofuu lint --strict
python3 scripts/bench/whole_system_lifecycle_gate.py --bin ./sofuu --strict
make test-contract-case CASE=T1.1
SOFUU_BIN=/path/to/candidate make real-mcp-check
SOFUU_BIN=/path/to/candidate make real-memory-check
SOFUU_BIN=/path/to/candidate make real-kaze-fail-closed-check
```

`sofuu test` executes isolated `*.test.{js,ts,kaze}` / `*.spec.*` files via
per-file `sofuu __test-worker` processes (`scripts/run-self-tests.sh` runs
`self-tests/`). `sofuu lint` runs static parse/import/policy/budget/secret
checks (`--policy`, `--brain`, `--strict`, `--json`; note that ESM relative
import parse probes currently hit an open `<sofuu-parse:...>` bug tracked in
[REMAINING-MISSING-AND-BUGS.md](REMAINING-MISSING-AND-BUGS.md)).

Contract case IDs are exact IDs from `scripts/contract/cases.tsv`; an unknown
ID fails instead of running zero cases. A case exercises its declared real or
pure resources, and a missing prerequisite is a coverage gap. Use an explicitly
built `SOFUU_BIN` where the selected check supports it; some contract commands
name `./sofuu` directly, so check the row to establish the artifact tested.
Individual `real-*` targets and the local JS corpus are additional options in
the Makefile. `tests/` is mostly Git-ignored: its local runner and coverage are
not guaranteed in a clean checkout, and individual test provenance must be
checked before relying on its result.

The local agent corpus is registered in `tests/run_js_tests.sh`; the runner
takes a name filter, not a path. `scripts/check-js-test-registry.py` (run by
the preflight that `make test` invokes) fails on an unregistered local test,
and a filter that matches nothing exits 1 instead of reporting success over
zero cases. Agent-platform gates also include `make panic-ratchet` (the
recorded `unwrap`/`expect` baseline), `make contract-docs-check` (generated
contract docs and error catalogue) and `make agent-overhead-check` (real-GGUF
per-step and prompt-token budgets). A missing local model is reported as
BLOCKED, never as a pass.

For driver edits run `make bc-check` and the relevant driver/consumer tests.
For domain-boundary edits run `bash scripts/preflight.sh isolation`. For Kaze
surface changes consider `make kaze-drift-check`; a missing local prototype is
not proof of compatibility. For the C ABI, platform bindings, inference or
hardware, run the corresponding crate, platform or real-resource checks and
record unavailable environments explicitly.

After changing the selection or result-reporting logic itself, run
`python3 scripts/test-focused-runner.py`. It exercises the real Rust and
contract runners, so it needs an executable `./sofuu` and an offline Cargo
build environment; it does not substitute model or tool backends.

## Unified Gate (All Tiers)

`scripts/sofuu_gate.py` is the single authoritative gate over the existing
scripts. Every check ends in exactly one status — `PASS`, `FAIL`, or
`BLOCKED` with a named reason (never `SKIP`) — and one JSON receipt is
written to `docs/plans/receipts/gate-<tier>-<UTC>.json` (override `--out`),
with full per-check logs under `target/gate-logs/`. Runs use an isolated
temp root (HOME/TMPDIR/XDG for runtime checks) and tear down their process
groups in `finally`.

```sh
make gate-fast                       # Tier 0: static, caps, sync, drift, docs (~90–110 s)
make gate                            # Tier 0 + Tier 1 suites + Tier 2 invariants
make gate TIER=1                     # one tier: TIER=0|1|2|3 or a comma list
make gate-full                       # + Tier 3 heavy suites (lifecycle, stability, …)
make gate GATE_ARGS="--strict"       # FAIL -> exit 1; BLOCKED -> exit 2 (--require-no-blocked)
python3 scripts/sofuu_gate.py --tier 0 --list
python3 scripts/sofuu_gate.py --tier 1 --only t1-core-bin,t1-dx-cli-e2e
```

Tier 2 (`scripts/gate_tier2_runtime.py`) drives the shipped binary through
real OS surfaces (`run`, `serve`, `chat` pty, `agent run` + stdio MCP, `mcp`,
`ui emu --headless`, `daemon run`, `compile`, `sofuu dev`) in an isolated
HOME/TMPDIR and enforces the six runtime invariants:

- **I1** zero invisible background execution — every live child must appear
  in `sofuu runtime status --json`
- **I2** zero unnecessary/orphan processes — none before demand, none alive
  > 2 s after exit / SIGTERM / SIGKILL
- **I3** idle CPU ≤ 0.5 % over the 10 s quiet window
- **I4** flat leak slope (RSS ≤ 64 KiB/100 ops with a 4 MiB noise floor for
  allocator steps), `fd_delta == 0`, zero temp leftovers
- **I5** zero exit-0-on-fault / hang / missing structured diagnostic across
  targeted fault variants (`SOFUU_FAULT_INJECT`, corrupt brain, bad flags)
- **I6** envelope regression vs `scripts/gate-baseline.json` (> +15 % on
  stable metrics, hard 50 ms cap on `qtsq_flush_p99_ms`)

```sh
python3 scripts/gate_tier2_runtime.py --binary ./sofuu
python3 scripts/gate_tier2_runtime.py --only run,serve,compile
python3 scripts/gate_tier2_runtime.py --update-baseline   # refresh scripts/gate-baseline.json
```

The baseline holds `cold_start_ms`, `idle_rss_kb`, `peak_rss_kb`,
`cpu_ms_per_op`, and `qtsq_flush_p99_ms` with its caps documented in the
file. Tier 1's `t1-boundary-matrix` and model-dependent contract rows report
`BLOCKED` (named prerequisites) rather than passing; they are coverage gaps,
not passes. Exit codes: `0` no `FAIL` (BLOCKED tolerated), `1` any `FAIL`,
`2` `BLOCKED` under `--require-no-blocked`/`--strict`. Tier 3 chains the
heavy suites (`whole_system_lifecycle_gate`, `real_world_gates`,
`allocator_retention`, `stability_gates`, `endurance_1000`, `sdk_verify`,
`ui-gates`, ASan/fuzz, cross-OS CI runner scan).

## Full Gates

`make test-rust`, `make test`, and `bash scripts/preflight.sh` retain their
existing broader scope. CI remains broad. Before release, run the full
preflight, contract suite, distribution verification, size and relevant
platform/device gates on the actual candidate. See `RULES.md` and
`contract/CAPABILITY-REGISTER.md` for evidence requirements.

Preflight exits 0 on success, 1 on failure, and 2 when blocked. Its optional
`ALLOW_BLOCKED=1` only permits an explicitly incomplete run and never closes
the gap; contract checks have their own stricter blocked handling. Report
which commands, artifacts and resources were used, along with failures,
blocked tests and checks not run. Use only models already present locally;
never download weights or substitute non-robotics backend results.
