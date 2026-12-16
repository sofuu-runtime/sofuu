#!/usr/bin/env bash
# Run one explicit Rust library area. Cross-area and integration checks are
# selected separately, according to the change's actual dependencies.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() {
    echo "usage: bash scripts/test-area.sh {kaze|robotics|memory|inference|compiler|mcp|policy|sandbox|runtime|diagnostics|rlm|agent|real-world|sdk}" >&2
}
[ "$#" -eq 1 ] || { usage; exit 2; }
case "$1" in
    kaze)        filter='domains::kaze::' ;;
    robotics)    filter='domains::robotics::' ;;
    memory)      filter='domains::memory::' ;;
    inference)
        if [ "${SOFUU_RUN_FROZEN_INFER:-0}" != "1" ]; then
            echo "FROZEN (2026-12-06): custom local inference engine dev/tests are frozen until resumed."
            echo "Set SOFUU_RUN_FROZEN_INFER=1 (and pass --features infer-tests) to run them explicitly."
            exit 0
        fi
        filter='domains::infer::'
        ;;
    compiler)    filter='compiler::|compiler_strict::|compile_gate_e2e::' ;;
    mcp)         filter='mcp::' ;;
    policy)      filter='rt::policy::' ;;
    sandbox)     filter='rt::sandbox::' ;;
    runtime)     filter='rt::' ;;
    diagnostics) filter='rt::diag_contract::' ;;
    rlm)         filter='rlm::' ;;
    agent)
        # The agent loop is JS (src/js/agent.js); its Rust substrate is the
        # policy, state, MCP and sandbox modules. AGP-001: the area exists so a
        # change to agent.js has a named, runnable lane instead of "run
        # everything".
        printf 'Focused area: agent\n'
        printf '  JS corpus: every registered agent_*/test_agent_*/triggers/state/evaluators case\n'
        printf '  Rust: policy, state, mcp, sandbox\n'
        printf 'Cross-area, integration, device and release checks are not included.\n'
        rc=0
        ( cd "$ROOT" && python3 scripts/check-js-test-registry.py ) || rc=1
        SOFUU_RUST_FILTER='rt::policy::|rt::state::|rt::mcp::|rt::sandbox::' \
            bash "$ROOT/scripts/preflight.sh" rust || rc=1
        # The JS half is local-only; a clean checkout has no corpus.
        if [ -f "$ROOT/tests/run_js_tests.sh" ]; then
            FILTER='agent' bash "$ROOT/tests/run_js_tests.sh" || rc=$?
            FILTER='triggers' bash "$ROOT/tests/run_js_tests.sh" || rc=$?
            FILTER='state_test' bash "$ROOT/tests/run_js_tests.sh" || rc=$?
            FILTER='evaluators' bash "$ROOT/tests/run_js_tests.sh" || rc=$?
            FILTER='reactive' bash "$ROOT/tests/run_js_tests.sh" || rc=$?
            FILTER='watch_trigger' bash "$ROOT/tests/run_js_tests.sh" || rc=$?
        else
            printf 'BLOCKED: tests/ is local-only and absent from this checkout\n'
        fi
        exit "$rc"
        ;;
    real-world)
        printf 'Focused area: real-world (scripts/bench/real_world_gates.py)\n'
        exec python3 "$ROOT/scripts/bench/real_world_gates.py"
        ;;
    sdk)
        printf 'Focused area: sdk (scripts/sdk_verify.sh --capi)\n'
        exec bash "$ROOT/scripts/sdk_verify.sh" --capi
        ;;
    *) usage; exit 2 ;;
esac
printf 'Focused area: %s (Rust name filter %s)\n' "$1" "$filter"
printf 'Cross-area, integration, device and release checks are not included.\n'
SOFUU_RUST_FILTER="$filter" bash "$ROOT/scripts/preflight.sh" rust
