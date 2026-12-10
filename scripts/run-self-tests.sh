#!/usr/bin/env bash
# run-self-tests.sh - dogfood the `sofuu test` runner on the runtime itself.
#
# PLAN-SOFUU-LINT-AND-TEST-CLI LT4: the specs in self-tests/ assert real
# runtime guarantees (memory round-trip, sandbox isolation, diagnostics,
# native Kaze) through the same public `sofuu:test` surface an application
# gets. They run in isolated worker processes, exactly like `sofuu test`.
#
#   scripts/run-self-tests.sh
#   scripts/run-self-tests.sh --reporter tap
#   SOFUU_BIN=/path/to/sofuu scripts/run-self-tests.sh
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${SOFUU_BIN:-$ROOT/sofuu}"
if [ ! -x "$BIN" ]; then
    echo "sofuu binary not found at $BIN - run 'make', or set SOFUU_BIN" >&2
    exit 1
fi

exec "$BIN" test "$ROOT/self-tests" "$@"
