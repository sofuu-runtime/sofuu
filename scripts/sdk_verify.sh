#!/usr/bin/env bash
# scripts/sdk_verify.sh — S5: the third-party integration gate.
#
# A host that embeds `sofuu` (the binary) or `libsofuu` (the C ABI) depends on
# a handful of contracts that are easy to break silently: the header's error
# catalogue, the exported symbol set, the compile-time policy gate, and the
# "fail closed, name the reason" shape of every refusal. This script re-proves
# those contracts from the OUTSIDE — every check starts a real process and
# reads its real exit status and stdout, so nothing here can pass on a
# promise.
#
# Three outcomes, and SKIP is never a pass:
#   PASS  the contract was observed
#   FAIL  the contract was violated (the run exits 1)
#   SKIP  the check cannot run here; the reason names what to build/install
#
# Usage: bash scripts/sdk_verify.sh [options]
#   --json                 machine-readable report on stdout
#   --only <a,b>           run only these checks
#   --binary <path>        the `sofuu` binary (default: ./sofuu, then
#                          target/{release,debug}/sofuu)
#   --capi                 also run the C-ABI contract suite (slow: builds
#                          and runs crates/sofuu-capi's lib tests)
#   --lifecycle            also run scripts/bench/whole_system_lifecycle_gate.py
#   --binary-client <cmd>  run <cmd> as a third-party host binary and assert it
#                          exits 0, leaves no child process behind, and does
#                          not corrupt the brain it was pointed at
#   --client-brain <path>  brain file to re-verify after --binary-client
#   --client-timeout <s>   wall budget for --binary-client (default: 120)
#   --keep                 keep the scratch dir (printed on failure)
#
# Exit: 0 no FAIL · 1 a FAIL · 2 usage
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT" || exit 2

JSON=0
ONLY=""
BIN=""
RUN_CAPI=0
RUN_LIFECYCLE=0
CLIENT_CMD=""
CLIENT_BRAIN=""
CLIENT_TIMEOUT=120
KEEP=0

usage() { sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --json) JSON=1; shift ;;
        --only) ONLY="${2:-}"; shift 2 ;;
        --binary) BIN="${2:-}"; shift 2 ;;
        --capi) RUN_CAPI=1; shift ;;
        --lifecycle) RUN_LIFECYCLE=1; shift ;;
        --binary-client) CLIENT_CMD="${2:-}"; shift 2 ;;
        --client-brain) CLIENT_BRAIN="${2:-}"; shift 2 ;;
        --client-timeout) CLIENT_TIMEOUT="${2:-120}"; shift 2 ;;
        --keep) KEEP=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

if [ -z "$BIN" ]; then
    for candidate in ./sofuu target/release/sofuu target/debug/sofuu; do
        if [ -x "$candidate" ]; then BIN="$candidate"; break; fi
    done
fi
# Absolute, so the checks that run in a scratch cwd still reach it.
if [ -n "$BIN" ] && [ -x "$BIN" ]; then
    BIN="$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")"
fi

SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/sofuu-sdk-verify.XXXXXX")" || exit 2
cleanup() {
    if [ "$KEEP" = "1" ]; then
        echo "scratch kept: $SCRATCH" >&2
    else
        rm -rf "$SCRATCH"
    fi
}
trap cleanup EXIT

# ── report plumbing ────────────────────────────────────────────────────────
NAMES=()
STATUSES=()
DETAILS=()
FAILED=0

record() { # record <name> <PASS|FAIL|SKIP> <detail>
    NAMES+=("$1")
    STATUSES+=("$2")
    DETAILS+=("$3")
    [ "$2" = "FAIL" ] && FAILED=1
    if [ "$JSON" = "0" ]; then
        case "$2" in
            PASS) printf '  \033[32m✓ PASS\033[0m  %-24s %s\n' "$1" "$3" ;;
            FAIL) printf '  \033[31m✗ FAIL\033[0m  %-24s %s\n' "$1" "$3" ;;
            SKIP) printf '  \033[33m• SKIP\033[0m  %-24s %s\n' "$1" "$3" ;;
        esac
    fi
}

# ── 2b. the app-vendored mobile SDK copies have not drifted ────────────────
check_mobile_sync() {
    local out rc
    out="$(bash "$REPO_ROOT/scripts/check_mobile_sdk_sync.sh" 2>&1)"; rc=$?
    if [ $rc -ne 0 ]; then
        record mobile-sdk-sync FAIL "$(printf '%s' "$out" | grep -F FAIL | head -3 | tr '\n' ' ')"
        return
    fi
    local n
    n="$(printf '%s' "$out" | grep -c '^  ok ')"
    record mobile-sdk-sync PASS "$n sync assertions: header byte-identical, JNI export parity, Kotlin/Swift strict surface, error envelopes"
}

selected() { # selected <name>
    [ -z "$ONLY" ] && return 0
    case ",$ONLY," in *",$1,"*) return 0 ;; esac
    return 1
}

# A misspelt --only would otherwise run nothing and exit 0, which reads as a
# green gate while proving nothing.
if [ -n "$ONLY" ]; then
    for want in $(printf '%s' "$ONLY" | tr ',' ' '); do
        case "$want" in
            header-error-codes|abi-baseline|mobile-sdk-sync|binary-version|binary-doctor|brain-refusal|compile-gate|capi-contract-suite|isolated-mode|lifecycle-gate|binary-client) ;;
            *) echo "unknown check: $want" >&2; exit 2 ;;
        esac
    done
fi

json_escape() { printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | tr '\n' ' '; }

need_binary() {
    if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then
        record "$1" SKIP "no sofuu binary found (build it: make cargo-build)"
        return 1
    fi
    return 0
}

# ── 1. the header IS the contract ──────────────────────────────────────────
check_header() {
    local header="$REPO_ROOT/include/sofuu_embed.h"
    if [ ! -f "$header" ]; then
        record header-error-codes FAIL "include/sofuu_embed.h is missing"
        return
    fi
    local out
    out="$(python3 - "$header" <<'PY' 2>&1
import re, sys
path = sys.argv[1]
codes = {}
for line in open(path, encoding="utf-8"):
    m = re.match(r"\s*#define\s+(SOFUU_(?:OK|ERR_[A-Z0-9_]+))\s+(-?\d+)\b", line)
    if m:
        name, val = m.group(1), int(m.group(2))
        if val in codes:
            print(f"FAIL: {name} and {codes[val]} share the code {val}")
            sys.exit(1)
        codes[val] = name
if codes.get(0) != "SOFUU_OK":
    print("FAIL: SOFUU_OK must be 0 and present")
    sys.exit(1)
for val, name in codes.items():
    if val != 0 and val >= 0:
        print(f"FAIL: {name} = {val} is not negative")
        sys.exit(1)
required = ["SOFUU_ERR_INVALID_ARG", "SOFUU_ERR_JS_EXCEPTION", "SOFUU_ERR_PANIC",
            "SOFUU_ERR_THREAD", "SOFUU_ERR_BAD_CONFIG", "SOFUU_ERR_UNKNOWN_METHOD"]
missing = [r for r in required if r not in codes.values()]
if missing:
    print("FAIL: header lost " + ", ".join(missing))
    sys.exit(1)
print(f"{len(codes)} codes, unique and negative")
PY
)" || { record header-error-codes FAIL "$out"; return; }
    record header-error-codes PASS "$out"
}

# ── 2. the exported symbol set is the baseline ─────────────────────────────
check_abi() {
    local baseline="$REPO_ROOT/scripts/abi_symbols.txt"
    if [ ! -f "$baseline" ]; then
        record abi-baseline FAIL "scripts/abi_symbols.txt is missing"
        return
    fi
    local dup
    dup="$(sort "$baseline" | uniq -d | tr '\n' ' ')"
    if [ -n "$dup" ]; then
        record abi-baseline FAIL "duplicate baseline entries: $dup"
        return
    fi
    local lib=""
    for candidate in "$REPO_ROOT/dist/libsofuu.dylib" "$REPO_ROOT/dist/libsofuu.so"; do
        [ -f "$candidate" ] && lib="$candidate" && break
    done
    if [ -z "$lib" ]; then
        record abi-baseline SKIP "no dist/libsofuu.{dylib,so} — build it: make libsofuu"
        return
    fi
    local out rc
    out="$(bash "$REPO_ROOT/scripts/check_abi.sh" "$lib" 2>&1)"; rc=$?
    if [ $rc -ne 0 ]; then
        record abi-baseline FAIL "$(printf '%s' "$out" | grep -Ei 'missing|unexpected|extra|diff' | head -3 | tr '\n' ' ')"
        return
    fi
    record abi-baseline PASS "$(basename "$lib") matches $(wc -l < "$baseline" | tr -d ' ') baseline symbols"
}

# ── 3. the binary answers and identifies itself ───────────────────────────
check_version() {
    need_binary binary-version || return
    local out rc
    out="$("$BIN" --version 2>&1)"; rc=$?
    if [ $rc -ne 0 ]; then
        record binary-version FAIL "--version exited $rc: $(printf '%s' "$out" | head -1)"
        return
    fi
    if ! printf '%s' "$out" | head -1 | grep -Eq '^sofuu [0-9]+\.[0-9]+'; then
        record binary-version FAIL "--version did not print a version: $(printf '%s' "$out" | head -1)"
        return
    fi
    record binary-version PASS "$(printf '%s' "$out" | head -1)"
}

# ── 4. doctor self-checks report machine-readable health ──────────────────
check_doctor() {
    need_binary binary-doctor || return
    # Doctor inspects the CALLER's environment (config_root, ~/.sofuu, the
    # cwd's brain), so it runs in a scratch HOME and cwd: this check judges
    # the CONTRACT, not the developer's data. The contract is that a machine
    # consumer can trust either signal — the process status and the JSON
    # verdict must agree. (Whether an environment is healthy is the
    # operator's own `sofuu doctor` run: a clean box legitimately reports
    # ok:false for "no model configured".)
    mkdir -p "$SCRATCH/home"
    local out rc
    out="$(cd "$SCRATCH" && HOME="$SCRATCH/home" SOFUU_CONFIG_ROOT="$SCRATCH/home" \
        "$BIN" doctor --json 2>"$SCRATCH/doctor.err")"; rc=$?
    local verdict
    verdict="$(printf '%s' "$out" | python3 -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception:
    print("unparseable"); raise SystemExit
if not isinstance(d, dict): print("not-an-object"); raise SystemExit
print("true" if d.get("ok") is True else "false")' 2>/dev/null)"
    case "$verdict" in
        unparseable|not-an-object|"")
            record binary-doctor FAIL "doctor --json did not print a JSON object"
            return ;;
    esac
    local expect=0
    [ "$verdict" = "false" ] && expect=1
    if [ "$rc" -ne "$expect" ]; then
        record binary-doctor FAIL "exit $rc disagrees with the JSON verdict ok:$verdict (expected exit $expect)"
        return
    fi
    if [ "$verdict" = "true" ]; then
        record binary-doctor PASS "ok:true and exit 0 agree"
    else
        record binary-doctor PASS "ok:false and exit $rc agree (environment, not the binary: $(grep -c '"level": "bad"' <<<"$out") failed check(s))"
    fi
}

# ── 5. a missing brain is refused, and the refusal names itself ───────────
check_brain_refusal() {
    need_binary brain-refusal || return
    local absent="$SCRATCH/absent/brain.qtsq" out rc
    out="$("$BIN" brain verify "$absent" --json 2>"$SCRATCH/brain.err")"; rc=$?
    if [ $rc -eq 0 ]; then
        record brain-refusal FAIL "verifying an absent brain exited 0"
        return
    fi
    local code
    code="$(printf '%s' "$out" | python3 -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception: print(""); raise SystemExit
e=d.get("error") or {}
print(e.get("code",""))' 2>/dev/null)"
    case "$code" in
        sofuu.brain.*) record brain-refusal PASS "exit $rc, code $code" ;;
        "") record brain-refusal FAIL "refusal was not a JSON error envelope" ;;
        *) record brain-refusal FAIL "unexpected code $code" ;;
    esac
}

# ── 6. the compile gate refuses an ungoverned entry, and writes nothing ───
check_compile_gate() {
    need_binary compile-gate || return
    local entry="$SCRATCH/net_entry.js" out="$SCRATCH/net_entry"
    cat > "$entry" <<'JS'
export default async function run() {
    const r = await fetch("https://api.example.com/v1/ping");
    return r.status;
}
JS
    local log rc
    log="$("$BIN" compile "$entry" -o "$out" 2>&1)"; rc=$?
    if [ $rc -eq 0 ]; then
        record compile-gate FAIL "strict compile of a net.fetch entry exited 0"
        return
    fi
    if [ -e "$out" ]; then
        record compile-gate FAIL "the refused build still wrote $out"
        return
    fi
    if ! printf '%s' "$log" | grep -Eq -- '--policy|--dev'; then
        record compile-gate FAIL "refusal did not name --policy/--dev"
        return
    fi
    # And the documented escape hatch still produces a marked artifact.
    log="$("$BIN" compile "$entry" -o "$out" --dev 2>&1)"; rc=$?
    if [ $rc -ne 0 ] || [ ! -e "$out" ]; then
        record compile-gate FAIL "--dev did not build a dev artifact (exit $rc)"
        return
    fi
    if ! "$BIN" inspect-binary "$out" --json 2>/dev/null | grep -q 'dev-unverified'; then
        record compile-gate FAIL "--dev artifact is not marked dev-unverified"
        return
    fi
    record compile-gate PASS "refused without policy, built and marked with --dev"
}

# ── 7. the C-ABI contract suite (opt-in: it compiles) ─────────────────────
check_capi() {
    if [ "$RUN_CAPI" = "0" ]; then
        record capi-contract-suite SKIP "opt-in: pass --capi (runs cargo test -p sofuu-capi --lib)"
        return
    fi
    if ! command -v cargo >/dev/null 2>&1; then
        record capi-contract-suite SKIP "cargo is not on PATH"
        return
    fi
    local log="$SCRATCH/capi.log" rc
    cargo test -p sofuu-capi --lib -- --test-threads=1 > "$log" 2>&1; rc=$?
    if [ $rc -ne 0 ]; then
        record capi-contract-suite FAIL "$(grep -E '^(test .* FAILED|error\[)' "$log" | head -3 | tr '\n' ' ')"
        return
    fi
    # Trust cargo's own summary line (it counts every test); fall back to the
    # per-test lines only if the summary is absent.
    local summary
    summary="$(grep -E '^test result: ok\.' "$log" | tail -1 | sed 's/^test result: ok\. *//;s/;.*$//')"
    record capi-contract-suite PASS "${summary:-$(grep -c '^test .* ok$' "$log" | tr -d ' ') tests passed}"
}

# ── 8. the whole-system lifecycle gate (opt-in: it is minutes) ────────────
check_lifecycle() {
    if [ "$RUN_LIFECYCLE" = "0" ]; then
        record lifecycle-gate SKIP "opt-in: pass --lifecycle (runs scripts/bench/whole_system_lifecycle_gate.py)"
        return
    fi
    if ! command -v python3 >/dev/null 2>&1; then
        record lifecycle-gate SKIP "python3 is not on PATH"
        return
    fi
    local log="$SCRATCH/lifecycle.log" rc
    python3 "$REPO_ROOT/scripts/bench/whole_system_lifecycle_gate.py" > "$log" 2>&1; rc=$?
    if [ $rc -ne 0 ]; then
        record lifecycle-gate FAIL "exit $rc: $(tail -2 "$log" | tr '\n' ' ')"
        return
    fi
    record lifecycle-gate PASS "$(grep -c 'PASS' "$log" | tr -d ' ') gates passed"
}

# ── 9. a third-party host binary: runs, exits, leaves nothing behind ──────
check_binary_client() {
    if [ -z "$CLIENT_CMD" ]; then
        record binary-client SKIP "opt-in: pass --binary-client '<command>'"
        return
    fi
    local marker="$SCRATCH/client-marker"
    mkdir -p "$marker"
    local log="$SCRATCH/client.log" rc
    local expired="$SCRATCH/client-timeout"
    # macOS has no coreutils `timeout`, so the wall budget is enforced by a
    # watchdog: it parks a flag file, then TERM/KILLs the client's whole
    # process group. Job control (`set -m`) gives that launch its own group,
    # which is also how an orphan is detected below.
    set -m
    ( cd "$marker" && SOFUU_SDK_VERIFY=1 bash -c "$CLIENT_CMD" ) > "$log" 2>&1 &
    local child=$!
    set +m
    ( sleep "$CLIENT_TIMEOUT"; : > "$expired"
      kill -TERM -"$child" 2>/dev/null; sleep 2; kill -KILL -"$child" 2>/dev/null
    ) >/dev/null 2>&1 &
    local watch=$!
    wait "$child"; rc=$?
    kill "$watch" 2>/dev/null
    wait "$watch" 2>/dev/null
    if [ -e "$expired" ]; then
        record binary-client FAIL "exceeded the ${CLIENT_TIMEOUT}s wall budget"
        return
    fi
    if [ $rc -ne 0 ]; then
        record binary-client FAIL "client exited $rc: $(tail -1 "$log")"
        return
    fi
    # Anything still alive in the client's process GROUP is an orphan: the
    # client's own foreground work has already exited. (A cwd marker cannot
    # catch `sleep 30 &`, whose argv never names the directory.)
    local orphans
    orphans="$(pgrep -g "$child" 2>/dev/null | tr '\n' ' ')"
    if [ -n "$orphans" ]; then
        record binary-client FAIL "left orphan process(es) in group $child: $orphans"
        pkill -KILL -g "$child" 2>/dev/null
        return
    fi
    if [ -n "$CLIENT_BRAIN" ]; then
        if ! need_binary binary-client-brain; then return; fi
        local vout
        vout="$("$BIN" brain verify "$CLIENT_BRAIN" --json 2>&1)"
        if [ $? -ne 0 ]; then
            record binary-client FAIL "the brain is damaged after the client run"
            return
        fi
        record binary-client PASS "exit 0, no orphans, brain intact ($(printf '%s' "$vout" | grep -o '"records": *[0-9]*' | head -1))"
        return
    fi
    record binary-client PASS "exit 0, no orphan processes"
}

# ── 10. SDK-C2: executionMode=isolated spawns real workers and reaps them ──
iso_new_ex_ok() { # <new_ex.json>
    python3 - "$1" <<'PY' 2>/dev/null
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
sys.exit(0 if d.get("ok") is True and d.get("result", {}).get("executionMode") == "isolated" else 1)
PY
}

iso_worker_pids() { # <leak.json>; prints "pid pid ..." only for a clean isolated report
    python3 - "$1" <<'PY' 2>/dev/null
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(2)
r = d.get("result") or {}
if d.get("ok") is not True or r.get("executionMode") != "isolated" or r.get("clean") is not True:
    sys.exit(3)
print(" ".join(str(int(p)) for p in r.get("workerPids", [])))
PY
}

iso_wait_file() { # <path> <tenths>
    local path="$1" tries="$2" i=0
    while [ ! -f "$path" ] && [ "$i" -lt "$tries" ]; do
        sleep 0.1
        i=$((i + 1))
    done
    [ -f "$path" ]
}

iso_wait_dead() { # <tenths> <pid>...; empty output on success, survivors otherwise
    local tries="$1"; shift
    local i p alive
    for ((i = 0; i < tries; i++)); do
        alive=""
        for p in "$@"; do
            if kill -0 "$p" 2>/dev/null; then alive="$alive $p"; fi
        done
        [ -z "$alive" ] && return 0
        sleep 0.1
    done
    printf '%s\n' "$alive"
    return 1
}

iso_kill() {
    local p
    for p in "$@"; do kill -KILL "$p" 2>/dev/null; done
}

iso_abort() { # <helper-pid> — force-clean a failed scenario
    local hpid="$1" kids
    kids="$(pgrep -P "$hpid" 2>/dev/null | tr '\n' ' ')"
    iso_kill $kids "$hpid"
    wait "$hpid" 2>/dev/null
}

# A real C host: sofuu_rt_new_ex({"executionMode":"isolated"}) -> memory.open
# (spawns the real brain worker through the coordinator supervisor) -> leak
# report. It blocks after the report so the shell can prove a guard child and
# real worker PIDs exist before releasing it or SIGKILLing it like a host crash.
check_isolated() {
    local lib
    case "$(uname -s)" in
        Darwin) lib="$REPO_ROOT/dist/libsofuu.dylib" ;;
        *) lib="$REPO_ROOT/dist/libsofuu.so" ;;
    esac
    if [ ! -f "$lib" ]; then
        record isolated-mode SKIP "dist libsofuu is not built (run: make libsofuu)"
        return
    fi
    if ! command -v cc >/dev/null 2>&1; then
        record isolated-mode SKIP "no C compiler (cc) on PATH to build the isolated host helper"
        return
    fi
    if ! need_binary isolated-mode; then return; fi
    if ! command -v python3 >/dev/null 2>&1; then
        record isolated-mode SKIP "python3 is not on PATH (needed to read the JSON envelope)"
        return
    fi

    local iso="$SCRATCH/isolated"
    mkdir -p "$iso/home" "$iso/dumps" "$iso/run-normal" "$iso/run-crash"
    cat > "$iso/c_isolated.c" <<'ISO_C'
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "sofuu_embed.h"

static int put_file(const char *dir, const char *name, const char *text) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path)) return -1;
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    if (text && fputs(text, f) == EOF) { fclose(f); return -1; }
    if (fclose(f) != 0) return -1;
    return 0;
}

static int have_file(const char *dir, const char *name) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path)) return 0;
    return access(path, F_OK) == 0;
}

static void sleep_ms(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: c_isolated <brain-path> <state-dir> <normal|crash>\n");
        return 2;
    }
    const char *brain = argv[1];
    const char *state = argv[2];
    int crash = strcmp(argv[3], "crash") == 0;
    if (!crash && strcmp(argv[3], "normal") != 0) return 2;

    char args[4096];
    int n = snprintf(args, sizeof(args),
                     "{\"path\":\"%s\",\"dim\":8,\"embed_id\":\"hash-v1\"}", brain);
    if (n < 0 || n >= (int)sizeof(args)) { fprintf(stderr, "brain path too long\n"); return 2; }

    char *new_env = NULL;
    SofuuRuntime *rt = sofuu_rt_new_ex("{\"executionMode\":\"isolated\"}", &new_env);
    if (put_file(state, "new_ex.json", new_env ? new_env : "null") != 0) return 3;
    printf("new_ex: %s\n", new_env ? new_env : "(null)");
    fflush(stdout);
    if (new_env) sofuu_free(new_env);
    if (!rt) return 10;

    char *probe = NULL;
    sofuu_rt_eval(rt, "typeof sofuu.memory", &probe);
    if (put_file(state, "probe_memory.txt", probe ? probe : "null") != 0) return 3;
    if (probe) sofuu_free(probe);

    char *out = NULL;
    int rc = sofuu_rt_call(rt, "memory.open", args, &out);
    if (put_file(state, "memory_open.json", out ? out : "null") != 0) return 3;
    printf("memory.open rc=%d: %s\n", rc, out ? out : "(null)");
    fflush(stdout);
    if (out) sofuu_free(out);

    char *leak = NULL;
    sofuu_rt_call(rt, "diag.leakReport", "", &leak);
    if (put_file(state, "leak.json", leak ? leak : "null") != 0) return 3;
    printf("leakReport: %s\n", leak ? leak : "(null)");
    fflush(stdout);
    if (leak) sofuu_free(leak);

    if (crash) {
        for (;;) sleep_ms(1000);
    }
    for (int i = 0; i < 1500 && !have_file(state, "release"); i++) sleep_ms(20);
    sofuu_rt_free(rt);

    int restored = getenv("SOFUU_BRAIN_WORKER") == NULL
                && getenv("SOFUU_AGENT_WORKER") == NULL
                && getenv("SOFUU_COORDINATOR") == NULL
                && getenv("SOFUU_SDK_STRICT_TEARDOWN") == NULL
                && getenv("SOFUU_BRAIN_WORKER_BIN") != NULL
                && getenv("SOFUU_AGENT_WORKER_BIN") != NULL;
    put_file(state, "env_after.txt", restored ? "restored" : "leaked");
    put_file(state, "freed", "1");
    return restored ? 0 : 12;
}
ISO_C

    if ! cc -std=c99 -D_POSIX_C_SOURCE=200809L -I"$REPO_ROOT/include" \
            -L"$REPO_ROOT/dist" -o "$iso/c_isolated" "$iso/c_isolated.c" \
            -lsofuu -Wl,-rpath,"$REPO_ROOT/dist" > "$iso/cc.log" 2>&1; then
        record isolated-mode FAIL "could not compile the isolated host helper: $(tail -2 "$iso/cc.log" | tr '\n' ' ')"
        return
    fi

    local state hpid rc wpids kids guard_id w missing allpids
    allpids=""

    # ── normal lifecycle: boot isolated -> spawn worker -> rt_free -> zero pids
    state="$iso/state-normal"
    mkdir -p "$state"
    env -u SOFUU_BRAIN_WORKER -u SOFUU_AGENT_WORKER -u SOFUU_COORDINATOR \
        -u SOFUU_SDK_STRICT_TEARDOWN \
        HOME="$iso/home" SOFUU_RUNTIME_DIR="$iso/run-normal" SOFUU_CRASH_DIR="$iso/dumps" \
        SOFUU_AGENT_WORKER_BIN="$BIN" SOFUU_BRAIN_WORKER_BIN="$BIN" \
        "$iso/c_isolated" "$state/brain.qtsq" "$state" normal > "$iso/normal.log" 2>&1 &
    hpid=$!
    if ! iso_wait_file "$state/leak.json" 300; then
        record isolated-mode FAIL "isolated boot never reached diag.leakReport (log: $(tail -1 "$iso/normal.log" 2>/dev/null))"
        iso_abort "$hpid"
        return
    fi
    if ! iso_new_ex_ok "$state/new_ex.json"; then
        record isolated-mode FAIL "sofuu_rt_new_ex did not report executionMode=isolated: $(cat "$state/new_ex.json" 2>/dev/null)"
        iso_abort "$hpid"
        return
    fi

    # A QTSQ-free libsofuu has no sofuu.memory surface at all; no worker can be
    # spawned through this funnel. Report SKIP rather than claiming isolated
    # workers were verified (and clean up the booted runtime).
    if ! grep -q '"object"' "$state/probe_memory.txt" 2>/dev/null; then
        : > "$state/release"
        if ! iso_wait_file "$state/freed" 150; then
            record isolated-mode FAIL "isolated boot without a QTSQ memory surface hung in teardown"
            iso_abort "$hpid"
            return
        fi
        wait "$hpid"; rc=$?
        if [ "$rc" -ne 0 ]; then
            record isolated-mode FAIL "isolated boot without a QTSQ memory surface exited $rc in teardown"
        else
            record isolated-mode SKIP "libsofuu has no sofuu.memory surface (QTSQ-free build); no brain worker could be spawned"
        fi
        return
    fi

    wpids="$(iso_worker_pids "$state/leak.json")"; rc=$?
    if [ "$rc" -ne 0 ]; then
        record isolated-mode FAIL "leakReport must be clean with executionMode=isolated (rc=$rc): $(cat "$state/leak.json")"
        iso_abort "$hpid"
        return
    fi
    if [ -z "$wpids" ]; then
        record isolated-mode FAIL "memory.open spawned no workerPids in isolated mode: $(cat "$state/leak.json")"
        iso_abort "$hpid"
        return
    fi

    kids="$(pgrep -P "$hpid" 2>/dev/null | tr '\n' ' ' | sed 's/ *$//')"
    guard_id=""
    for w in $kids; do
        if ps -o command= -p "$w" 2>/dev/null | grep -q -- '__orphan-guard'; then
            guard_id="$w"
        fi
    done
    if [ -z "$guard_id" ]; then
        record isolated-mode FAIL "isolated runtime has no __orphan-guard child (children: [$kids])"
        iso_abort "$hpid"
        return
    fi
    missing=""
    for w in $wpids; do
        case " $kids " in *" $w "*) ;; *) missing="$missing $w" ;; esac
    done
    if [ -n "$missing" ]; then
        record isolated-mode FAIL "workerPids [$wpids] not in the host's children [$kids] (missing:$missing)"
        iso_abort "$hpid"
        return
    fi
    allpids="$kids $wpids"

    : > "$state/release"
    if ! iso_wait_file "$state/freed" 200; then
        record isolated-mode FAIL "sofuu_rt_free did not finish within 20s after its workers were live"
        iso_abort "$hpid"
        iso_kill $allpids
        return
    fi
    wait "$hpid"; rc=$?
    if [ "$rc" -ne 0 ]; then
        record isolated-mode FAIL "isolated host helper exited $rc after sofuu_rt_free (log: $(tail -1 "$iso/normal.log" 2>/dev/null))"
        iso_kill $allpids
        return
    fi
    if ! iso_wait_dead 100 $allpids > "$iso/normal.leftover"; then
        record isolated-mode FAIL "orphan PID(s) after sofuu_rt_free: $(cat "$iso/normal.leftover")"
        iso_kill $allpids
        return
    fi

    # ── crash: SIGKILL the host; the orphan guard must reap the real worker
    state="$iso/state-crash"
    mkdir -p "$state"
    env -u SOFUU_BRAIN_WORKER -u SOFUU_AGENT_WORKER -u SOFUU_COORDINATOR \
        -u SOFUU_SDK_STRICT_TEARDOWN \
        HOME="$iso/home" SOFUU_RUNTIME_DIR="$iso/run-crash" SOFUU_CRASH_DIR="$iso/dumps" \
        SOFUU_AGENT_WORKER_BIN="$BIN" SOFUU_BRAIN_WORKER_BIN="$BIN" \
        "$iso/c_isolated" "$state/brain.qtsq" "$state" crash > "$iso/crash.log" 2>&1 &
    hpid=$!
    allpids=""
    if ! iso_wait_file "$state/leak.json" 300; then
        record isolated-mode FAIL "crash scenario never reached diag.leakReport (log: $(tail -1 "$iso/crash.log" 2>/dev/null))"
        iso_abort "$hpid"
        return
    fi
    if ! iso_new_ex_ok "$state/new_ex.json"; then
        record isolated-mode FAIL "crash scenario did not boot with executionMode=isolated"
        iso_abort "$hpid"
        return
    fi
    wpids="$(iso_worker_pids "$state/leak.json")"; rc=$?
    if [ "$rc" -ne 0 ] || [ -z "$wpids" ]; then
        record isolated-mode FAIL "crash scenario saw no real workerPids: $(cat "$state/leak.json")"
        iso_abort "$hpid"
        return
    fi
    kids="$(pgrep -P "$hpid" 2>/dev/null | tr '\n' ' ' | sed 's/ *$//')"
    guard_id=""
    for w in $kids; do
        if ps -o command= -p "$w" 2>/dev/null | grep -q -- '__orphan-guard'; then
            guard_id="$w"
        fi
    done
    if [ -z "$guard_id" ]; then
        record isolated-mode FAIL "crash scenario has no __orphan-guard child (children: [$kids])"
        iso_abort "$hpid"
        return
    fi
    allpids="$kids $wpids"

    kill -KILL "$hpid" 2>/dev/null
    wait "$hpid" 2>/dev/null
    if ! iso_wait_dead 150 $allpids > "$iso/crash.leftover"; then
        record isolated-mode FAIL "host SIGKILL left orphan PID(s): $(cat "$iso/crash.leftover")"
        iso_kill $allpids
        return
    fi

    record isolated-mode PASS "isolated boot -> memory.open worker, guard child observed; sofuu_rt_free and host SIGKILL left zero orphan PIDs"
}

# ── run ───────────────────────────────────────────────────────────────────
if [ "$JSON" = "0" ]; then
    echo "sofuu sdk-verify — third-party integration gate"
    echo "  binary:  ${BIN:-<none found>}"
    echo "  scratch: $SCRATCH"
    echo
fi

selected header-error-codes && check_header
selected abi-baseline       && check_abi
selected mobile-sdk-sync    && check_mobile_sync
selected binary-version     && check_version
selected binary-doctor      && check_doctor
selected brain-refusal      && check_brain_refusal
selected compile-gate       && check_compile_gate
selected capi-contract-suite && check_capi
selected isolated-mode      && check_isolated
selected lifecycle-gate     && check_lifecycle
selected binary-client      && check_binary_client

PASSED=0
SKIPPED=0
for s in "${STATUSES[@]}"; do
    case "$s" in PASS) PASSED=$((PASSED + 1)) ;; SKIP) SKIPPED=$((SKIPPED + 1)) ;; esac
done

if [ "$JSON" = "1" ]; then
    printf '{"ok":%s,"passed":%d,"failed":%d,"skipped":%d,"checks":[' \
        "$([ "$FAILED" = "0" ] && echo true || echo false)" "$PASSED" "$FAILED" "$SKIPPED"
    for i in "${!NAMES[@]}"; do
        [ "$i" -gt 0 ] && printf ','
        printf '{"name":"%s","status":"%s","detail":"%s"}' \
            "$(json_escape "${NAMES[$i]}")" "${STATUSES[$i]}" "$(json_escape "${DETAILS[$i]}")"
    done
    printf ']}\n'
else
    echo
    echo "  $PASSED passed · $FAILED failed · $SKIPPED skipped"
    [ "$SKIPPED" -gt 0 ] && echo "  a SKIP is not a pass: it means the check could not run here."
fi

[ "$FAILED" = "0" ] || exit 1
exit 0
