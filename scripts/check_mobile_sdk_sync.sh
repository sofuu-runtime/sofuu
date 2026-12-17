#!/usr/bin/env bash
# scripts/check_mobile_sdk_sync.sh — drift gate for the app-vendored mobile
# SDK wrappers (SDK-C3, PLAN-COMPLETE-SDK-CAPI-ISOLATION-AND-MOBILE-SYNC).
#
# The iOS and Android apps each vendor a copy of the SDK wrapper. They cannot
# be byte-identical to the canonical packages (they carry app-only surfaces
# such as setHome/chdir, the UI bridge and the process-global stream listener),
# so silence is how they drift. This gate pins the parts that must not drift:
#
#   1. include/sofuu_embed.h == the Android app's vendored header (byte-equal)
#   2. every canonical JNI entry point has a mobile counterpart under the
#      app's package name (nativeCallStream is the one intentional rename: the
#      app's public streaming API is nativeRtCallStream + nativeSetStreamListener)
#   3. the S1/S2 strict-contract surface (StrictConfig, ExecutionBudget,
#      SofuuSingleThreadExecutor, openStrict, nativeRtNewEx, AutoCloseable)
#      is present in both the canonical and the mobile Kotlin bridge
#   4. strictContract, SofuuActor, openStrict and sofuu_rt_new_ex are present
#      in both the canonical and the mobile Swift bridge
#   5. the structured failure-envelope path (SOFUU_ERR_THREAD etc.) is kept
#      in the mobile JNI and Swift bridges
#
# Usage: bash scripts/check_mobile_sdk_sync.sh   (exit 0 clean, 1 drift)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

FAILS=0
ok()   { printf '  ok   %s\n' "$1"; }
bad()  { printf '  FAIL %s\n' "$1"; FAILS=$((FAILS + 1)); }

CANON_HEADER="include/sofuu_embed.h"
MOBILE_HEADER="sofuu-android-v-2/app/src/main/cpp/include/sofuu_embed.h"
V1_HEADER="sofuu-android/app/src/main/cpp/include/sofuu_embed.h"
ANDROID_BINDINGS_HEADER="bindings/android/sofuu/src/main/cpp/include/sofuu_embed.h"
IOS_DEVSTUB_HEADER="sofuu-ios/.devstub/sofuu_embed.h"
CANON_KOTLIN="bindings/android/sofuu/src/main/java/com/sofuu/runtime/SofuuBridge.kt"
MOBILE_KOTLIN="sofuu-android-v-2/app/src/main/kotlin/com/sofuu/engine/SofuuBridge.kt"
V1_KOTLIN="sofuu-android/app/src/main/kotlin/com/sofuu/engine/SofuuBridge.kt"
CANON_JNI="bindings/android/sofuu/src/main/cpp/jni_bridge.c"
MOBILE_JNI="sofuu-android-v-2/app/src/main/cpp/jni_bridge.c"
V1_JNI="sofuu-android/app/src/main/cpp/jni_bridge.c"
CANON_SWIFT="bindings/swift/Sources/SofuuBridge/SofuuBridge.swift"
MOBILE_SWIFT="sofuu-ios/SofuuApp/Engine/SofuuBridge.swift"

for f in "$CANON_HEADER" "$MOBILE_HEADER" "$V1_HEADER" "$ANDROID_BINDINGS_HEADER" \
         "$IOS_DEVSTUB_HEADER" "$CANON_KOTLIN" "$MOBILE_KOTLIN" "$V1_KOTLIN" \
         "$CANON_JNI" "$MOBILE_JNI" "$V1_JNI" "$CANON_SWIFT" "$MOBILE_SWIFT"; do
    if [ ! -f "$f" ]; then
        bad "missing file: $f"
        printf 'mobile-sdk-sync: FAIL (%d drift item(s))\n' "$FAILS"
        exit 1
    fi
done

# 1. Header: the C ABI contract is the same bytes on every copy (v2 app,
#    v1 app, the bindings/android package and the iOS devstub).
for hdr in "$MOBILE_HEADER" "$V1_HEADER" "$ANDROID_BINDINGS_HEADER" "$IOS_DEVSTUB_HEADER"; do
    if cmp -s "$CANON_HEADER" "$hdr"; then
        ok "header byte-identical: $hdr"
    else
        bad "$hdr differs from $CANON_HEADER — copy the canonical header"
    fi
done

# 2. JNI entry-point parity (canonical package name → mobile package name).
canon_exports="$(grep -oE 'Java_com_sofuu_runtime_SofuuBridge_[A-Za-z0-9_]+' "$CANON_JNI" | sort -u)"
for jni in "$MOBILE_JNI" "$V1_JNI"; do
    missing=""
    for sym in $canon_exports; do
        case "$sym" in
            *_nativeCallStream) continue ;;  # app streaming is nativeRtCallStream + listener
        esac
        mobile_sym="$(printf '%s' "$sym" | sed 's/Java_com_sofuu_runtime_/Java_com_sofuu_engine_/')"
        grep -q "$mobile_sym" "$jni" || missing="$missing $mobile_sym"
    done
    total_exports="$(printf '%s\n' "$canon_exports" | grep -cv '_nativeCallStream$')"
    if [ -z "$missing" ]; then
        ok "JNI export parity ($total_exports/$total_exports canonical entry points mirrored) in $jni"
    else
        bad "$jni lacks canonical entry point(s):$missing"
    fi
done

# 2a. Android v1 (sofuu-android/) is a full mirror of the v2 bridge: the JNI
#     layer and the Kotlin wrapper are copied, not just the header.
if cmp -s "$MOBILE_JNI" "$V1_JNI"; then
    ok "Android v1 jni_bridge.c is byte-identical to v2"
else
    bad "$V1_JNI differs from $MOBILE_JNI — sync v1 from the v2 bridge"
fi
if cmp -s "$MOBILE_KOTLIN" "$V1_KOTLIN"; then
    ok "Android v1 SofuuBridge.kt is byte-identical to v2"
else
    bad "$V1_KOTLIN differs from $MOBILE_KOTLIN — sync v1 from the v2 bridge"
fi

# 2b. JNI memory safety + UTF-8 boundary (scripts/mobile/check_jni_safety.py):
#     * g_host_tools insertion only after sofuu_rt_register_host_tool SOFUU_OK
#     * eval/evalNb/call/callStream/trampolines/host-tool paths convert through
#       sofuu_utf8_to_jstring / sofuu_mutf8_to_utf8 (never raw NewStringUTF).
if python3 scripts/mobile/check_jni_safety.py "$CANON_JNI" "$MOBILE_JNI" "$V1_JNI"; then
    :
else
    bad "JNI safety check failed (host-tool insertion order / MUTF-8 boundary)"
fi

# 3. Kotlin strict-contract / thread-confinement surface.
kotlin_tokens='class SofuuSingleThreadExecutor
fun openStrict
nativeRtNewEx
data class ExecutionBudget
data class StrictConfig
@Volatile
AutoCloseable
override fun close()'
kotlin_missing=0
while IFS= read -r tok; do
    [ -z "$tok" ] && continue
    grep -qF -- "$tok" "$CANON_KOTLIN" || { bad "canonical Kotlin lost marker: $tok"; kotlin_missing=$((kotlin_missing + 1)); }
    grep -qF -- "$tok" "$MOBILE_KOTLIN" || { bad "mobile Kotlin lacks marker: $tok"; kotlin_missing=$((kotlin_missing + 1)); }
done <<< "$kotlin_tokens"
if [ "$kotlin_missing" -eq 0 ]; then
    ok "Kotlin strict-contract markers present in canonical + mobile"
fi

# 3b. Kotlin parity helpers the v2 app relies on (also mirrored to v1).
kotlin_parity_tokens='fun callResult
fun sha256
fun verifyJWT
fun embedLocal
fun embedBatch
fun embedImage
fun embedInfo
fun callStream'
for f in "$CANON_KOTLIN" "$MOBILE_KOTLIN"; do
    parity_missing=0
    while IFS= read -r tok; do
        [ -z "$tok" ] && continue
        grep -qF -- "$tok" "$f" || { bad "$f lost Kotlin parity helper: $tok"; parity_missing=$((parity_missing + 1)); }
    done <<< "$kotlin_parity_tokens"
    [ "$parity_missing" -eq 0 ] && ok "Kotlin parity helpers present in $f"
done

# 4. Swift strict-contract / thread-confined actor surface.
for tok in strictContract sofuu_rt_new_ex SofuuActor; do
    grep -qF -- "$tok" "$CANON_SWIFT" || bad "canonical Swift lost marker: $tok"
    grep -qF -- "$tok" "$MOBILE_SWIFT" || bad "mobile Swift lacks marker: $tok"
done
grep -qF -- 'openStrict' "$MOBILE_SWIFT" || bad "mobile Swift lacks openStrict"
grep -qF -- 'StrictConfig' "$MOBILE_SWIFT" || bad "mobile Swift lacks StrictConfig"
ok "Swift strict-contract markers present in canonical + mobile"

# 4b. Swift executionMode + trimMemory parity (v2.1 mobile SDK surface).
for tok in executionMode sofuu_rt_trim_memory 'func trimMemory' 'func evalNb'; do
    grep -qF -- "$tok" "$CANON_SWIFT" || bad "canonical Swift lost marker: $tok"
    grep -qF -- "$tok" "$MOBILE_SWIFT" || bad "mobile Swift lacks marker: $tok"
done
ok "Swift executionMode + trimMemory parity present in canonical + mobile"

# 5. Structured failure envelopes (e.g. SOFUU_ERR_THREAD = -11) must survive
#    the JNI/Swift bridge instead of collapsing to nil/null.
for f in "$MOBILE_JNI" "$MOBILE_SWIFT"; do
    grep -qF -- 'Preserve structured failure envelopes' "$f" \
        || bad "$f does not preserve structured failure envelopes (SOFUU_ERR_THREAD)"
done
ok "structured error-envelope path mirrored (SOFUU_ERR_THREAD)"

if [ "$FAILS" -eq 0 ]; then
    echo "mobile-sdk-sync: PASS"
    exit 0
fi
echo "mobile-sdk-sync: FAIL ($FAILS drift item(s))"
exit 1
