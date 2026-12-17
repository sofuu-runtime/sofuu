#!/usr/bin/env python3
"""JNI safety gate: host-tool insertion order + MUTF-8 at the boundary.

Called from scripts/check_mobile_sdk_sync.sh for every Android JNI bridge
(canonical bindings/android, the v2 app, the v1 app):

  1. nativeRegisterHostTool only links `slot` into `g_host_tools` after
     sofuu_rt_register_host_tool returned SOFUU_OK (no dangling entry after a
     failed registration, no double free from nativeFreeHostTools).
  2. Text-crossing JNI paths convert JNI modified UTF-8 through
     sofuu_mutf8_to_utf8 / sofuu_utf8_to_jstring instead of handing CESU-8 to
     the runtime or returning standard UTF-8 via NewStringUTF.

Usage: python3 scripts/mobile/check_jni_safety.py FILE [FILE ...]
"""
import re
import sys


def scan_to_close(text, i):
    """Return the index just past the delimiter matching text[i] ('(' or '{')."""
    open_c = text[i]
    close_c = '}' if open_c == '{' else ')'
    depth = 0
    j = i
    n = len(text)
    newline = chr(10)
    while j < n:
        c = text[j]
        if c == '/' and j + 1 < n and text[j + 1] == '/':
            k = text.find(newline, j)
            j = n if k < 0 else k
            continue
        if c == '/' and j + 1 < n and text[j + 1] == '*':
            k = text.find('*/', j + 2)
            j = n if k < 0 else k + 2
            continue
        if c == '"' or c == "'":
            quote = c
            j += 1
            while j < n:
                if text[j] == chr(92):
                    j += 2
                    continue
                if text[j] == quote:
                    j += 1
                    break
                j += 1
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return n


def extract_body(text, name_re):
    """Extract the C function body whose name matches name_re (ending in '\\(')."""
    m = re.search(name_re, text)
    if not m:
        return None
    after_params = scan_to_close(text, m.end() - 1)
    brace = text.find('{', after_params)
    if brace < 0:
        return None
    return text[m.start():scan_to_close(text, brace)]


# label, function-name regex, needs utf8->jstring, needs mutf8->utf8, required
CONVERSION_CHECKS = [
    ('nativeRtEval', r'Java_com_sofuu_(?:engine|runtime)_SofuuBridge_nativeRtEval\s*\(', True, True, True),
    ('nativeRtEvalNb', r'Java_com_sofuu_(?:engine|runtime)_SofuuBridge_nativeRtEvalNb\s*\(', True, True, False),
    ('nativeRtCall', r'Java_com_sofuu_(?:engine|runtime)_SofuuBridge_nativeRtCall\s*\(', True, True, True),
    ('nativeCallStream', r'Java_com_sofuu_(?:engine|runtime)_SofuuBridge_native(?:Rt)?CallStream\s*\(', False, True, True),
    ('stream event trampoline', r'(?:on_stream_event|stream_event_trampoline)\s*\(', True, False, True),
    ('host tool trampoline', r'\b(?:sofuu_)?host_tool_trampoline\s*\(', True, True, True),
    ('nativeHostToolResolve', r'Java_com_sofuu_(?:engine|runtime)_SofuuBridge_nativeHostToolResolve\s*\(', False, True, True),
    ('nativeRegisterHostTool', r'Java_com_sofuu_(?:engine|runtime)_SofuuBridge_nativeRegisterHostTool\s*\(', False, True, True),
]


def check_file(path):
    text = open(path, encoding='utf-8', errors='replace').read()
    fails = []

    for helper in ('static jstring sofuu_utf8_to_jstring(' , 'static char *sofuu_mutf8_to_utf8('):
        if helper not in text:
            fails.append('missing MUTF-8 helper definition: %s' % helper)

    # 1. Host-tool list insertion happens only after successful registration.
    body = extract_body(text, r'Java_com_sofuu_(?:engine|runtime)_SofuuBridge_nativeRegisterHostTool\s*\(')
    if body is None:
        fails.append('could not find nativeRegisterHostTool')
    else:
        reg = body.find('sofuu_rt_register_host_tool(')
        rc_check = body.find('if (rc != SOFUU_OK)')
        attach = body.find('g_host_tools = slot;')
        next_link = body.find('slot->next = g_host_tools')
        if reg < 0:
            fails.append('nativeRegisterHostTool never calls sofuu_rt_register_host_tool')
        if rc_check < 0:
            fails.append('nativeRegisterHostTool has no rc != SOFUU_OK branch')
        if attach < 0:
            fails.append('nativeRegisterHostTool never attaches to g_host_tools')
        elif rc_check >= 0 and attach < rc_check:
            fails.append('g_host_tools attach still happens before the SOFUU_OK check (UAF on failure)')
        if body.count('g_host_tools = slot;') != 1:
            fails.append('expected exactly one g_host_tools = slot; assignment')
        if next_link >= 0 and rc_check >= 0 and next_link < rc_check:
            fails.append('slot->next is linked before the SOFUU_OK check')

    # 2. Text-crossing paths use the MUTF-8 helpers (never raw NewStringUTF).
    for label, name_re, need_jstring, need_mutf8, required in CONVERSION_CHECKS:
        body = extract_body(text, name_re)
        if body is None:
            if required:
                fails.append('missing text-crossing function: %s' % label)
            continue
        if need_jstring and 'sofuu_utf8_to_jstring' not in body:
            fails.append('%s does not call sofuu_utf8_to_jstring' % label)
        if need_mutf8 and 'sofuu_mutf8_to_utf8' not in body:
            fails.append('%s does not call sofuu_mutf8_to_utf8' % label)
        if 'NewStringUTF(' in body:
            fails.append('%s still calls raw NewStringUTF (MUTF-8/emoji corruption)' % label)

    for msg in fails:
        print('  FAIL %s: %s' % (path, msg))
    return len(fails)


def main():
    total = 0
    for path in sys.argv[1:]:
        total += check_file(path)
    if total:
        print('jni-safety: FAIL (%d issue(s))' % total)
        return 1
    print('  ok   JNI host-tool insertion order + MUTF-8 boundary paths (%d bridge(s))' % len(sys.argv[1:]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
