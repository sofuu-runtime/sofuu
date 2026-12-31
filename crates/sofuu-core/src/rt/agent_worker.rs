// rt/agent_worker.rs — task-scoped `W_AGENT` child (PLAN-ADAPTIVE-COORDINATOR
// §2 `W_AGENT`, §4 Rule A, §L5).
//
// A `runMany` burst and a heavy `code_eval` call are the two places a host's
// QuickJS heap peaks without the user asking for a long-lived agent process.
// This module is the subprocess half:
//
//   * `sofuu __worker agent --ipc stdio` reads one launch frame,
//   * boots a fresh QuickJS runtime sized as `SOFUU_RUNTIME_ROLE=agent`,
//   * evaluates the launch's portable definitions/batch (or one eval),
//   * writes newline-delimited JSON frames on stdout, and
//   * exits as soon as the batch finishes (Rule A, 0 s linger).
//
// The child is *not* a coordinator and never installs the control socket. A
// standalone compiled agent binary cannot answer `__worker agent`, so the JS
// transport falls back to the in-process path (correct, just not isolated).
//
// Portability is decided on the JS side: only definitions with no inline /
// plugin / host tools and no MCP client objects cross the process boundary.
// A non-portable definition keeps the existing in-process execution — this
// worker never invents a lossy serialization for a closure.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Duration;

use serde_json::{json, Value};

/// Host and child speak the same launch/result framing. Bump only with a
/// coordinated change on both sides.
pub const PROTO_VERSION: u32 = 1;
/// One launch/result frame may carry a full `runMany` result (trace arrays
/// included). 32 MiB matches the UI worker's bound.
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// Frames are prefixed so an agent/tool that writes to stdout cannot be
/// mistaken for protocol traffic.
pub const FRAME_PREFIX: &str = "@@sofuu-agent@@";
/// A batch that never finishes must not pin a detached child forever. The
/// host normally kills it first; this is the last-resort self-deadline.
pub const DEFAULT_DEADLINE_MS: u64 = 10 * 60 * 1000;

/// Append one diagnostic line to `SOFUU_AGENT_WORKER_LOG` when the gate or an
/// operator asked for a trace. Both the host and the child append.
pub fn log_event(event: &str, fields: Value) {
    let Ok(path) = std::env::var("SOFUU_AGENT_WORKER_LOG") else {
        return;
    };
    if path.trim().is_empty() {
        return;
    }
    let mut row = json!({ "ev": event, "pid": std::process::id() });
    if let (Some(dst), Value::Object(src)) = (row.as_object_mut(), fields) {
        for (k, v) in src {
            dst.insert(k, v);
        }
    }
    let mut line = row.to_string();
    line.push('\n');
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = f.write_all(line.as_bytes());
    }
}

/// The executable that can answer `__worker agent`. `SOFUU_AGENT_WORKER_BIN`
/// is the documented override (tests, alternate installs); otherwise the
/// current `sofuu` binary or a `sofuu` on PATH is used.
pub fn worker_exe() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("SOFUU_AGENT_WORKER_BIN") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if (stem == "sofuu" || stem == "sofuu-core" || stem.starts_with("sofuu-"))
            && exe.is_file()
        {
            return Some(exe);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let cand = dir.join(if cfg!(windows) { "sofuu.exe" } else { "sofuu" });
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// True when the environment asks for the isolated agent worker. `0` is the
/// operator opt-out; the child itself must never recurse.
pub fn wanted() -> bool {
    !matches!(
        std::env::var("SOFUU_AGENT_WORKER").ok().as_deref(),
        Some("0")
    ) && std::env::var("SOFUU_AGENT_WORKER_CHILD").ok().as_deref() != Some("1")
        && worker_exe().is_some()
}

fn read_line<R: BufRead>(reader: &mut R) -> Result<Option<Value>, String> {
    use std::io::Read;
    let mut buf = Vec::new();
    let n = reader
        .take((MAX_FRAME_BYTES + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(|e| format!("read agent worker frame: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > MAX_FRAME_BYTES {
        return Err(format!(
            "agent worker frame is {} bytes (cap {MAX_FRAME_BYTES})",
            buf.len()
        ));
    }
    let text = std::str::from_utf8(&buf)
        .map_err(|e| format!("agent worker frame is not utf-8: {e}"))?;
    let value: Value = serde_json::from_str(text.trim_end())
        .map_err(|e| format!("invalid agent worker frame: {e}"))?;
    Ok(Some(value))
}

/// The launch data is embedded in the driver source rather than read by JS,
/// so a single frame cannot be reordered or partially consumed by a tool.
const DRIVER_JS: &str = r##"(async function () {
  var L = globalThis.__sofuu_agent_launch;
  var PREFIX = '@@sofuu-agent@@';
  var out = function (frame) {
    try { process.stdout.write(PREFIX + JSON.stringify(frame) + '\n'); }
    catch (e) { /* a closed host pipe ends the batch; the child still exits. */ }
  };
  /* Rule A (0 s linger): the result is on stdout, so there is nothing left
   * to drain. A plain return would let the eval entry point wait out an HTTP
   * keep-alive / GC timer (observed at 45 s); exit now instead. */
  var finish = function (code) {
    try { setTimeout(function () { process.exit(code); }, 0); }
    catch (e) { process.exit(code); }
  };
  if (!L || typeof L !== 'object') {
    out({ t: 'fatal', e: 'missing launch frame' });
    process.exitCode = 2;
    return;
  }
  var pid = (typeof process !== 'undefined' && process.pid) || 0;
  if (L.mode === 'eval') {
    var value = await sofuu.tools.execute('code_eval', L.args || {});
    out({ t: 'result', pid: pid, v: String(value) });
    finish(0);
    return;
  }
  if (L.mode === 'runMany') {
    var defs = Array.isArray(L.defs) ? L.defs : [];
    for (var i = 0; i < defs.length; i++) sofuu.agent.define(defs[i]);
    var items = Array.isArray(L.items) ? L.items : [];
    var wired = items.map(function (it, idx) {
      var o = Object.assign({}, (it && it.opts) || {});
      o.onStep = function (ev) { out({ t: 'event', i: idx, pid: pid, v: ev }); };
      /* §5.2: stream every bounded checkpoint to the host instead of
       * keeping it only in this process, which dies with the batch. The
       * host owns the warm cache; the child is not a second writer. */
      var warmKey = String((it && it.warmKey) || '');
      if (warmKey) {
        o._warmSink = function (warm) {
          out({ t: 'warm', i: idx, pid: pid, key: warmKey, v: warm });
        };
      }
      return { agent: String(it.agent), task: String(it.task == null ? '' : it.task), opts: o };
    });
    var results = await sofuu.agent.runMany(wired, { concurrency: L.concurrency || 4 });
    if (Array.isArray(results)) {
      for (var r = 0; r < results.length; r++) {
        if (results[r] && typeof results[r] === 'object') results[r].worker_pid = pid;
      }
    }
    out({ t: 'result', pid: pid, v: results });
    finish(0);
    return;
  }
  out({ t: 'fatal', e: 'unknown launch mode: ' + String(L.mode) });
  finish(2);
})().catch(function (e) {
  var msg = String((e && e.message) || e);
  try { process.stdout.write('@@sofuu-agent@@' + JSON.stringify({ t: 'fatal', e: msg }) + '\n'); }
  catch (e2) { /* the host is gone; the exit below is still correct. */ }
  try { setTimeout(function () { process.exit(1); }, 0); }
  catch (e3) { process.exit(1); }
});
"##;

/// `sofuu __worker agent --ipc stdio`.
pub fn run_worker_cli(args: &[String]) -> i32 {
    let mut i = 0;
    let mut ipc = false;
    while i < args.len() {
        match args[i].as_str() {
            "--ipc" => {
                ipc = args.get(i + 1).map(String::as_str) == Some("stdio");
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    if !ipc {
        eprintln!("E_AGENT_WORKER_PROTOCOL: usage: sofuu __worker agent --ipc stdio");
        return 2;
    }

    let (send, receive) = std::sync::mpsc::sync_channel(1);
    if let Err(e) = std::thread::Builder::new().name("agent-launch-frame".into()).spawn(move || {
        let stdin = std::io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let _ = send.send(read_line(&mut reader));
    }) {
        eprintln!("E_AGENT_WORKER_START: {e}");
        return 1;
    }
    let launch = match receive.recv_timeout(Duration::from_secs(5)) {
        Ok(Ok(Some(v))) => v,
        Ok(Ok(None)) => return 1,
        Ok(Err(e)) => {
            eprintln!("E_AGENT_WORKER_PROTOCOL: {e}");
            return 2;
        }
        Err(e) => {
            eprintln!("E_TIMEOUT: agent worker did not receive its launch frame: {e}");
            return 2;
        }
    };
    if launch.get("t").and_then(Value::as_str) != Some("launch") {
        eprintln!("E_AGENT_WORKER_PROTOCOL: first frame must be launch");
        return 2;
    }
    let proto = launch.get("proto").and_then(Value::as_u64).unwrap_or(0) as u32;
    if proto != PROTO_VERSION {
        eprintln!(
            "E_AGENT_WORKER_PROTOCOL: host speaks v{proto}, worker speaks v{PROTO_VERSION}"
        );
        return 2;
    }
    let mode = launch
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let deadline_ms = launch
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .filter(|ms| *ms > 0)
        .unwrap_or(DEFAULT_DEADLINE_MS)
        .min(DEFAULT_DEADLINE_MS);

    let role = std::env::var("SOFUU_RUNTIME_ROLE").unwrap_or_default();
    log_event(
        "spawn",
        json!({ "proto": PROTO_VERSION, "mode": mode, "role": role, "child": true }),
    );
    // Last-resort watchdog: the host owns the polite kill; this only keeps a
    // detached child from surviving a host crash forever.
    let mode_for_watchdog = mode.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(deadline_ms));
        log_event(
            "watchdog",
            json!({ "mode": mode_for_watchdog, "deadline_ms": deadline_ms }),
        );
        std::process::exit(70);
    });

    let rt = match sofuu_ffi::SofuuRuntime::init() {
        Some(rt) => rt,
        None => {
            eprintln!("E_AGENT_WORKER_START: runtime init failed");
            return 1;
        }
    };
    let launch_json = match serde_json::to_string(&launch) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("E_AGENT_WORKER_PROTOCOL: launch is not serializable: {e}");
            return 2;
        }
    };
    let source = format!("globalThis.__sofuu_agent_launch = {launch_json};\n{DRIVER_JS}");
    let rc = rt.eval_string(&source, "<agent-worker>");
    log_event(
        "exit",
        json!({ "mode": mode, "rc": rc, "child": true }),
    );
    rc.clamp(0, 255)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rule A is a contract, not a comment: the driver must put the result
    /// frame on stdout before calling the exit path, and the runMany result
    /// must carry the child pid so a host can prove where it executed.
    #[test]
    fn driver_emits_the_result_before_exiting() {
        let result = DRIVER_JS
            .find("out({ t: 'result', pid: pid, v: results })")
            .expect("runMany result frame");
        assert!(
            DRIVER_JS[result..].contains("finish(0)"),
            "the runMany branch must exit after emitting its result"
        );
        assert!(DRIVER_JS.contains("worker_pid = pid"));
        let eval = DRIVER_JS
            .find("out({ t: 'result', pid: pid, v: String(value) })")
            .expect("eval result frame");
        assert!(
            DRIVER_JS[eval..].contains("finish(0)"),
            "the eval branch must exit after emitting its result"
        );
    }

    /// The launch frame is one line; EOF after it is a clean close, and a
    /// frame past the cap is refused before the runtime is created.
    #[test]
    fn launch_frames_are_single_line_and_bounded() {
        let mut one = std::io::Cursor::new(b"{\"t\":\"launch\",\"proto\":1}\n".to_vec());
        let value = read_line(&mut one).expect("frame parses").expect("one frame");
        assert_eq!(value["proto"], 1);
        assert!(read_line(&mut one).expect("EOF is clean").is_none());

        let mut huge = vec![b'x'; MAX_FRAME_BYTES + 2];
        huge.push(b'\n');
        assert!(read_line(&mut std::io::Cursor::new(huge)).is_err());
    }
}
