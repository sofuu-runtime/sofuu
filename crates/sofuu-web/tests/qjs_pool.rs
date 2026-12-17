//! Worker-pool reuse proof: a second evaluation with the same module graph
//! must reuse the warm SofuuRuntime instead of spawning a new one.

use sofuu_web::qjs::{self, Qjs};
use std::collections::HashMap;

#[test]
fn qjs_pool_reuses_warm_worker_and_resets_sofuu_globals() {
    let before = qjs::pool_stats();
    qjs::install_modules(HashMap::new());
    {
        let mut a = Qjs::new();
        a.eval_global("globalThis.__SOFUU_LEFTOVER = 'leak'; globalThis.__reuseProbe = 41;")
            .unwrap();
    }
    qjs::install_modules(HashMap::new());
    let mut b = Qjs::new();
    let after = qjs::pool_stats();
    assert_eq!(
        before.created + 1,
        after.created,
        "only the first check-out should spawn a worker"
    );
    assert_eq!(
        after.created, 1,
        "second check-out must not spawn another worker"
    );
    assert_eq!(after.reused, 1, "reused counter should tick once");
    // The reset path wipes framework globals but leaves the context usable.
    b.eval_global("if (globalThis.__SOFUU_LEFTOVER !== undefined) throw new Error('leftover global leaked into a reused worker')").unwrap();
    b.eval_global("globalThis.__SOFUU_LEFTOVER = 'ok'").unwrap();
    drop(b);
    assert!(
        qjs::pool_stats().idle >= 1,
        "worker should be returned to the pool"
    );

    // A SofuuRuntime is thread-affine (its loop and loader state are TLS).
    // A fresh OS thread must spawn its own engine, never check out the warm
    // worker parked in the main thread's pool.
    let other_thread = std::thread::spawn(|| {
        let before = qjs::pool_stats();
        qjs::install_modules(HashMap::new());
        let mut c = Qjs::new();
        c.eval_global("globalThis.__SOFUU_THREAD_PROBE = 1")
            .unwrap();
        drop(c);
        let after = qjs::pool_stats();
        (after.created - before.created, after.reused - before.reused)
    })
    .join()
    .expect("cross-thread pool probe");
    assert_eq!(
        other_thread,
        (1, 0),
        "a worker must not be reused across OS threads"
    );
}
