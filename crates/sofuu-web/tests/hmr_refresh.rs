//! M5.6: Fast Refresh hook-state preservation walks the composed vnode tree so
//! layout-wrapped pages (and Suspense/ErrorBoundary wrappers) keep state across
//! a hot update, keyed by structural path + component name.

use std::collections::HashMap;

use sofuu_web::qjs::{self, Qjs};

const UI_EXT: &str = include_str!("../src/assets/ui_ext.js");

#[test]
fn hmr_snapshot_restores_layout_wrapped_page_state() {
    let entry = r#"
import { __sofuu_hmr_snapshot, __sofuu_hmr_restore } from "/ui_ext.js";

function Layout(props) { return props.children; }
function Page() { return null; }
function Suspense(props) { return props.children; }

// Composed tree produced by __sofuu_compose for a layout-wrapped page.
const pageVnode = { type: Page, props: { children: [] } };
pageVnode._hooks = [{ state: 41 }];
const wrapper = { type: Suspense, props: { fallback: null, children: [pageVnode] } };
wrapper._hooks = [];
const tree = { type: Layout, props: { children: [wrapper] } };
tree._hooks = [{ state: "layout" }];

const snap = __sofuu_hmr_snapshot(tree);

// After HMR the module functions are NEW identities with the same names.
const NewLayout = { Layout: function Layout() { return null; } }.Layout;
const NewPage = { Page: function Page() { return null; } }.Page;
const NewSuspense = { Suspense: function Suspense(props) { return props.children; } }.Suspense;
const newPage = { type: NewPage, props: { children: [] } };
const newWrap = { type: NewSuspense, props: { fallback: null, children: [newPage] } };
const newTree = { type: NewLayout, props: { children: [newWrap] } };

const restored = __sofuu_hmr_restore(newTree, snap);
const wrongName = __sofuu_hmr_restore({ type: function Other() {}, props: { children: [] } }, snap);
const legacy = __sofuu_hmr_restore(
  { type: function Root() {}, props: { children: [] } },
  { name: "Root", hooks: [{ state: 7 }] }
);
globalThis.__HMR_RESULT__ = JSON.stringify({
  restored,
  layoutState: newTree._hooks ? newTree._hooks[0].state : null,
  pageState: newPage._hooks ? newPage._hooks[0].state : null,
  wrongName,
  legacyHook: legacy ? 7 : null,
});
"#;
    let mut map = HashMap::new();
    map.insert("/ui_ext.js".to_string(), UI_EXT.to_string());
    qjs::install_modules(map);
    let mut e = Qjs::new();
    e.eval_module(entry, "/test-hmr.js").expect("eval hmr test");
    let v = e
        .drain_until_global("__HMR_RESULT__", 10_000)
        .expect("drain")
        .expect("result missing");
    qjs::clear_modules();
    let r: serde_json::Value = serde_json::from_str(&v).unwrap();
    assert_eq!(r["restored"], true, "{r}");
    assert_eq!(r["layoutState"], "layout", "layout hook state must survive: {r}");
    assert_eq!(r["pageState"], 41, "nested page hook state must survive: {r}");
    assert_eq!(
        r["wrongName"], false,
        "a component whose name changed must not inherit foreign hooks: {r}"
    );
    assert_eq!(r["legacyHook"], 7, "legacy single-root snapshot shape still works: {r}");
}
