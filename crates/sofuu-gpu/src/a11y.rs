//! Host accessibility adapters for the platform-agnostic [`sofuu_ui::a11y`] tree.
//!
//! `sofuu-ui` owns semantics; this module only translates roles, actions and
//! rectangles into the two non-Apple native APIs:
//!
//! - **Windows UIA** — a flat `SofuuA11yNode` array is copied into the Win32
//!   shim, which exposes `IRawElementProviderSimple/Fragment/Root` providers
//!   and answers `WM_GETOBJECT`. Invoke/focus requests come back as logical
//!   pointer coordinates so the engine's normal hit-testing stays authoritative.
//! - **Linux AT-SPI** — a pure-Rust D-Bus server (no extra crates) publishes the
//!   same nodes on the accessibility bus with `Accessible`, `Component`,
//!   `Action`, `Text` and `Application` interfaces. The module is compiled for
//!   Linux/BSD hosts and for unit tests; Apple/Android builds skip it.
//!
//! Both adapters are additive: when the platform API is unavailable they stay
//! silent and the GPU canvas still paints and accepts input normally.

use std::ffi::CString;

use sofuu_ui::a11y::A11yNode;

#[cfg(any(
    target_os = "linux",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly",
    test
))]
pub mod atspi;
#[cfg(any(
    target_os = "linux",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly",
    test
))]
pub mod dbus;

/// Node is enabled and accepts input.
pub const FLAG_ENABLED: u32 = 1 << 0;
/// Node can receive keyboard focus.
pub const FLAG_FOCUSABLE: u32 = 1 << 1;
/// Node currently owns keyboard focus.
pub const FLAG_FOCUSED: u32 = 1 << 2;
/// Password/secure field: never publish the plaintext value.
pub const FLAG_SECURE: u32 = 1 << 3;
/// Node is outside the visible viewport.
pub const FLAG_OFFSCREEN: u32 = 1 << 4;

/// Primary action opens/activates the node.
pub const ACTION_INVOKE: u32 = 1 << 0;
/// Primary action toggles a boolean state.
pub const ACTION_TOGGLE: u32 = 1 << 1;
/// Primary action expands/collapses a disclosure.
pub const ACTION_EXPAND: u32 = 1 << 2;
/// Node accepts text input through `IValueProvider`/`EditableText`.
pub const ACTION_SET_VALUE: u32 = 1 << 3;

// UIA control type ids (`UIA_*ControlTypeId` in `uiautomationclient.h`).
pub const UIA_BUTTON: i32 = 50000;
pub const UIA_CHECK_BOX: i32 = 50002;
pub const UIA_COMBO_BOX: i32 = 50003;
pub const UIA_EDIT: i32 = 50004;
pub const UIA_HYPERLINK: i32 = 50005;
pub const UIA_IMAGE: i32 = 50006;
pub const UIA_LIST_ITEM: i32 = 50007;
pub const UIA_LIST: i32 = 50008;
pub const UIA_MENU: i32 = 50009;
pub const UIA_MENU_BAR: i32 = 50010;
pub const UIA_MENU_ITEM: i32 = 50011;
pub const UIA_PROGRESS_BAR: i32 = 50012;
pub const UIA_RADIO_BUTTON: i32 = 50013;
pub const UIA_SCROLL_BAR: i32 = 50014;
pub const UIA_SLIDER: i32 = 50015;
pub const UIA_TAB: i32 = 50018;
pub const UIA_TAB_ITEM: i32 = 50019;
pub const UIA_TEXT: i32 = 50020;
pub const UIA_TREE: i32 = 50023;
pub const UIA_TREE_ITEM: i32 = 50024;
pub const UIA_CUSTOM: i32 = 50025;
pub const UIA_GROUP: i32 = 50026;
pub const UIA_DATA_GRID: i32 = 50028;
pub const UIA_DOCUMENT: i32 = 50030;
pub const UIA_WINDOW: i32 = 50032;
pub const UIA_PANE: i32 = 50033;
pub const UIA_TABLE: i32 = 50036;
pub const UIA_SEPARATOR: i32 = 50038;

/// Map a `sofuu-ui` role to a UIA control type.
pub fn uia_control_type(role: &str) -> i32 {
    match role {
        "root" => UIA_WINDOW,
        "dialog" | "navigation" | "group" => UIA_GROUP,
        "button" => UIA_BUTTON,
        "checkbox" | "switch" => UIA_CHECK_BOX,
        "radio" => UIA_RADIO_BUTTON,
        "combobox" | "select" => UIA_COMBO_BOX,
        "text_field" | "text_area" => UIA_EDIT,
        "slider" | "range_slider" | "adjustable" => UIA_SLIDER,
        "progress_bar" => UIA_PROGRESS_BAR,
        "segmented_control" | "tab_list" => UIA_TAB,
        "tab" => UIA_TAB_ITEM,
        "list" => UIA_LIST,
        "list_item" => UIA_LIST_ITEM,
        "table" => UIA_TABLE,
        "image" => UIA_IMAGE,
        "link" => UIA_HYPERLINK,
        "menu" => UIA_MENU,
        "menu_bar" => UIA_MENU_BAR,
        "menu_item" => UIA_MENU_ITEM,
        "tree" => UIA_TREE,
        "tree_item" => UIA_TREE_ITEM,
        "text" => UIA_TEXT,
        "separator" => UIA_SEPARATOR,
        "scroll_bar" => UIA_SCROLL_BAR,
        "document" => UIA_DOCUMENT,
        _ => UIA_PANE,
    }
}

// AT-SPI `AtspiRole` values (`atspi-constants.h`).
pub fn atspi_role(role: &str) -> u32 {
    match role {
        "root" | "dialog" => 75, // ATSPI_ROLE_APPLICATION
        "navigation" | "group" => 41,
        "button" => 43,
        "checkbox" | "switch" => 7,
        "radio" => 45,
        "combobox" | "select" => 11,
        "text_field" => 62,
        "text_area" => 62,
        "slider" | "range_slider" | "adjustable" => 52,
        "progress_bar" => 44,
        "segmented_control" | "tab_list" => 40,
        "tab" => 39,
        "list" => 33,
        "list_item" => 34,
        "table" => 56,
        "image" => 28,
        "link" => 32,
        "menu" => 35,
        "menu_bar" => 36,
        "menu_item" => 37,
        "tree" => 66,
        "tree_item" => 25,
        "text" => 62,
        "separator" => 51,
        "scroll_bar" => 49,
        "dialog_box" => 16,
        _ => 41,
    }
}

fn is_toggle(role: &str) -> bool {
    matches!(role, "checkbox" | "switch" | "radio" | "toggle")
}

fn is_disclosure(role: &str) -> bool {
    matches!(role, "disclosure" | "expander" | "combo_box_expander")
}

fn is_editable(role: &str) -> bool {
    matches!(role, "text_field" | "text_area")
}

/// Actions a screen reader can invoke on this node.
pub fn actions(node: &A11yNode) -> u32 {
    if !node.enabled {
        return 0;
    }
    let mut actions = 0;
    if node.focusable || matches!(node.role.as_str(), "button" | "list_item" | "tab") {
        actions |= ACTION_INVOKE;
    }
    if is_toggle(&node.role) {
        actions |= ACTION_TOGGLE;
    }
    if is_disclosure(&node.role) {
        actions |= ACTION_EXPAND;
    }
    if is_editable(&node.role) {
        actions |= ACTION_SET_VALUE;
    }
    actions
}

/// C-layout node copied into the Win32 shim. Strings are UTF-8, NUL-terminated.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SofuuA11yNode {
    pub id: *const libc::c_char,
    pub label: *const libc::c_char,
    pub value: *const libc::c_char,
    pub hint: *const libc::c_char,
    pub rect: [f32; 4],
    /// Index into the same array, `-1` for the root.
    pub parent: i32,
    pub control_type: i32,
    pub atspi_role: u32,
    pub flags: u32,
    pub actions: u32,
}

/// Owns the flattened nodes and their UTF-8 strings for one native update call.
pub struct PackedTree {
    nodes: Vec<SofuuA11yNode>,
    _strings: Vec<CString>,
    flat: Vec<sofuu_ui::a11y::FlatNode>,
}

impl PackedTree {
    pub fn new(root: &A11yNode) -> Self {
        let flat = sofuu_ui::a11y::flatten(root);
        let mut strings = Vec::with_capacity(flat.len() * 4);
        // Reserve first so the `CString` buffers never move while `nodes`
        // stores their pointers.
        for node in &flat {
            for text in [
                &node.node.id,
                &node.node.label,
                node.node.value.as_deref().unwrap_or(""),
                node.node.hint.as_deref().unwrap_or(""),
            ] {
                strings.push(CString::new(text).unwrap_or_default());
            }
        }
        let mut nodes = Vec::with_capacity(flat.len());
        for (index, node) in flat.iter().enumerate() {
            let base = index * 4;
            let safe_value = if node.node.secure {
                ""
            } else {
                node.node.value.as_deref().unwrap_or("")
            };
            let value = CString::new(safe_value).unwrap_or_default();
            strings[base + 2] = value;
            let mut flags = 0;
            if node.node.enabled {
                flags |= FLAG_ENABLED;
            }
            if node.node.focusable {
                flags |= FLAG_FOCUSABLE;
            }
            if node.node.focused {
                flags |= FLAG_FOCUSED;
            }
            if node.node.secure {
                flags |= FLAG_SECURE;
            }
            if node.node.rect[2] <= 0.0 || node.node.rect[3] <= 0.0 {
                flags |= FLAG_OFFSCREEN;
            }
            nodes.push(SofuuA11yNode {
                id: strings[base].as_ptr(),
                label: strings[base + 1].as_ptr(),
                value: strings[base + 2].as_ptr(),
                hint: strings[base + 3].as_ptr(),
                rect: node.node.rect,
                parent: node.parent.map(|p| p as i32).unwrap_or(-1),
                control_type: uia_control_type(&node.node.role),
                atspi_role: atspi_role(&node.node.role),
                flags,
                actions: actions(&node.node),
            });
        }
        Self {
            nodes,
            _strings: strings,
            flat,
        }
    }

    pub fn nodes(&self) -> &[SofuuA11yNode] {
        &self.nodes
    }

    /// Keep the source tree alive for callers that need values (AT-SPI).
    pub fn flat(&self) -> &[sofuu_ui::a11y::FlatNode] {
        &self.flat
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ui::a11y::A11yNode;

    fn node(id: &str, role: &str, focusable: bool) -> A11yNode {
        A11yNode {
            id: id.into(),
            role: role.into(),
            label: id.into(),
            value: None,
            hint: None,
            rect: [0.0, 0.0, 10.0, 10.0],
            input_type: None,
            enabled: true,
            focusable,
            focused: false,
            caret: None,
            selection: None,
            preedit: None,
            secure: false,
            children: Vec::new(),
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn native_node_layout_is_stable() {
        // Must match `SofuuUiaNode` in native/windows_uia.h: four pointers,
        // one f32x4 rect, two i32s and three u32s, padded to 8 bytes.
        assert_eq!(std::mem::size_of::<SofuuA11yNode>(), 72);
        assert_eq!(std::mem::align_of::<SofuuA11yNode>(), 8);
    }

    #[test]
    fn roles_map_to_platform_control_types() {
        assert_eq!(uia_control_type("button"), UIA_BUTTON);
        assert_eq!(uia_control_type("text_field"), UIA_EDIT);
        assert_eq!(uia_control_type("switch"), UIA_CHECK_BOX);
        assert_eq!(atspi_role("button"), 43);
        assert_eq!(atspi_role("text_area"), 62);
        assert_eq!(atspi_role("table"), 56);
    }

    #[test]
    fn packed_tree_links_parents_and_redacts_secure_values() {
        let mut root = node("root", "root", false);
        let mut field = node("name", "text_field", true);
        field.secure = true;
        field.value = Some("hunter2".into());
        let button = node("go", "button", true);
        root.children = vec![field, button];
        let packed = PackedTree::new(&root);
        assert_eq!(packed.nodes().len(), 3);
        assert_eq!(packed.nodes()[1].parent, 0);
        assert_eq!(packed.nodes()[2].parent, 0);
        assert_ne!(packed.nodes()[1].flags & FLAG_SECURE, 0);
        let value = unsafe { std::ffi::CStr::from_ptr(packed.nodes()[1].value) };
        assert_eq!(value.to_str().unwrap(), "");
        assert_ne!(packed.nodes()[2].actions & ACTION_INVOKE, 0);
    }

    #[test]
    fn disabled_nodes_have_no_actions() {
        let mut root = node("root", "root", false);
        let mut button = node("go", "button", true);
        button.enabled = false;
        root.children = vec![button];
        let packed = PackedTree::new(&root);
        assert_eq!(packed.nodes()[1].actions, 0);
        assert_eq!(packed.nodes()[1].flags & FLAG_ENABLED, 0);
    }
}
