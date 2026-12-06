//! Linux AT-SPI accessibility provider.
//!
//! The GPU window is a single custom surface, so the semantic tree from
//! `sofuu-ui` is published directly on the AT-SPI D-Bus bus. The provider is a
//! small D-Bus peer (see [`super::dbus`]) that answers `Accessible`, `Component`,
//! `Action`, `Text` and `Application` calls and emits focus/structure events.
//! It is started by the Linux backend when a session bus is reachable; no
//! libatspi/ATK dependency is linked into the engine.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use sofuu_ui::a11y::FlatNode;

use super::dbus::{
    self, Message, Value, ERROR, FIELD_DESTINATION, FIELD_ERROR_NAME, FIELD_INTERFACE,
    FIELD_MEMBER, FIELD_PATH, FIELD_REPLY_SERIAL, FIELD_SENDER, FIELD_SIGNATURE, METHOD_CALL,
    METHOD_RETURN,
};

const ROOT_PATH: &str = "/org/a11y/atspi/accessible/root";
const ROOT_IFACE: &str = "org.a11y.atspi.Accessible";
const COMPONENT_IFACE: &str = "org.a11y.atspi.Component";
const ACTION_IFACE: &str = "org.a11y.atspi.Action";
const TEXT_IFACE: &str = "org.a11y.atspi.Text";
const APPLICATION_IFACE: &str = "org.a11y.atspi.Application";
const EVENT_IFACE: &str = "org.a11y.atspi.Event.Object";

/// Owns the provider thread. Dropping it stops the thread.
pub struct AtspiServer {
    updates: Sender<Vec<FlatNode>>,
    actions: Receiver<[f32; 2]>,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl AtspiServer {
    /// Start the provider if `$DBUS_SESSION_BUS_ADDRESS` names a reachable bus.
    pub fn start() -> Option<Self> {
        let address = std::env::var("DBUS_SESSION_BUS_ADDRESS").ok()?;
        let (updates, update_rx) = mpsc::channel();
        let (action_tx, actions) = mpsc::channel();
        let shutdown = Arc::new(AtomicBool::new(false));
        let flag = shutdown.clone();
        let thread = std::thread::Builder::new()
            .name("sofuu-atspi".into())
            .spawn(move || {
                if let Err(err) = run(&address, update_rx, action_tx, flag) {
                    eprintln!("sofuu-gpu: AT-SPI bridge stopped: {err}");
                }
            })
            .ok()?;
        Some(Self {
            updates,
            actions,
            shutdown,
            thread: Some(thread),
        })
    }

    pub fn update(&self, nodes: Vec<FlatNode>) {
        let _ = self.updates.send(nodes);
    }

    pub fn take_action(&mut self) -> Option<[f32; 2]> {
        self.actions.try_recv().ok()
    }

    pub fn is_running(&self) -> bool {
        self.thread
            .as_ref()
            .map(|t| !t.is_finished())
            .unwrap_or(false)
    }
}

impl Drop for AtspiServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run(
    address: &str,
    updates: Receiver<Vec<FlatNode>>,
    actions: Sender<[f32; 2]>,
    shutdown: Arc<AtomicBool>,
) -> Result<(), String> {
    let mut session = Bus::connect(address).map_err(|e| format!("session bus: {e}"))?;
    let unique = session.hello().map_err(|e| format!("Hello: {e}"))?;

    // The accessibility bus is a separate peer; fall back to the session bus
    // when at-spi-bus-launcher is not running.
    let a11y_address = session
        .call(
            Message::new(METHOD_CALL, 0)
                .with_field(FIELD_DESTINATION, Value::Str("org.a11y.Bus".into()))
                .with_field(FIELD_PATH, Value::Path("/org/a11y/bus".into()))
                .with_field(FIELD_INTERFACE, Value::Str("org.a11y.Bus".into()))
                .with_field(FIELD_MEMBER, Value::Str("GetAddress".into())),
        )
        .and_then(|reply| {
            reply
                .body
                .first()
                .and_then(Value::as_str)
                .map(|s| s.to_string())
        });
    let (mut bus, bus_name) = match a11y_address {
        Some(address) if !address.is_empty() => match Bus::connect(&address) {
            Ok(mut bus) => {
                let name = bus.hello().unwrap_or_else(|_| unique.clone());
                (bus, name)
            }
            Err(_) => (session, unique),
        },
        _ => (session, unique),
    };

    // Register the root with the AT-SPI registry so Orca/accerciser can
    // enumerate the app. A missing registry is non-fatal: the event listener
    // can still discover the unique name.
    let _ = bus.call(
        Message::new(METHOD_CALL, 0)
            .with_field(
                FIELD_DESTINATION,
                Value::Str("org.a11y.atspi.Registry".into()),
            )
            .with_field(FIELD_PATH, Value::Path("/org/a11y/atspi/registry".into()))
            .with_field(FIELD_INTERFACE, Value::Str("org.a11y.atspi.Socket".into()))
            .with_field(FIELD_MEMBER, Value::Str("Embed".into()))
            .with_body(
                "(so)",
                vec![accessible_ref(&bus_name, ROOT_PATH.to_string())],
            ),
    );

    let mut tree: Vec<FlatNode> = Vec::new();
    let mut seq = 0u32;
    loop {
        if shutdown.load(Ordering::Acquire) {
            return Ok(());
        }
        while let Ok(next) = updates.try_recv() {
            let previous = std::mem::replace(&mut tree, next);
            emit_changes(&mut bus, &bus_name, &previous, &tree, &mut seq);
        }
        if !bus.wait_readable(50) {
            continue;
        }
        let message = match bus.read_message() {
            Ok(Some(message)) => message,
            Ok(None) => continue,
            Err(err) => return Err(err),
        };
        if message.kind != METHOD_CALL {
            continue;
        }
        if let Some(reply) = dispatch(&message, &tree, &bus_name, &actions) {
            bus.send(&reply).map_err(|e| e.to_string())?;
        }
    }
}

fn dispatch(
    call: &Message,
    tree: &[FlatNode],
    bus_name: &str,
    actions: &Sender<[f32; 2]>,
) -> Option<Message> {
    let path = call.field_str(FIELD_PATH)?;
    let interface = call.field_str(FIELD_INTERFACE).unwrap_or("");
    let member = call.field_str(FIELD_MEMBER)?;
    let index = index_for_path(path, tree.len());
    let node = index.and_then(|i| tree.get(i));

    let mut reply = Message::new(METHOD_RETURN, 0)
        .with_field(FIELD_REPLY_SERIAL, Value::U32(call.serial))
        .with_body("", vec![]);
    if let Some(sender) = call.field_str(FIELD_SENDER) {
        reply = reply.with_field(FIELD_DESTINATION, Value::Str(sender.to_string()));
    }

    let make = |sig: &str, body: Vec<Value>| reply.clone().with_body(sig, body);
    let error = |name: &str, text: &str| {
        let mut err = Message::new(ERROR, 0)
            .with_field(FIELD_REPLY_SERIAL, Value::U32(call.serial))
            .with_field(FIELD_ERROR_NAME, Value::Str(name.into()))
            .with_body("s", vec![Value::Str(text.into())]);
        if let Some(sender) = call.field_str(FIELD_SENDER) {
            err = err.with_field(FIELD_DESTINATION, Value::Str(sender.into()));
        }
        err
    };

    match interface {
        "org.freedesktop.DBus.Introspectable" if member == "Introspect" => {
            Some(make("s", vec![Value::Str(introspect_xml())]))
        }
        "org.freedesktop.DBus.Properties" => {
            let target = call
                .body
                .first()
                .and_then(Value::as_str)
                .unwrap_or(ROOT_IFACE);
            let property = call.body.get(1).and_then(Value::as_str).unwrap_or("");
            if member == "Get" {
                if let Some((_, value)) = property_value(node, bus_name, target, property) {
                    Some(make("v", vec![Value::Variant(Box::new(value))]))
                } else {
                    Some(error(
                        "org.freedesktop.DBus.Error.InvalidArgs",
                        "unknown property",
                    ))
                }
            } else if member == "GetAll" {
                let mut items = Vec::new();
                for name in ["Name", "Description", "Role"] {
                    if let Some((_, value)) = property_value(node, bus_name, target, name) {
                        items.push(Value::Struct(vec![
                            Value::Str(name.into()),
                            Value::Variant(Box::new(value)),
                        ]));
                    }
                }
                Some(make(
                    "a{sv}",
                    vec![Value::Array {
                        elem: "{sv}".into(),
                        items,
                    }],
                ))
            } else {
                Some(error(
                    "org.freedesktop.DBus.Error.UnknownMethod",
                    "unknown properties method",
                ))
            }
        }
        ROOT_IFACE => {
            let node = node?;
            match member {
                "GetChildren" => {
                    let children: Vec<Value> = tree
                        .iter()
                        .enumerate()
                        .filter(|(i, n)| n.parent == Some(index.unwrap_or(0)) && *i != 0)
                        .map(|(i, _)| accessible_ref(bus_name, path_for(i)))
                        .collect();
                    Some(make(
                        "a(so)",
                        vec![Value::Array {
                            elem: "(so)".into(),
                            items: children,
                        }],
                    ))
                }
                "GetChildAtIndex" => {
                    let at = call.body.first().and_then(|v| match v {
                        Value::I32(i) => Some(*i),
                        Value::U32(i) => Some(*i as i32),
                        _ => None,
                    })?;
                    let child = children_of(tree, index.unwrap_or(0))
                        .get(at.max(0) as usize)
                        .copied();
                    Some(match child {
                        Some(i) => make("(so)", vec![accessible_ref(bus_name, path_for(i))]),
                        None => error(
                            "org.freedesktop.DBus.Error.InvalidArgs",
                            "child index out of range",
                        ),
                    })
                }
                "GetChildCount" => Some(make(
                    "i",
                    vec![Value::I32(
                        children_of(tree, index.unwrap_or(0)).len() as i32
                    )],
                )),
                "GetInterfaces" => Some(make(
                    "as",
                    vec![Value::Array {
                        elem: "s".into(),
                        items: interfaces_for(node)
                            .iter()
                            .map(|s| Value::Str((*s).into()))
                            .collect(),
                    }],
                )),
                "GetRole" => Some(make("u", vec![Value::U32(node.node.role_id())])),
                "GetRoleName" => Some(make(
                    "s",
                    vec![Value::Str(role_name(&node.node.role).into())],
                )),
                "GetLocalizedRoleName" => Some(make(
                    "s",
                    vec![Value::Str(role_name(&node.node.role).into())],
                )),
                "GetName" => Some(make("s", vec![Value::Str(node.node.label.clone())])),
                "GetDescription" => Some(make(
                    "s",
                    vec![Value::Str(node.node.hint.clone().unwrap_or_default())],
                )),
                "GetParent" => Some(match node.parent {
                    Some(parent) => make("(so)", vec![accessible_ref(bus_name, path_for(parent))]),
                    None => make(
                        "(so)",
                        vec![Value::Struct(vec![
                            Value::Str(String::new()),
                            Value::Path("/org/a11y/atspi/null".into()),
                        ])],
                    ),
                }),
                "GetApplication" => Some(make(
                    "(so)",
                    vec![accessible_ref(bus_name, ROOT_PATH.to_string())],
                )),
                "GetState" => Some(make(
                    "au",
                    vec![Value::Array {
                        elem: "u".into(),
                        items: vec![Value::U32(state_lo(node)), Value::U32(state_hi(node))],
                    }],
                )),
                _ => None,
            }
        }
        COMPONENT_IFACE => {
            let node = node?;
            match member {
                "Contains" => {
                    let x = number(call.body.first());
                    let y = number(call.body.get(1));
                    let [nx, ny, nw, nh] = node.node.rect;
                    let inside = x >= nx && y >= ny && x < nx + nw && y < ny + nh;
                    Some(make("b", vec![Value::Bool(inside)]))
                }
                "GetAccessibleAtPoint" => {
                    let x = number(call.body.first());
                    let y = number(call.body.get(1));
                    let hit = tree
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(_, n)| {
                            let [nx, ny, nw, nh] = n.node.rect;
                            x >= nx && y >= ny && x < nx + nw && y < ny + nh
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(index.unwrap_or(0));
                    Some(make("(so)", vec![accessible_ref(bus_name, path_for(hit))]))
                }
                "GetExtents" => {
                    let [x, y, w, h] = node.node.rect;
                    let _kind = call.body.first();
                    Some(make(
                        "(iiii)",
                        vec![Value::Struct(vec![
                            Value::I32(x.round() as i32),
                            Value::I32(y.round() as i32),
                            Value::I32(w.round() as i32),
                            Value::I32(h.round() as i32),
                        ])],
                    ))
                }
                "GetPosition" => {
                    let [x, y, _, _] = node.node.rect;
                    Some(make(
                        "(ii)",
                        vec![Value::Struct(vec![
                            Value::I32(x.round() as i32),
                            Value::I32(y.round() as i32),
                        ])],
                    ))
                }
                "GetSize" => {
                    let [_, _, w, h] = node.node.rect;
                    Some(make(
                        "(ii)",
                        vec![Value::Struct(vec![
                            Value::I32(w.round() as i32),
                            Value::I32(h.round() as i32),
                        ])],
                    ))
                }
                "GetLayer" => Some(make("u", vec![Value::U32(0)])),
                "GetAlpha" => Some(make("d", vec![Value::F64(1.0)])),
                "GrabFocus" => {
                    queue_point(actions, node);
                    Some(make("b", vec![Value::Bool(true)]))
                }
                _ => None,
            }
        }
        ACTION_IFACE => {
            let node = node?;
            match member {
                "GetActions" => Some(make(
                    "a(sss)",
                    vec![Value::Array {
                        elem: "(sss)".into(),
                        items: action_names(&node.node.role)
                            .iter()
                            .enumerate()
                            .map(|(i, name)| {
                                Value::Struct(vec![
                                    Value::Str((*name).into()),
                                    Value::Str(action_description(name).into()),
                                    Value::Str(if i == 0 { "<Enter>" } else { "" }.into()),
                                ])
                            })
                            .collect(),
                    }],
                )),
                "DoAction" => {
                    queue_point(actions, node);
                    Some(make("b", vec![Value::Bool(true)]))
                }
                "GetActionName" => {
                    let index = number(call.body.first()) as usize;
                    let name = action_names(&node.node.role)
                        .get(index)
                        .copied()
                        .unwrap_or("");
                    Some(make("s", vec![Value::Str(name.into())]))
                }
                "GetActionDescription" => {
                    let index = number(call.body.first()) as usize;
                    let name = action_names(&node.node.role)
                        .get(index)
                        .copied()
                        .unwrap_or("");
                    Some(make("s", vec![Value::Str(action_description(name).into())]))
                }
                "GetKeyBinding" => Some(make(
                    "s",
                    vec![Value::Str(if number(call.body.first()) == 0.0 {
                        "<Enter>".into()
                    } else {
                        String::new()
                    })],
                )),
                _ => None,
            }
        }
        TEXT_IFACE => {
            let node = node?;
            let text = node
                .node
                .value
                .clone()
                .unwrap_or_else(|| node.node.label.clone());
            match member {
                "GetText" => {
                    let start = number(call.body.first()).max(0.0) as usize;
                    let end = number(call.body.get(1)).max(0.0) as usize;
                    let start = start.min(text.len());
                    let end = end.min(text.len()).max(start);
                    Some(make("s", vec![Value::Str(text[start..end].to_string())]))
                }
                "GetCharacterCount" => {
                    Some(make("i", vec![Value::I32(text.chars().count() as i32)]))
                }
                "GetCaretOffset" => Some(make(
                    "i",
                    vec![Value::I32(node.node.caret.unwrap_or(0) as i32)],
                )),
                "GetNSelections" => Some(make(
                    "i",
                    vec![Value::I32(usize::from(node.node.selection.is_some()) as i32)],
                )),
                "GetSelection" => Some(match node.node.selection {
                    Some([start, end]) => make(
                        "(ii)",
                        vec![Value::Struct(vec![
                            Value::I32(start as i32),
                            Value::I32(end as i32),
                        ])],
                    ),
                    None => make(
                        "(ii)",
                        vec![Value::Struct(vec![Value::I32(0), Value::I32(0)])],
                    ),
                }),
                "GetTextAtOffset" => {
                    let offset = number(call.body.first()).max(0.0) as usize;
                    let offset = offset.min(text.len());
                    Some(make(
                        "(sii)",
                        vec![Value::Struct(vec![
                            Value::Str(text[offset..].to_string()),
                            Value::I32(offset as i32),
                            Value::I32(text.len() as i32),
                        ])],
                    ))
                }
                _ => None,
            }
        }
        APPLICATION_IFACE if index.is_none() || index == Some(0) => match member {
            "GetLocale" => Some(make("s", vec![Value::Str(locale())])),
            "GetApplicationBusAddress" => Some(make("s", vec![Value::Str(bus_name.into())])),
            _ => None,
        },
        _ => None,
    }
}

fn children_of(tree: &[FlatNode], parent: usize) -> Vec<usize> {
    tree.iter()
        .enumerate()
        .filter(|(i, n)| *i != 0 && n.parent == Some(parent))
        .map(|(i, _)| i)
        .collect()
}

fn property_value(
    node: Option<&FlatNode>,
    _bus_name: &str,
    _target: &str,
    property: &str,
) -> Option<(&'static str, Value)> {
    let node = node?;
    match property {
        "Name" => Some(("s", Value::Str(node.node.label.clone()))),
        "Description" => Some(("s", Value::Str(node.node.hint.clone().unwrap_or_default()))),
        "Role" => Some(("u", Value::U32(node.node.role_id()))),
        "Value" => Some(("s", Value::Str(node.node.value.clone().unwrap_or_default()))),
        _ => None,
    }
}

fn number(value: Option<&Value>) -> f32 {
    match value {
        Some(Value::I32(v)) => *v as f32,
        Some(Value::U32(v)) => *v as f32,
        Some(Value::I64(v)) => *v as f32,
        Some(Value::U64(v)) => *v as f32,
        Some(Value::F64(v)) => *v as f32,
        _ => 0.0,
    }
}

fn index_for_path(path: &str, len: usize) -> Option<usize> {
    if path == ROOT_PATH {
        return Some(0);
    }
    let suffix = path.strip_prefix(&format!("{ROOT_PATH}/c"))?;
    let index = suffix.parse::<usize>().ok()?;
    if index < len {
        Some(index)
    } else {
        None
    }
}

fn path_for(index: usize) -> String {
    if index == 0 {
        ROOT_PATH.to_string()
    } else {
        format!("{ROOT_PATH}/c{index}")
    }
}

fn accessible_ref(bus_name: &str, path: String) -> Value {
    Value::Struct(vec![Value::Str(bus_name.to_string()), Value::Path(path)])
}

trait RoleId {
    fn role_id(&self) -> u32;
}

impl RoleId for sofuu_ui::a11y::A11yNode {
    fn role_id(&self) -> u32 {
        super::atspi_role(&self.role)
    }
}

fn interfaces_for(node: &FlatNode) -> Vec<&'static str> {
    let mut out = vec![ROOT_IFACE, COMPONENT_IFACE];
    if !action_names(&node.node.role).is_empty() {
        out.push(ACTION_IFACE);
    }
    if matches!(node.node.role.as_str(), "text_field" | "text_area" | "text") {
        out.push(TEXT_IFACE);
    }
    if node.parent.is_none() {
        out.push(APPLICATION_IFACE);
    }
    out
}

fn action_names(role: &str) -> Vec<&'static str> {
    match role {
        "checkbox" | "switch" | "radio" => vec!["toggle"],
        "disclosure" => vec!["expand"],
        "button" | "tab" | "list_item" | "tree_item" | "menu_item" | "link" => vec!["click"],
        _ => Vec::new(),
    }
}

fn action_description(name: &str) -> &'static str {
    match name {
        "click" => "Activate",
        "toggle" => "Toggle",
        "expand" => "Expand or collapse",
        _ => "",
    }
}

fn role_name(role: &str) -> String {
    match role {
        "button" => "push button",
        "text_field" => "text",
        "text_area" => "text",
        "checkbox" => "check box",
        "switch" => "switch",
        "radio" => "radio button",
        "combobox" => "combo box",
        "slider" | "range_slider" => "slider",
        "progress_bar" => "progress bar",
        "list" => "list",
        "list_item" => "list item",
        "table" => "table",
        "image" => "image",
        "text" => "text",
        "separator" => "separator",
        "tab_list" => "page tab list",
        "tab" => "page tab",
        "dialog" => "dialog",
        "root" => "application",
        other => other,
    }
    .to_string()
}

fn state_lo(node: &FlatNode) -> u32 {
    let mut bits = 0u32;
    if node.node.focused {
        bits |= 1 << 12;
    }
    if node.node.focusable {
        bits |= 1 << 11;
    }
    if node.node.enabled {
        bits |= 1 << 8;
        bits |= 1 << 25; // sensitive
    }
    if node.node.rect[2] > 0.0 && node.node.rect[3] > 0.0 {
        bits |= 1 << 26; // showing
        bits |= 1 << 31; // visible
    }
    if matches!(node.node.role.as_str(), "text_field" | "text_area") {
        bits |= 1 << 7; // editable
    }
    if matches!(node.node.role.as_str(), "checkbox" | "switch" | "radio")
        && node.node.value.as_deref() == Some("on")
    {
        bits |= 1 << 4; // checked
    }
    if node.node.role == "disclosure" {
        bits |= 1 << 9; // expandable
        if node.node.value.as_deref() == Some("expanded") {
            bits |= 1 << 10;
        } else {
            bits |= 1 << 5; // collapsed
        }
    }
    bits
}

fn state_hi(node: &FlatNode) -> u32 {
    let mut bits = 0u32;
    if matches!(node.node.role.as_str(), "checkbox" | "switch" | "radio") {
        bits |= 1 << (41 - 32); // checkable
    }
    if node.node.selection.is_some() {
        bits |= 1 << (37 - 32); // selectable text
    }
    bits
}

fn queue_point(actions: &Sender<[f32; 2]>, node: &FlatNode) {
    let [x, y, w, h] = node.node.rect;
    let _ = actions.send([x + w * 0.5, y + h * 0.5]);
}

fn locale() -> String {
    std::env::var("LC_ALL")
        .or_else(|_| std::env::var("LC_MESSAGES"))
        .or_else(|_| std::env::var("LANG"))
        .map(|v| v.split('.').next().unwrap_or("en-US").replace('_', "-"))
        .unwrap_or_else(|_| "en-US".into())
}

fn emit_changes(
    bus: &mut Bus,
    bus_name: &str,
    previous: &[FlatNode],
    current: &[FlatNode],
    serial: &mut u32,
) {
    let focus_before = previous.iter().position(|n| n.node.focused);
    let focus_after = current.iter().position(|n| n.node.focused);
    if focus_before != focus_after {
        for (index, state) in [(focus_before, 0), (focus_after, 1)] {
            if let Some(index) = index {
                *serial += 1;
                let signal = Message::new(dbus::SIGNAL, *serial)
                    .with_field(FIELD_PATH, Value::Path(path_for(index)))
                    .with_field(FIELD_INTERFACE, Value::Str(EVENT_IFACE.into()))
                    .with_field(FIELD_MEMBER, Value::Str("StateChanged".into()))
                    .with_body(
                        "siiva{sv}",
                        vec![
                            Value::Str("focused".into()),
                            Value::I32(state),
                            Value::I32(0),
                            Value::Variant(Box::new(Value::I32(state))),
                            Value::Array {
                                elem: "{sv}".into(),
                                items: Vec::new(),
                            },
                        ],
                    );
                let _ = bus.send(&signal);
            }
        }
    }
    if previous.len() != current.len() {
        *serial += 1;
        let delta = current.len() as i32 - previous.len() as i32;
        let signal = Message::new(dbus::SIGNAL, *serial)
            .with_field(FIELD_PATH, Value::Path(ROOT_PATH.into()))
            .with_field(FIELD_INTERFACE, Value::Str(EVENT_IFACE.into()))
            .with_field(FIELD_MEMBER, Value::Str("ChildrenChanged".into()))
            .with_body(
                "siiva{sv}",
                vec![
                    Value::Str(if delta > 0 { "add" } else { "remove" }.into()),
                    Value::I32(if delta > 0 {
                        previous.len() as i32
                    } else {
                        current.len() as i32
                    }),
                    Value::I32(delta.abs()),
                    Value::Variant(Box::new(Value::I32(0))),
                    Value::Array {
                        elem: "{sv}".into(),
                        items: Vec::new(),
                    },
                ],
            );
        let _ = bus.send(&signal);
    }
    let _ = bus_name;
}

fn introspect_xml() -> String {
    let interfaces = [
        (ROOT_IFACE, "GetChildren", "a(so)"),
        (ROOT_IFACE, "GetChildAtIndex", "i"),
        (ROOT_IFACE, "GetInterfaces", ""),
        (ROOT_IFACE, "GetRole", ""),
        (ROOT_IFACE, "GetName", ""),
        (ROOT_IFACE, "GetParent", ""),
        (COMPONENT_IFACE, "Contains", "iiu"),
        (COMPONENT_IFACE, "GetExtents", "u"),
        (ACTION_IFACE, "DoAction", "i"),
        (TEXT_IFACE, "GetText", "ii"),
        (APPLICATION_IFACE, "GetLocale", ""),
    ];
    let mut xml = String::from(
        "<!DOCTYPE node PUBLIC \"-//freedesktop//DTD D-BUS Object Introspection 1.0//EN\" \
         \"http://www.freedesktop.org/standards/dbus/1.0/introspect.dtd\">\n<node>\n",
    );
    let mut seen = Vec::new();
    for (iface, _, _) in interfaces {
        if seen.contains(&iface) {
            continue;
        }
        seen.push(iface);
        xml.push_str(&format!("  <interface name=\"{iface}\">\n"));
        for (owner, method, args) in interfaces {
            if owner != iface {
                continue;
            }
            xml.push_str(&format!(
                "    <method name=\"{method}\"><arg direction=\"in\" type=\"{args}\"/></method>\n"
            ));
        }
        xml.push_str("  </interface>\n");
    }
    xml.push_str("</node>\n");
    xml
}

/// One D-Bus peer with a read timeout.
struct Bus {
    stream: UnixStream,
    serial: u32,
    buffer: Vec<u8>,
}

impl Bus {
    fn connect(address: &str) -> std::io::Result<Self> {
        let stream = connect_address(address)?;
        stream.set_read_timeout(Some(Duration::from_millis(500)))?;
        let mut bus = Self {
            stream,
            serial: 1,
            buffer: Vec::new(),
        };
        bus.authenticate()?;
        Ok(bus)
    }

    fn authenticate(&mut self) -> std::io::Result<()> {
        let uid = unsafe { libc::geteuid() };
        let identity = uid.to_string();
        let mut hex = String::with_capacity(identity.len() * 2);
        for byte in identity.as_bytes() {
            hex.push_str(&format!("{byte:02x}"));
        }
        self.stream
            .write_all(format!("\0AUTH EXTERNAL {hex}\r\n").as_bytes())?;
        self.stream.flush()?;
        let reply = read_line(&mut self.stream)?;
        if !reply.starts_with("OK") {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!("D-Bus auth rejected: {reply}"),
            ));
        }
        self.stream.write_all(b"BEGIN\r\n")?;
        self.stream.flush()?;
        Ok(())
    }

    fn next_serial(&mut self) -> u32 {
        self.serial = self.serial.wrapping_add(1).max(1);
        self.serial
    }

    fn send(&mut self, message: &Message) -> std::io::Result<()> {
        let mut message = message.clone();
        message.serial = self.next_serial();
        self.stream.write_all(&dbus::encode(&message))?;
        self.stream.flush()
    }

    fn wait_readable(&self, timeout_ms: i32) -> bool {
        use std::os::fd::AsRawFd;
        let mut pfd = libc::pollfd {
            fd: self.stream.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        unsafe { libc::poll(&mut pfd, 1, timeout_ms) > 0 }
    }

    fn read_exact(&mut self, len: usize) -> std::io::Result<()> {
        let mut buf = vec![0u8; len];
        self.stream.read_exact(&mut buf)?;
        self.buffer = buf;
        Ok(())
    }

    fn read_message(&mut self) -> Result<Option<Message>, String> {
        let mut header = [0u8; 16];
        self.stream
            .read_exact(&mut header)
            .map_err(|e| format!("D-Bus read header: {e}"))?;
        let fields_len =
            u32::from_le_bytes([header[12], header[13], header[14], header[15]]) as usize;
        let body_len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        let header_len = align8(24 + fields_len);
        if header_len < 16 {
            return Err("D-Bus header too short".into());
        }
        let mut all = vec![0u8; header_len + body_len];
        all[..16].copy_from_slice(&header);
        self.stream
            .read_exact(&mut all[16..])
            .map_err(|e| format!("D-Bus read frame: {e}"))?;
        dbus::decode(&all)
            .map(Some)
            .ok_or_else(|| "D-Bus decode failed".into())
    }

    fn hello(&mut self) -> Result<String, String> {
        let reply = self
            .call(
                Message::new(METHOD_CALL, 0)
                    .with_field(FIELD_DESTINATION, Value::Str("org.freedesktop.DBus".into()))
                    .with_field(FIELD_PATH, Value::Path("/org/freedesktop/DBus".into()))
                    .with_field(FIELD_INTERFACE, Value::Str("org.freedesktop.DBus".into()))
                    .with_field(FIELD_MEMBER, Value::Str("Hello".into())),
            )
            .ok_or_else(|| "no Hello reply".to_string())?;
        reply
            .body
            .first()
            .and_then(Value::as_str)
            .map(|s| s.to_string())
            .ok_or_else(|| "Hello reply had no bus name".to_string())
    }

    fn call(&mut self, message: Message) -> Option<Message> {
        let serial = self.next_serial();
        let mut message = message;
        message.serial = serial;
        self.stream.write_all(&dbus::encode(&message)).ok()?;
        self.stream.flush().ok()?;
        for _ in 0..64 {
            let Some(reply) = self.read_message().ok()? else {
                continue;
            };
            let reply_serial = reply.field(dbus::FIELD_REPLY_SERIAL).and_then(|v| match v {
                Value::U32(v) => Some(*v),
                _ => None,
            });
            if reply_serial == Some(serial) {
                return Some(reply);
            }
        }
        None
    }
}

fn read_line(stream: &mut UnixStream) -> std::io::Result<String> {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        stream.read_exact(&mut byte)?;
        if byte[0] == b'\n' {
            break;
        }
        if byte[0] != b'\r' {
            line.push(byte[0]);
        }
        if line.len() > 4096 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "D-Bus auth line too long",
            ));
        }
    }
    String::from_utf8(line)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "auth not UTF-8"))
}

fn align8(value: usize) -> usize {
    (value + 7) & !7
}

fn connect_address(address: &str) -> std::io::Result<UnixStream> {
    let mut path = None;
    let mut abstract_name = None;
    let mut runtime = false;
    for part in address.split(',') {
        let part = part.strip_prefix("unix:").unwrap_or(part);
        if let Some(value) = part.strip_prefix("path=") {
            path = Some(percent_decode(value));
        } else if let Some(value) = part.strip_prefix("abstract=") {
            abstract_name = Some(percent_decode(value));
        } else if part == "runtime=yes" {
            runtime = true;
        }
    }
    if let Some(path) = path {
        return UnixStream::connect(path);
    }
    if runtime {
        if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
            return UnixStream::connect(std::path::Path::new(&dir).join("bus"));
        }
    }
    #[cfg(target_os = "linux")]
    if let Some(name) = abstract_name {
        use std::os::linux::net::SocketAddrExt;
        let addr = std::os::unix::net::SocketAddr::from_abstract_name(name.as_bytes())?;
        return UnixStream::connect_addr(&addr);
    }
    let _ = abstract_name;
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "no supported D-Bus address",
    ))
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(value) = u8::from_str_radix(&text[i + 1..i + 3], 16) {
                out.push(value);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(id: &str, role: &str, rect: [f32; 4], parent: Option<usize>) -> FlatNode {
        FlatNode {
            node: sofuu_ui::a11y::A11yNode {
                id: id.into(),
                role: role.into(),
                label: id.into(),
                value: None,
                hint: None,
                rect,
                input_type: None,
                enabled: true,
                focusable: true,
                focused: false,
                caret: None,
                selection: None,
                preedit: None,
                secure: false,
                children: Vec::new(),
            },
            parent,
        }
    }

    #[test]
    fn paths_round_trip_and_reject_out_of_range() {
        assert_eq!(path_for(0), ROOT_PATH);
        assert_eq!(path_for(3), "/org/a11y/atspi/accessible/root/c3");
        assert_eq!(index_for_path(ROOT_PATH, 2), Some(0));
        assert_eq!(
            index_for_path("/org/a11y/atspi/accessible/root/c1", 2),
            Some(1)
        );
        assert_eq!(
            index_for_path("/org/a11y/atspi/accessible/root/c9", 2),
            None
        );
    }

    #[test]
    fn children_follow_parent_links() {
        let tree = vec![
            flat("root", "root", [0.0, 0.0, 300.0, 400.0], None),
            flat("a", "button", [10.0, 10.0, 20.0, 20.0], Some(0)),
            flat("b", "button", [40.0, 10.0, 20.0, 20.0], Some(0)),
        ];
        assert_eq!(children_of(&tree, 0), vec![1, 2]);
    }

    #[test]
    fn component_hit_test_and_state_bits() {
        let tree = vec![
            flat("root", "root", [0.0, 0.0, 300.0, 400.0], None),
            flat("a", "button", [10.0, 10.0, 20.0, 20.0], Some(0)),
        ];
        let call = Message::new(METHOD_CALL, 9)
            .with_field(FIELD_PATH, Value::Path(format!("{ROOT_PATH}/c1")))
            .with_field(FIELD_INTERFACE, Value::Str(COMPONENT_IFACE.into()))
            .with_field(FIELD_MEMBER, Value::Str("Contains".into()))
            .with_body("iiu", vec![Value::I32(15), Value::I32(15), Value::U32(0)]);
        let (tx, _rx) = mpsc::channel();
        let reply = dispatch(&call, &tree, ":1.7", &tx).expect("reply");
        assert_eq!(reply.body[0], Value::Bool(true));
        assert_ne!(state_lo(&tree[1]), 0);
    }

    #[test]
    fn action_call_queues_center_point() {
        let tree = vec![
            flat("root", "root", [0.0, 0.0, 300.0, 400.0], None),
            flat("go", "button", [10.0, 20.0, 30.0, 40.0], Some(0)),
        ];
        let call = Message::new(METHOD_CALL, 9)
            .with_field(FIELD_PATH, Value::Path(format!("{ROOT_PATH}/c1")))
            .with_field(FIELD_INTERFACE, Value::Str(ACTION_IFACE.into()))
            .with_field(FIELD_MEMBER, Value::Str("DoAction".into()))
            .with_body("i", vec![Value::I32(0)]);
        let (tx, rx) = mpsc::channel();
        let reply = dispatch(&call, &tree, ":1.7", &tx).expect("reply");
        assert_eq!(reply.body[0], Value::Bool(true));
        let point = rx.try_recv().expect("queued action");
        assert_eq!(point, [25.0, 40.0]);
    }
}
