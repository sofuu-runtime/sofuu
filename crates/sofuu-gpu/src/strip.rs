//! Pure-Rust emulator control strip shared by the Linux/Windows GPU hosts.
//!
//! macOS gets an AppKit strip, but Wayland/X11 and Win32 have no common native
//! widget toolkit. The strip there is a second `DrawList` rendered through the
//! same GPU pipelines into a reserved band beside the exact device-sized app
//! viewport. It never enters the app `Scene`, audit or capture, so the E6
//! isolation contract is preserved.
//!
//! The layout and hit-testing here are platform-independent and unit-tested on
//! every host; only the window sizing and second viewport are platform code.

use sofuu_ui::draw::{rgba8, DrawList, QuadInstance};
use sofuu_ui::text::{FontFamily, GlyphAtlas, TextStyle};

/// Gap between the exact screen subview and the strip, in logical points.
pub const STRIP_GAP: f32 = 2.0;
/// Expanded strip width, matching the macOS AppKit strip (`kSofuuStripWidth`).
pub const STRIP_WIDTH: f32 = 176.0;
/// Collapsed tab is a small square on the screen edge.
pub const STRIP_COLLAPSED: f32 = 28.0;
/// Minimum strip height, matching `kSofuuStripHeight`. The app viewport keeps
/// its device height; only the surrounding window grows to fit the strip.
pub const STRIP_MIN_HEIGHT: f32 = 404.0;
/// Minimum height reserved for the GPU design panel below the buttons.
pub const STRIP_PANEL_MIN_HEIGHT: f32 = 180.0;

const PAD: f32 = 8.0;
const BUTTON_H: f32 = 26.0;
const BUTTON_GAP: f32 = 5.0;
const HEADER_H: f32 = 30.0;
/// Platform/device summary card under the header.
const SUMMARY_H: f32 = 34.0;

/// Active inspector tab shown in the expanded emulator strip (`UR-6`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StripTab {
    #[default]
    Controls,
    Diagnostics,
    Tree,
}

/// Compact summary of `ui-contract-v1` diagnostics shown inside the strip.
#[derive(Clone, Debug, Default)]
pub struct StripDiagnosticSummary {
    pub errors: usize,
    pub warnings: usize,
    pub first_code: Option<String>,
    pub first_node: Option<String>,
}

/// Compact summary of the active scene tree shown inside the strip.
#[derive(Clone, Debug, Default)]
pub struct StripTreeSummary {
    pub node_count: usize,
    pub selected_id: Option<String>,
    pub selected_rect: Option<[f32; 4]>,
    pub font_summary: String,
}

/// Live state painted into the strip. Kept tiny so it can be rebuilt per frame.
#[derive(Clone, Debug, Default)]
pub struct StripState {
    pub design: bool,
    pub dark: bool,
    pub paused: bool,
    pub bounds: bool,
    pub keyboard: bool,
    pub collapsed: bool,
    pub platform: String,
    pub device: String,
    pub tab: StripTab,
    pub diag_summary: StripDiagnosticSummary,
    pub tree_summary: StripTreeSummary,
}

/// One clickable strip row.
#[derive(Clone, Debug, PartialEq)]
pub struct StripButton {
    pub action: String,
    pub label: String,
    pub rect: [f32; 4],
    pub toggled: bool,
}

/// One frame of strip geometry. `panel` is the logical rect reserved for the
/// GPU design panel, relative to the strip's top-left corner.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StripLayout {
    pub width: f32,
    pub height: f32,
    pub collapsed: bool,
    pub buttons: Vec<StripButton>,
    pub panel: Option<[f32; 4]>,
    /// Bottom of the button stack relative to the strip top. The design panel
    /// starts here, so the host can grow the window to fit it.
    pub content_height: f32,
}

/// A pointer hit inside the strip.
#[derive(Clone, Debug, PartialEq)]
pub enum StripHit {
    Action(String),
    /// `x`/`y` are relative to the panel rect returned by [`StripLayout::panel`].
    Panel {
        x: f32,
        y: f32,
    },
}

impl StripLayout {
    /// Resolve pointer coordinates relative to the strip.
    pub fn hit_test(&self, x: f32, y: f32) -> Option<StripHit> {
        if x < 0.0 || y < 0.0 || x > self.width || y > self.height {
            return None;
        }
        for b in &self.buttons {
            let [bx, by, bw, bh] = b.rect;
            if x >= bx && x <= bx + bw && y >= by && y <= by + bh {
                return Some(StripHit::Action(b.action.clone()));
            }
        }
        if let Some([px, py, pw, ph]) = self.panel {
            if x >= px && x <= px + pw && y >= py && y <= py + ph {
                return Some(StripHit::Panel {
                    x: x - px,
                    y: y - py,
                });
            }
        }
        None
    }

    pub fn action_rect(&self, action: &str) -> Option<[f32; 4]> {
        self.buttons
            .iter()
            .find(|b| b.action == action)
            .map(|b| b.rect)
    }

    /// Panel size in logical points, when design mode reserves one.
    pub fn panel_size(&self) -> Option<[f32; 2]> {
        self.panel.map(|r| [r[2], r[3]])
    }

    /// Panel origin relative to the strip's top-left corner.
    pub fn panel_origin(&self) -> Option<[f32; 2]> {
        self.panel.map(|r| [r[0], r[1]])
    }
}

/// Height the expanded strip needs when the design panel is visible.
///
/// The panel is authoring chrome, so the native window grows instead of
/// dropping runtime buttons or shrinking the panel below its usable minimum.
pub fn expanded_height(app_h: f32, design: bool) -> f32 {
    let base = app_h.max(1.0).max(STRIP_MIN_HEIGHT);
    if !design {
        return base;
    }
    let state = StripState {
        design: true,
        ..StripState::default()
    };
    let measured = layout(STRIP_WIDTH, 10_000.0, &state);
    base.max(measured.content_height + STRIP_PANEL_MIN_HEIGHT + PAD)
}

/// Native window client size for a screen-exact app plus the GPU strip.
///
/// The app viewport stays `app_w × app_h`; the surrounding window grows only
/// enough to hold the strip beside it. A collapsed tab keeps the window height
/// so the simulated screen never moves or scales.
pub fn window_size(app_w: f32, app_h: f32, collapsed: bool, design: bool) -> (f32, f32) {
    let app_w = app_w.max(1.0);
    let strip_w = if collapsed {
        STRIP_COLLAPSED
    } else {
        STRIP_WIDTH
    };
    let height = if collapsed {
        app_h.max(1.0).max(STRIP_MIN_HEIGHT)
    } else {
        expanded_height(app_h, design)
    };
    (app_w + STRIP_GAP + strip_w, height)
}

/// Strip surface rect for a window whose height is already known.
pub fn chrome_rect_for(app_w: f32, window_h: f32, collapsed: bool) -> [f32; 4] {
    let (strip_w, strip_h) = if collapsed {
        (STRIP_COLLAPSED, STRIP_COLLAPSED)
    } else {
        (STRIP_WIDTH, window_h.max(1.0))
    };
    [app_w.max(1.0) + STRIP_GAP, 0.0, strip_w, strip_h]
}

/// Strip surface rect in window coordinates (logical points, top-left origin).
///
/// Expanded: the full-height band to the right of the app viewport. Collapsed:
/// a 28×28 tab pinned to the top-right corner of the app viewport.
pub fn chrome_rect(app_w: f32, app_h: f32, collapsed: bool) -> [f32; 4] {
    let (_, win_h) = window_size(app_w, app_h, collapsed, false);
    chrome_rect_for(app_w, win_h, collapsed)
}

/// Build the strip geometry for one window size. `height` is the full window
/// height; `width` is already collapsed/expanded by the caller.
pub fn layout(width: f32, height: f32, state: &StripState) -> StripLayout {
    let width = width.max(1.0);
    let height = height.max(1.0);
    if state.collapsed {
        return StripLayout {
            width: STRIP_COLLAPSED,
            height: STRIP_COLLAPSED,
            collapsed: true,
            buttons: vec![StripButton {
                action: "expand".to_string(),
                label: "»".to_string(),
                rect: [0.0, 0.0, STRIP_COLLAPSED, STRIP_COLLAPSED],
                toggled: false,
            }],
            panel: None,
            content_height: STRIP_COLLAPSED,
        };
    }

    let mut buttons = Vec::with_capacity(12);
    let mut y = HEADER_H + SUMMARY_H + 8.0;

    // Clickable Controls | Diags | Tree tab bar (`UR-6`).
    let tab_gap = 3.0;
    let tab_w = ((width - PAD * 2.0) - tab_gap * 2.0) / 3.0;
    let tab_h = 20.0;
    for (ti, (action, label, active)) in [
        ("tab:controls", "Ctrl", state.tab == StripTab::Controls),
        ("tab:diags", "Diag", state.tab == StripTab::Diagnostics),
        ("tab:tree", "Tree", state.tab == StripTab::Tree),
    ]
    .into_iter()
    .enumerate()
    {
        buttons.push(StripButton {
            action: action.to_string(),
            label: label.to_string(),
            rect: [PAD + ti as f32 * (tab_w + tab_gap), y, tab_w, tab_h],
            toggled: active,
        });
    }
    y += tab_h + BUTTON_GAP;

    let mut push = |action: &str, label: &str, toggled: bool, y: &mut f32| {
        let rect = [PAD, *y, width - PAD * 2.0, BUTTON_H];
        buttons.push(StripButton {
            action: action.to_string(),
            label: label.to_string(),
            rect,
            toggled,
        });
        *y += BUTTON_H + BUTTON_GAP;
    };

    if state.tab == StripTab::Controls {
        push(
            "design:toggle",
            if state.design { "Design on" } else { "Design" },
            state.design,
            &mut y,
        );
        if state.design {
            push("design:save", "Save", false, &mut y);
            push("design:undo", "Undo", false, &mut y);
            push("design:redo", "Redo", false, &mut y);
            push("design:grid", "Grid", false, &mut y);
            push("design:snap", "Snap", false, &mut y);
        }
        push(
            "theme:toggle",
            if state.dark { "Light" } else { "Dark" },
            false,
            &mut y,
        );
        push("rotate", "Rotate", false, &mut y);
        push(
            "keyboard:toggle",
            if state.keyboard {
                "Keys on"
            } else {
                "Keyboard"
            },
            state.keyboard,
            &mut y,
        );
        push(
            "bounds:toggle",
            if state.bounds { "Bounds on" } else { "Bounds" },
            state.bounds,
            &mut y,
        );
        push("snapshot", "Snapshot", false, &mut y);
        push(
            if state.paused { "resume" } else { "pause" },
            if state.paused { "Resume" } else { "Pause" },
            state.paused,
            &mut y,
        );
        push("step", "Step", false, &mut y);
    }

    // Collapse stays pinned to the header row so it never scrolls away.
    buttons.push(StripButton {
        action: "collapse".to_string(),
        label: "»".to_string(),
        rect: [width - PAD - 22.0, 4.0, 22.0, 22.0],
        toggled: false,
    });

    let content_height = y;
    let panel = if state.design && height - y >= STRIP_PANEL_MIN_HEIGHT {
        Some([PAD, y, width - PAD * 2.0, height - y - PAD])
    } else {
        None
    };

    StripLayout {
        width,
        height,
        collapsed: false,
        buttons,
        panel,
        content_height,
    }
}

/// Paint the strip chrome into `dl` and return the geometry used for hit-testing.
///
/// `dl` is reset to the strip viewport; the caller renders it into the strip
/// viewport of the shared window, never over the app viewport. The explicit
/// height matters when the window is taller than the collapsed tab.
pub fn paint_sized(
    atlas: &GlyphAtlas,
    dl: &mut DrawList,
    state: &StripState,
    width: f32,
    height: f32,
) -> StripLayout {
    let width = width.max(1.0);
    let height = height.max(1.0);
    let layout = layout(width, height, state);
    dl.reset([layout.width, layout.height]);

    let (bg, panel_bg, text, muted, border, accent) = if state.dark {
        (
            rgba8(24, 24, 27, 255),
            rgba8(18, 18, 21, 255),
            rgba8(244, 244, 245, 255),
            rgba8(161, 161, 170, 255),
            rgba8(63, 63, 70, 255),
            rgba8(245, 158, 11, 255),
        )
    } else {
        (
            rgba8(250, 250, 250, 255),
            rgba8(241, 241, 243, 255),
            rgba8(24, 24, 27, 255),
            rgba8(113, 113, 122, 255),
            rgba8(212, 212, 216, 255),
            rgba8(180, 83, 9, 255),
        )
    };

    fn quad(dl: &mut DrawList, rect: [f32; 4], fill: u32, border_color: u32, radius: f32) {
        dl.push_quad(QuadInstance {
            rect,
            radii: [radius; 4],
            color_top: fill,
            color_bottom: fill,
            border_color,
            params: [if border_color != 0 { 1.0 } else { 0.0 }, 0.0, 0.0, 1.0],
            ..QuadInstance::default()
        });
    }

    quad(dl, [0.0, 0.0, layout.width, layout.height], bg, 0, 0.0);
    if layout.collapsed {
        quad(dl, layout.buttons[0].rect, panel_bg, border, 6.0);
    } else {
        // Header chip.
        quad(dl, [PAD, 6.0, 44.0, 20.0], panel_bg, border, 5.0);
        // Platform/device summary.
        quad(
            dl,
            [PAD, HEADER_H + 2.0, layout.width - PAD * 2.0, SUMMARY_H],
            panel_bg,
            border,
            6.0,
        );
        for b in &layout.buttons {
            let fill = if b.toggled { accent } else { panel_bg };
            let ink = if b.toggled { bg } else { text };
            quad(dl, b.rect, fill, border, 6.0);
            let style = TextStyle::new(11.0, FontFamily::Mono, 600);
            let (tw, th) = atlas.measure_styled(&b.label, style);
            let tx = b.rect[0] + (b.rect[2] - tw).max(0.0) * 0.5;
            let ty = b.rect[1] + (b.rect[3] - th).max(0.0) * 0.5;
            atlas.layout_dl_styled(&b.label, tx, ty, style, ink, None, dl);
        }
        if let Some([px, py, pw, ph]) = layout.panel {
            quad(dl, [px, py, pw, ph], panel_bg, border, 8.0);
        }
    }

    if layout.collapsed {
        let b = &layout.buttons[0];
        let style = TextStyle::new(13.0, FontFamily::Mono, 700);
        let (tw, th) = atlas.measure_styled(&b.label, style);
        atlas.layout_dl_styled(
            &b.label,
            b.rect[0] + (b.rect[2] - tw) * 0.5,
            b.rect[1] + (b.rect[3] - th) * 0.5,
            style,
            text,
            None,
            dl,
        );
    } else {
        let style = TextStyle::new(11.0, FontFamily::Mono, 700);
        atlas.layout_dl_styled("EMU", PAD + 9.0, 8.0, style, muted, None, dl);
        atlas.layout_dl_styled(
            &compact(&state.platform),
            8.0 + PAD,
            HEADER_H + 8.0,
            TextStyle::new(11.0, FontFamily::Mono, 600),
            text,
            None,
            dl,
        );
        atlas.layout_dl_styled(
            &compact(&state.device),
            8.0 + PAD,
            HEADER_H + 22.0,
            TextStyle::new(9.5, FontFamily::Mono, 400),
            muted,
            None,
            dl,
        );

        // Active tab body when `Diagnostics` or `Tree` is selected (`UR-6`).
        if state.tab != StripTab::Controls && layout.height - layout.content_height >= 96.0 {
            let body_y = layout.content_height + 2.0;
            let body_h = (layout.height - body_y - 72.0).max(60.0);
            quad(
                dl,
                [PAD, body_y, layout.width - PAD * 2.0, body_h],
                panel_bg,
                border,
                6.0,
            );
            let lines: Vec<String> = match state.tab {
                StripTab::Diagnostics => vec![
                    format!("Errors:   {}", state.diag_summary.errors),
                    format!("Warnings: {}", state.diag_summary.warnings),
                    state
                        .diag_summary
                        .first_code
                        .clone()
                        .unwrap_or_else(|| "No active issues".into()),
                    state
                        .diag_summary
                        .first_node
                        .clone()
                        .map(|n| format!("node: {n}"))
                        .unwrap_or_default(),
                ],
                StripTab::Tree => vec![
                    format!("Nodes: {}", state.tree_summary.node_count),
                    state
                        .tree_summary
                        .selected_id
                        .clone()
                        .map(|id| format!("sel: {id}"))
                        .unwrap_or_else(|| "sel: (none)".into()),
                    state
                        .tree_summary
                        .selected_rect
                        .map(|r| format!("{:.0},{:.0} {:.0}x{:.0}", r[0], r[1], r[2], r[3]))
                        .unwrap_or_default(),
                    if state.tree_summary.font_summary.is_empty() {
                        "Geist Sans / Mono".into()
                    } else {
                        state.tree_summary.font_summary.clone()
                    },
                ],
                StripTab::Controls => Vec::new(),
            };
            for (li, line) in lines.iter().filter(|l| !l.is_empty()).enumerate() {
                atlas.layout_dl_styled(
                    &compact(line),
                    PAD + 7.0,
                    body_y + 8.0 + li as f32 * 16.0,
                    TextStyle::new(9.5, FontFamily::Mono, if li == 0 { 600 } else { 400 }),
                    if li == 0 { text } else { muted },
                    None,
                    dl,
                );
            }
        }

        // Compact status readout in the bottom region so expanded strips never
        // show a dead empty void (`UR-6`: diagnostics count + tree/font summary).
        let footer_h = 56.0;
        if layout.panel.is_none() && layout.height - layout.content_height >= footer_h + PAD * 2.0 {
            let fy = layout.height - footer_h - PAD;
            quad(
                dl,
                [PAD, fy, layout.width - PAD * 2.0, footer_h],
                panel_bg,
                border,
                6.0,
            );
            let diag_line = match &state.diag_summary.first_code {
                Some(code) => format!(
                    "E:{} W:{} {}",
                    state.diag_summary.errors, state.diag_summary.warnings, code
                ),
                None => format!(
                    "E:{} W:{} OK",
                    state.diag_summary.errors, state.diag_summary.warnings
                ),
            };
            let diag_color = if state.diag_summary.errors > 0 {
                rgba8(239, 68, 68, 255)
            } else if state.diag_summary.warnings > 0 {
                accent
            } else {
                muted
            };
            atlas.layout_dl_styled(
                &compact(&diag_line),
                PAD + 7.0,
                fy + 8.0,
                TextStyle::new(9.5, FontFamily::Mono, 600),
                diag_color,
                None,
                dl,
            );
            let tree_line = if let Some(sel) = &state.tree_summary.selected_id {
                format!("N:{} sel:{sel}", state.tree_summary.node_count)
            } else {
                format!("nodes:{}", state.tree_summary.node_count)
            };
            atlas.layout_dl_styled(
                &compact(&tree_line),
                PAD + 7.0,
                fy + 24.0,
                TextStyle::new(9.0, FontFamily::Mono, 400),
                text,
                None,
                dl,
            );
            let font_line = if state.tree_summary.font_summary.is_empty() {
                "svg:on pipeline:9"
            } else {
                state.tree_summary.font_summary.as_str()
            };
            atlas.layout_dl_styled(
                &compact(font_line),
                PAD + 7.0,
                fy + 38.0,
                TextStyle::new(9.0, FontFamily::Mono, 400),
                muted,
                None,
                dl,
            );
        }
    }

    layout
}

fn compact(label: &str) -> String {
    if label.chars().count() <= 22 {
        return label.to_string();
    }
    let mut out: String = label.chars().take(21).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> StripState {
        StripState {
            platform: "android".into(),
            device: "sofuu-phone-411".into(),
            ..StripState::default()
        }
    }

    #[test]
    fn expanded_layout_exposes_core_actions() {
        let l = layout(STRIP_WIDTH, 900.0, &state());
        for action in [
            "design:toggle",
            "theme:toggle",
            "rotate",
            "keyboard:toggle",
            "bounds:toggle",
            "snapshot",
            "pause",
            "step",
            "collapse",
        ] {
            assert!(l.action_rect(action).is_some(), "missing {action}");
        }
        assert!(l.action_rect("step").is_some());
        assert_eq!(l.buttons.len(), 12);
        assert!(l.action_rect("tab:controls").is_some());
        assert!(l.action_rect("tab:diags").is_some());
        assert!(l.action_rect("tab:tree").is_some());
        assert!(l.panel.is_none());
    }

    #[test]
    fn centers_hit_their_actions_and_outside_is_none() {
        let l = layout(STRIP_WIDTH, 900.0, &state());
        for b in &l.buttons {
            let cx = b.rect[0] + b.rect[2] * 0.5;
            let cy = b.rect[1] + b.rect[3] * 0.5;
            assert_eq!(
                l.hit_test(cx, cy),
                Some(StripHit::Action(b.action.clone())),
                "{}",
                b.action
            );
        }
        assert_eq!(l.hit_test(-1.0, 10.0), None);
        assert_eq!(l.hit_test(STRIP_WIDTH + 1.0, 10.0), None);
        assert_eq!(l.hit_test(10.0, 900.0 + 1.0), None);
    }

    #[test]
    fn design_mode_reserves_a_panel_and_routes_panel_points() {
        let mut s = state();
        s.design = true;
        let l = layout(STRIP_WIDTH, 900.0, &s);
        let panel = l.panel.expect("design panel");
        assert!(panel[3] >= STRIP_PANEL_MIN_HEIGHT);
        assert!(l.action_rect("design:save").is_some());
        let hit = l
            .hit_test(panel[0] + 12.0, panel[1] + 18.0)
            .expect("panel hit");
        assert_eq!(hit, StripHit::Panel { x: 12.0, y: 18.0 });
    }

    #[test]
    fn strip_paints_diagnostics_and_tree_summary_in_footer() {
        let atlas = GlyphAtlas::builtin();
        let mut dl = DrawList::new();
        let mut s = state();
        s.diag_summary = StripDiagnosticSummary {
            errors: 1,
            warnings: 2,
            first_code: Some("E_UI_TEXT_NO_INK".into()),
            first_node: Some("title".into()),
        };
        s.tree_summary = StripTreeSummary {
            node_count: 18,
            selected_id: Some("hero".into()),
            selected_rect: Some([0.0, 0.0, 100.0, 40.0]),
            font_summary: "Geist Sans 14px".into(),
        };
        let (base_quads, base_glyphs) = {
            let mut bdl = DrawList::new();
            paint_sized(&atlas, &mut bdl, &state(), STRIP_WIDTH, 900.0);
            (bdl.quads.len(), bdl.glyphs.len())
        };
        let _ = paint_sized(&atlas, &mut dl, &s, STRIP_WIDTH, 900.0);
        assert_eq!(
            dl.quads.len(),
            base_quads,
            "footer status card is always rendered in tall expanded strips"
        );
        assert!(
            dl.glyphs.len() > base_glyphs,
            "populated diagnostic/tree/font summary should emit more glyphs ({} vs {})",
            dl.glyphs.len(),
            base_glyphs
        );
    }

    #[test]
    fn a_short_screen_still_gets_the_full_height_strip() {
        // A 320-point-tall device is shorter than the strip; the window grows.
        let (w, h) = window_size(411.0, 320.0, false, false);
        assert_eq!(w, 411.0 + STRIP_GAP + STRIP_WIDTH);
        assert_eq!(h, STRIP_MIN_HEIGHT);
        let rect = chrome_rect_for(411.0, h, false);
        assert_eq!(rect, [413.0, 0.0, STRIP_WIDTH, STRIP_MIN_HEIGHT]);
        let l = paint_sized(
            &GlyphAtlas::builtin(),
            &mut DrawList::new(),
            &state(),
            rect[2],
            rect[3],
        );
        assert!(!l.buttons.is_empty());
    }

    #[test]
    fn design_mode_grows_the_window_until_the_panel_fits() {
        let mut s = state();
        s.design = true;
        let h = expanded_height(320.0, true);
        assert!(h > STRIP_MIN_HEIGHT);
        let (_, native_h) = window_size(411.0, 320.0, false, true);
        assert_eq!(native_h, h);
        let rect = chrome_rect_for(411.0, h, false);
        let l = paint_sized(
            &GlyphAtlas::builtin(),
            &mut DrawList::new(),
            &s,
            rect[2],
            rect[3],
        );
        let panel = l.panel.expect("design panel fits after growth");
        assert!(panel[3] >= STRIP_PANEL_MIN_HEIGHT);
    }

    #[test]
    fn collapsed_window_keeps_height_and_shrinks_to_a_tab() {
        let (w, h) = window_size(411.0, 914.0, true, false);
        assert_eq!(w, 411.0 + STRIP_GAP + STRIP_COLLAPSED);
        assert_eq!(h, 914.0);
        assert_eq!(
            chrome_rect(411.0, 914.0, true),
            [413.0, 0.0, STRIP_COLLAPSED, STRIP_COLLAPSED]
        );
    }

    #[test]
    fn collapsed_tab_only_expands() {
        let mut s = state();
        s.collapsed = true;
        let l = layout(STRIP_WIDTH, 900.0, &s);
        assert_eq!(l.buttons.len(), 1);
        assert_eq!(l.action_rect("expand"), Some([0.0, 0.0, 28.0, 28.0]));
        assert_eq!(
            l.hit_test(14.0, 14.0),
            Some(StripHit::Action("expand".into()))
        );
        assert!(l.panel.is_none());
    }

    #[test]
    fn paint_emits_background_buttons_and_glyphs() {
        let atlas = GlyphAtlas::builtin();
        let mut dl = DrawList::new();
        let l = paint_sized(&atlas, &mut dl, &state(), STRIP_WIDTH, 900.0);
        assert!(!dl.quads.is_empty());
        assert!(!dl.glyphs.is_empty());
        assert!(dl.quads.len() >= l.buttons.len() + 3);
        assert!(dl.glyphs.iter().all(|g| g.flags & 1 == 0));
    }

    #[test]
    fn pause_and_resume_swap_the_action_without_changing_the_row() {
        let mut s = state();
        let a = layout(STRIP_WIDTH, 900.0, &s);
        s.paused = true;
        let b = layout(STRIP_WIDTH, 900.0, &s);
        assert!(a.action_rect("pause").is_some());
        assert!(b.action_rect("resume").is_some());
        let row_a = a.action_rect("pause").unwrap();
        let row_b = b.action_rect("resume").unwrap();
        assert_eq!(row_a, row_b);
    }
}
