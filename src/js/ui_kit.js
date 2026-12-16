/* src/js/ui_kit.js — Tier-2 composable app widgets (`sofuu.uiKit`).
 *
 * Thin execution-layer wrapper over the pure-Rust builders in
 * `sofuu-ui/src/kit/`. Every widget's layout, tokens, composition and
 * state live in Rust; this file only forwards an object literal, adopts the
 * returned Scene IR node, and wires the call site's callbacks to the child ids
 * the Rust builder reports in `handles`.
 *
 * The public API is unchanged from the previous JS implementation, so
 * `examples/ui_kit_gallery.js` and existing apps keep working.
 */
(function () {
  'use strict';

  var g = (typeof globalThis !== 'undefined') ? globalThis : this;
  var sofuu = g.sofuu;
  if (!sofuu || !sofuu.ui) return;
  var u = sofuu.ui;
  if (sofuu.uiKit && sofuu.uiKit._loaded) return;

  var kit = {};
  kit._loaded = true;
  /** Global density for every later widget: 'compact' | 'default' | 'comfortable'. */
  kit.density = null;

  function unwrap(x) {
    if (!x) return null;
    if (typeof x.toNode === 'function') return x.toNode();
    return x;
  }

  function merge(base, extra) {
    var out = {};
    var k;
    for (k in base) if (Object.prototype.hasOwnProperty.call(base, k)) out[k] = base[k];
    if (extra) {
      for (k in extra) if (Object.prototype.hasOwnProperty.call(extra, k)) out[k] = extra[k];
    }
    return out;
  }

  function build(widget, props) {
    if (kit.density && props && props.density === undefined) {
      props = merge(props, { density: kit.density });
    }
    var fn = g.__sofuu_ui_kit_build;
    if (typeof fn !== 'function') {
      var missing = new Error(
        'E_KIT_UNAVAILABLE: __sofuu_ui_kit_build is not installed (run with --ui or an embedded libsofuu)'
      );
      missing.code = 'E_KIT_UNAVAILABLE';
      throw missing;
    }
    var theme = (typeof u.theme === 'function') ? u.theme() : 'light';
    var raw = fn(widget, JSON.stringify(props || {}), theme);
    var out = JSON.parse(raw);
    if (out && out.error) {
      var err = new Error(out.error.message || out.error.code);
      err.code = out.error.code;
      throw err;
    }
    return out;
  }

  function adopt(widget, props, handlers) {
    var out = build(widget, props);
    return u.adopt(out.node, handlers || {});
  }

  /* Bind the pure-Rust-reported child ids to a flat callback spec:
   *   { click, select, change, dismiss } — each `(index, ev)`.
   * This is the only place the JS layer learns internal child ids; nothing
   * here composes or lays out a widget. */
  function adoptNamed(widget, props, spec) {
    var out = build(widget, props);
    var handlers = {};
    (out.handles || []).forEach(function (h) {
      var fn = spec && spec[h.event];
      if (typeof fn !== 'function') return;
      var key = h.event === 'select' ? 'onSelect'
        : h.event === 'change' ? 'onChange' : 'onClick';
      var hh = {};
      hh[key] = function (ev) { fn(h.index, ev); };
      /* Pressable rows report a plain `click`; there is no engine event for
       * "this sidebar row was selected". Route the click through the handle's
       * semantic callback so one code path serves both event families. */
      if (key !== 'onClick') hh.onClick = function (ev) { fn(h.index, ev); };
      handlers[h.id] = hh;
    });
    return u.adopt(out.node, handlers);
  }

  /* Item-level handlers live under whichever list the widget takes
   * (`actions`, `items`, `links`). Resolve the function first so a handler
   * that returns undefined does not fall through to the widget-level
   * `onClick` and fire twice. */
  function itemClick(o, i) {
    var lists = [o.actions, o.items, o.links, o.tags];
    for (var n = 0; n < lists.length; n++) {
      var item = lists[n] && i !== undefined ? lists[n][i] : null;
      if (item && typeof item.onClick === 'function') return item.onClick;
    }
    return null;
  }

  function actionSpec(o) {
    return {
      click: function (i, ev) {
        var fn = itemClick(o, i);
        if (fn) return fn(ev);
        if (typeof o.onClick === 'function') return o.onClick(i, ev);
      },
      select: function (i, ev) { if (o.onSelect) o.onSelect(i, ev); },
      change: function (i, ev) { if (o.onChange) o.onChange(i, ev); },
      dismiss: function (_i, ev) { if (o.onDismiss) o.onDismiss(ev); },
    };
  }

  function actionsOf(actions) {
    return (actions || []).map(function (a) {
      return {
        label: a.label, tone: a.tone, width: a.width, icon: a.icon,
        onClick: a.onClick,
      };
    });
  }

  /* Uniform catalog constructor: `(id, bodyOrProps, opts)`.
   * A string/array second argument becomes the component's body; an object
   * is merged as props. Callbacks ride the generic `actionSpec`. */
  function make(widget, bodyKey) {
    return function (id, value, opts) {
      var o = opts || {};
      var p = merge({ id: id }, o);
      if (value !== undefined && value !== null) {
        if (typeof value === 'string' || Array.isArray(value)) {
          p[bodyKey || 'body'] = bodyOf(value);
        } else if (typeof value === 'object') {
          p = merge(p, value);
          /* `kit.Field(id, { label, onChange })` passes its options in the
           * second slot because the widget has no positional body. Treat that
           * object as callbacks too, or every handler on a no-body widget is
           * silently dropped. */
          if (!opts) o = value;
        }
      }
      if (o.actions) p.actions = actionsOf(o.actions);
      return adoptNamed(widget, p, actionSpec(o));
    };
  }

  function bodyOf(body) {
    if (Array.isArray(body)) return body.map(unwrap).filter(Boolean);
    return unwrap(body);
  }

  /* ── Card ──────────────────────────────────────────────────────── */
  kit.Card = function (id, body, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.body = bodyOf(body);
    return adopt('card', p, {});
  };

  /* ── ListTile ──────────────────────────────────────────────────── */
  kit.ListTile = function (id, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.leading = unwrap(o.leading);
    p.trailing = unwrap(o.trailing);
    var handlers = {};
    handlers[id] = { onClick: o.onClick };
    return adopt('list_tile', p, handlers);
  };

  /* ── Badge ─────────────────────────────────────────────────────── */
  kit.Badge = function (id, text, opts) {
    var p = merge({ id: id }, opts || {});
    p.text = String(text === undefined || text === null ? '' : text);
    return adopt('badge', p, {});
  };

  /* ── Chip ──────────────────────────────────────────────────────── */
  kit.Chip = function (id, text, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.text = String(text === undefined || text === null ? '' : text);
    var handlers = {};
    handlers[id] = { onClick: o.onClick };
    return adopt('chip', p, handlers);
  };

  /* ── Avatar ────────────────────────────────────────────────────── */
  kit.Avatar = function (id, opts) {
    return adopt('avatar', merge({ id: id }, opts || {}), {});
  };

  /* ── Dialog ────────────────────────────────────────────────────── */
  kit.Dialog = function (id, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.body = bodyOf(o.body);
    p.actions = actionsOf(o.actions);
    return adoptNamed('dialog', p, merge(actionSpec(o), {
      dismiss: function (_i, ev) { if (o.onDismiss) o.onDismiss(ev); },
    }));
  };

  /* ── Toast ─────────────────────────────────────────────────────── */
  kit.Toast = function (id, text, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.text = String(text === undefined || text === null ? '' : text);
    var n = adoptNamed('toast', p, actionSpec(o));
    if (o.duration !== undefined && typeof setTimeout === 'function' && n.toNode().visible) {
      setTimeout(function () { n.setVisible(false); }, Math.max(0, Number(o.duration)));
    }
    return n;
  };

  /* ── Sheet / bottom sheet ──────────────────────────────────────── */
  kit.Sheet = function (id, body, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.body = bodyOf(body);
    return adoptNamed('sheet', p, actionSpec(o));
  };

  /* ── Accordion ─────────────────────────────────────────────────── */
  kit.Accordion = function (id, items, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.items = (items || []).map(function (it) {
      return {
        title: it.title,
        open: !!it.open,
        body: bodyOf(it.body),
      };
    });
    var handlers = {};
    (items || []).forEach(function (it, i) {
      handlers[id + '_item' + i] = { onChange: it.onChange };
    });
    return adopt('accordion', p, handlers);
  };

  /* ── Bottom navigation ─────────────────────────────────────────── */
  kit.BottomNav = function (id, items, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.items = (items || []).map(function (it) {
      return { icon: it.icon, label: it.label };
    });
    return adoptNamed('bottom_nav', p, {
      select: function (i, ev) { if (o.onChange) o.onChange(i, items[i], ev); },
    });
  };

  /* ── Sidebar ───────────────────────────────────────────────────── */
  kit.Sidebar = function (id, items, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.items = (items || []).map(function (it) {
      return {
        icon: it.icon,
        label: it.label,
        active: !!it.active,
        badge: unwrap(it.badge),
      };
    });
    if (o.active !== undefined) {
      p.active = o.active;
    } else {
      (items || []).forEach(function (it, i) { if (it.active) p.active = i; });
    }
    return adoptNamed('sidebar', p, {
      select: function (i, ev) { if (o.onSelect) o.onSelect(i, items[i], ev); },
    });
  };

  /* ── AppBar ────────────────────────────────────────────────────── */
  kit.AppBar = function (id, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.leading = unwrap(o.leading);
    p.actions = (o.actions || []).map(unwrap).filter(Boolean);
    var handlers = {};
    handlers[id + '_back'] = { onClick: o.onBack };
    return adopt('app_bar', p, handlers);
  };

  /* ── Checkbox / Radio ──────────────────────────────────────────── */
  kit.Checkbox = function (id, labelText, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.label = labelText;
    var handlers = {};
    handlers[id] = { onChange: o.onChange };
    return adopt('checkbox', p, handlers);
  };

  kit.Radio = function (id, labelText, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.label = labelText;
    var handlers = {};
    handlers[id] = { onChange: o.onChange };
    return adopt('radio', p, handlers);
  };

  /* ── Slider ────────────────────────────────────────────────────── */
  kit.Slider = function (id, opts) {
    var o = opts || {};
    var handlers = {};
    handlers[id] = { onChange: o.onChange };
    return adopt('slider', merge({ id: id }, o), handlers);
  };

  kit.RangeSlider = function (id, opts) {
    var o = opts || {};
    var handlers = {};
    handlers[id] = { onChange: o.onChange };
    return adopt('range_slider', merge({ id: id }, o), handlers);
  };

  /* ── Progress ──────────────────────────────────────────────────── */
  kit.Progress = function (id, opts) {
    return adopt('progress', merge({ id: id }, opts || {}), {});
  };

  /* Indeterminate spinner: a circular ring that sweeps while mounted. */
  kit.Spinner = function (id, opts) {
    var o = opts || {};
    return adopt('spinner', {
      id: id,
      tone: o.tone || 'info',
      size: o.size || 24,
    }, {});
  };

  /* ── Select (dropdown) ─────────────────────────────────────────── */
  kit.Select = function (id, options, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.options = (options || []).map(function (it) {
      return { label: it.label, value: it.value };
    });
    p.active = o.active;
    var handlers = {};
    handlers[id] = { onChange: o.onChange };
    return adopt('select', p, handlers);
  };

  /* ── Skeleton ──────────────────────────────────────────────────── */
  kit.Skeleton = function (id, opts) {
    return adopt('skeleton', merge({ id: id }, opts || {}), {});
  };

  /* ── AdaptiveShell ─────────────────────────────────────────────── */
  kit.breakpoint = function (width) {
    var w = Number(width || 0);
    if (w < 680) return 'mobile';
    if (w < 1080) return 'tablet';
    return 'desktop';
  };

  kit.AdaptiveShell = function (id, opts) {
    var o = opts || {};
    var p = merge({ id: id }, o);
    p.mode = o.mode || kit.breakpoint(o.width);
    p.appBar = unwrap(o.appBar);
    p.body = bodyOf(o.body);
    p.bottomNav = unwrap(o.bottomNav);
    p.rail = unwrap(o.rail);
    p.sidebar = unwrap(o.sidebar);
    p.actions = (o.actions || []).map(unwrap).filter(Boolean);
    var handlers = {};
    handlers[id + '_appbar_back'] = { onClick: o.onBack };
    (o.tabs || []).forEach(function (t, i) {
      handlers[id + '_rail_item' + i] = {
        onClick: function (ev) { if (o.onSelect) o.onSelect(i, t, ev); },
      };
    });
    (o.nav || []).forEach(function (it, i) {
      handlers[id + '_side_item' + i] = {
        onClick: function (ev) { if (o.onSelect) o.onSelect(i, it, ev); },
      };
    });
    return adopt('adaptive_shell', p, handlers);
  };

  /* ── Typography & content ──────────────────────────────────────── */
  kit.Heading = make('heading', 'title');
  kit.Section = make('section', 'body');
  kit.Label = make('label', 'text');
  kit.Caption = make('caption', 'text');
  kit.CodeText = make('code_text', 'text');
  kit.Kbd = make('kbd', 'text');
  kit.Blockquote = make('blockquote', 'text');
  kit.Callout = make('callout', 'text');

  /* ── Layout ────────────────────────────────────────────────────── */
  kit.Page = make('page', 'body');
  kit.Cluster = make('cluster', 'items');
  kit.SplitPane = make('split_pane');
  kit.StickyHeader = make('sticky_header', 'body');

  /* ── kit-r2-ai-desktop ─────────────────────────────────────────── */
  kit.TagInput = make('tag_input', 'tags');
  kit.ColorPicker = make('color_picker', 'colors');
  kit.TimePicker = make('time_picker');
  kit.DatePicker = make('date_picker');
  kit.Autocomplete = make('autocomplete', 'suggestions');
  kit.Combobox = make('combobox', 'options');
  kit.InlineEdit = make('inline_edit');
  kit.Fieldset = make('fieldset', 'body');
  kit.MaskedInput = make('masked_input');
  kit.Form = make('form', 'body');
  kit.Transfer = make('transfer');
  kit.Cascader = make('cascader', 'columns');
  kit.StepperField = make('stepper_field');
  kit.FilterGroup = make('filter_group', 'options');
  kit.CurrencyField = make('currency_field');
  kit.PhoneField = make('phone_field');
  kit.UrlField = make('url_field');
  kit.DateRangePicker = make('date_range_picker');
  kit.AutosaveField = make('autosave_field');
  kit.MultiSelect = make('multi_select', 'options');
  kit.IconPicker = make('icon_picker', 'icons');
  kit.SplitButton = make('split_button');
  kit.Fab = make('fab');
  kit.TriStateCheckbox = make('tri_state_checkbox');
  kit.Link = make('link');
  kit.CopyButton = make('copy_button');
  kit.SkeletonGroup = make('skeleton_group');
  kit.Popconfirm = make('popconfirm');
  kit.InlineMessage = make('inline_message');
  kit.RatingInput = make('rating_input');
  kit.FileList = make('file_list', 'files');
  kit.Center = make('center', 'body');
  kit.Cover = make('cover', 'body');
  kit.LogViewer = make('log_viewer', 'lines');
  kit.Terminal = make('terminal', 'lines');
  kit.JsonViewer = make('json_viewer');
  kit.Comment = make('comment');
  kit.MarkdownView = make('markdown_view', 'source');
  kit.SuggestionChips = make('suggestion_chips', 'suggestions');
  kit.CitationInspector = make('citation_inspector');
  kit.AgentTrace = make('agent_trace', 'steps');
  kit.BudgetMeter = make('budget_meter');
  kit.ModelPicker = make('model_picker', 'models');
  kit.TokenUsage = make('token_usage');
  kit.ApprovalCard = make('approval_card');
  kit.PromptLibrary = make('prompt_library', 'prompts');
  kit.KeyValueEditor = make('key_value_editor', 'entries');
  kit.CopyField = make('copy_field');
  kit.Coachmark = make('coachmark');
  kit.NotificationCenter = make('notification_center', 'items');
  kit.SettingsList = make('settings_list', 'items');
  kit.ProfileCard = make('profile_card');
  kit.OfflineBanner = make('offline_banner');
  kit.SyncStatus = make('sync_status');
  kit.PageHeader = make('page_header');
  kit.DataGridToolbar = make('data_grid_toolbar');
  kit.Wizard = make('wizard', 'body');
  kit.TableOfContents = make('table_of_contents', 'headings');
  kit.HelpPanel = make('help_panel', 'groups');
  kit.ErrorBoundary = make('error_boundary');
  kit.SegmentedField = make('segmented_field', 'options');
  kit.EmptySearch = make('empty_search');
  kit.ColumnPicker = make('column_picker', 'columns');
  kit.ChatThread = make('chat_thread', 'messages');
  kit.ApprovalQueue = make('approval_queue', 'requests');
  kit.DiffStat = make('diff_stat', 'files');
  kit.ChatControls = make('chat_controls');
  kit.TableFooter = make('table_footer');
  kit.CodeHeader = make('code_header');
  kit.ActionSheet = make('action_sheet', 'actions');
  kit.MetricTile = make('metric_tile');
  kit.EmojiPicker = make('emoji_picker', 'emojis');
  kit.FontSizePicker = make('font_size_picker');
  kit.CountryPicker = make('country_picker', 'countries');
  kit.TimezonePicker = make('timezone_picker', 'zones');
  kit.AvatarPicker = make('avatar_picker', 'people');
  kit.FilePicker = make('file_picker', 'files');
  kit.FocusRing = make('focus_ring', 'body');
  kit.SkipLink = make('skip_link');
  kit.CodeBlock = make('code_block', 'source');
  kit.BreadcrumbOverflow = make('breadcrumb_overflow', 'items');
  kit.InputChip = make('input_chip');
  kit.ToggleButton = make('toggle_button');
  kit.NavRail = make('nav_rail', 'items');
  kit.TabStrip = make('tab_strip', 'items');
  kit.MetaStrip = make('meta_strip', 'items');
  kit.AvatarLabel = make('avatar_label');
  kit.KanbanCard = make('kanban_card');
  kit.KanbanColumn = make('kanban_column', 'cards');
  kit.HeatmapRow = make('heatmap_row', 'values');
  kit.ProgressSegments = make('progress_segments', 'segments');
  kit.DiffLine = make('diff_line');
  kit.SignalBars = make('signal_bars');
  kit.Sparkline = make('sparkline', 'values');
  kit.Gauge = make('gauge');
  kit.BarRow = make('bar_row', 'values');
  kit.LegendRow = make('legend_row', 'items');
  kit.SheetHeader = make('sheet_header');
  kit.DialogFooter = make('dialog_footer', 'actions');
  kit.PromptEditor = make('prompt_editor');
  kit.ContextBadges = make('context_badges');
  kit.ToolResult = make('tool_result');
  kit.AgentPlan = make('agent_plan', 'steps');
  kit.MentionInput = make('mention_input', 'mentions');
  kit.ChatAttachment = make('chat_attachment');
  kit.SortHeader = make('sort_header');
  kit.BulkActionBar = make('bulk_action_bar', 'actions');
  kit.CheckboxCard = make('checkbox_card');
  kit.NoticeBar = make('notice_bar');
  kit.RunHeader = make('run_header');
  kit.AgentTeam = make('agent_team', 'members');
  kit.ToggleGroup = make('toggle_group', 'options');
  kit.TourSteps = make('tour_steps', 'steps');
  kit.CommandItem = make('command_item');
  kit.KbdCombo = make('kbd_combo');
  kit.TimelineScrubber = make('timeline_scrubber');
  kit.RuleBuilder = make('rule_builder');
  kit.ClipBadge = make('clip_badge');
  kit.EvalScore = make('eval_score');

  /* ── kit-r3-viz-media ──────────────────────────────────────────── */
  kit.DiffViewer = make('diff_viewer', 'lines');
  kit.Treemap = make('treemap', 'tiles');
  kit.CalendarHeatmap = make('calendar_heatmap', 'cells');
  kit.Gantt = make('gantt', 'tasks');
  kit.TimelineChart = make('timeline_chart', 'events');
  kit.Histogram = make('histogram', 'bins');
  kit.WaterfallChart = make('waterfall_chart', 'steps');
  kit.FunnelChart = make('funnel_chart', 'stages');
  kit.PieChart = make('pie_chart', 'slices');
  kit.DonutChart = make('donut_chart', 'slices');
  kit.ImageCropper = make('image_cropper');
  kit.MediaControls = make('media_controls');
  kit.Waveform = make('waveform', 'samples');
  kit.SpectrumAnalyzer = make('spectrum_analyzer', 'bands');
  kit.ThumbnailStrip = make('thumbnail_strip', 'items');
  kit.Gallery = make('gallery', 'items');
  kit.Carousel = make('carousel', 'items');
  kit.QrCode = make('qr_code', 'value');
  kit.Barcode = make('barcode', 'value');
  kit.SignaturePad = make('signature_pad');
  kit.DevtoolsPanel = make('devtools_panel', 'lines');
  kit.ReasoningGraph = make('reasoning_graph', 'steps');
  kit.VideoPlayer = make('video_player');
  kit.AudioPlayer = make('audio_player', 'samples');

  /* ── kit-r4-full ───────────────────────────────────────────────── */
  kit.VerticalSeparator = make('vertical_separator');
  kit.Bleed = make('bleed', 'body');
  kit.AspectRatio = make('aspect_ratio', 'body');
  kit.Masonry = make('masonry', 'items');
  kit.Calendar = make('calendar');
  kit.OrgChart = make('org_chart');
  kit.MindMap = make('mind_map', 'branches');
  kit.HoverCard = make('hover_card');
  kit.PreviewCard = make('preview_card');
  kit.MessageBar = make('message_bar', 'message');
  kit.SuccessState = make('success_state');
  kit.WarningState = make('warning_state');
  kit.InfoState = make('info_state');
  kit.SaveStatus = make('save_status');
  kit.UndoBar = make('undo_bar', 'message');
  kit.LanguageSwitcher = make('language_switcher', 'options');

  /* ── catalog completion: foundations, actions, forms, selection ── */
  kit.VirtualGrid = make('virtual_grid', 'items');
  kit.Resizable = make('resizable');
  kit.Portal = make('portal', 'children');
  kit.Layer = make('layer', 'children');
  kit.FocusScope = make('focus_scope', 'children');
  kit.RovingFocus = make('roving_focus', 'items');
  kit.LayoutTransition = make('layout_transition', 'children');
  kit.FoldableAware = make('foldable_aware', 'children');
  kit.ExtendedFab = make('extended_fab');
  kit.FabMenu = make('fab_menu', 'items');
  kit.SpeedDial = make('speed_dial', 'items');
  kit.SuggestionChip = make('suggestion_chip');
  kit.AssistChip = make('assist_chip');
  kit.HapticButton = make('haptic_button');
  kit.PercentField = make('percent_field');
  kit.EmailField = make('email_field');
  kit.ErrorMessage = make('error_message');
  kit.FormSection = make('form_section', 'children');
  kit.Listbox = make('listbox', 'items');
  kit.DateTimePicker = make('date_time_picker');
  kit.MonthPicker = make('month_picker');
  kit.YearPicker = make('year_picker');
  kit.WeekPicker = make('week_picker');
  kit.DurationPicker = make('duration_picker');
  kit.PalettePicker = make('palette_picker', 'swatches');
  kit.FontPicker = make('font_picker', 'fonts');
  kit.TreeSelect = make('tree_select', 'nodes');
  kit.PhoneCountryPicker = make('phone_country_picker', 'countries');
  kit.LocalePicker = make('locale_picker', 'locales');
  kit.CurrencyPicker = make('currency_picker', 'currencies');

  /* ── catalog completion: navigation, overlays, data, feedback ── */
  kit.BottomAppBar = make('bottom_app_bar', 'items');
  kit.NavigationDrawer = make('navigation_drawer', 'groups');
  kit.MenuButton = make('menu_button', 'items');
  kit.OverflowMenu = make('overflow_menu', 'items');
  kit.CommandBar = make('command_bar');
  kit.FloatingToolbar = make('floating_toolbar', 'actions');
  kit.ContextualToolbar = make('contextual_toolbar', 'actions');
  kit.Router = make('router', 'routes');
  kit.DeepLink = make('deep_link');
  kit.AnchorNav = make('anchor_nav', 'items');
  kit.Outline = make('outline', 'headings');
  kit.ScrollSpy = make('scroll_spy', 'sections');
  kit.PromptDialog = make('prompt_dialog');
  kit.Modal = make('modal', 'body');
  kit.Menubar = make('menubar', 'menus');
  kit.Lightbox = make('lightbox');
  kit.ImageViewer = make('image_viewer');
  kit.Inspector = make('inspector', 'groups');
  kit.Spotlight = make('spotlight');
  kit.SidePanel = make('side_panel', 'body');
  kit.PortalOverlay = make('portal_overlay');
  kit.TreeTable = make('tree_table', 'rows');
  kit.VirtualTable = make('virtual_table', 'rows');
  kit.PivotTable = make('pivot_table', 'rows');
  kit.SpreadsheetGrid = make('spreadsheet_grid');
  kit.Dag = make('dag', 'nodes');
  kit.Footnote = make('footnote');
  kit.Thread = make('thread', 'replies');
  kit.Reaction = make('reaction', 'items');
  kit.Marquee = make('marquee', 'text');
  kit.Ticker = make('ticker', 'items');
  kit.Announcement = make('announcement', 'text');
  kit.Retry = make('retry', 'text');
  kit.AutosaveIndicator = make('autosave_indicator');
  kit.HealthBadge = make('health_badge');
  kit.AuditBadge = make('audit_badge');
  kit.ScouterBadge = make('scouter_badge');
  kit.PerfOverlay = make('perf_overlay');
  kit.ToastProgress = make('toast_progress', 'text');

  /* ── catalog completion: charts ── */
  kit.StackedBar = make('stacked_bar');
  kit.GroupedBar = make('grouped_bar');
  kit.HorizontalBar = make('horizontal_bar');
  kit.BubbleChart = make('bubble_chart');
  kit.Sankey = make('sankey');
  kit.RadarChart = make('radar_chart');
  kit.Candlestick = make('candlestick');
  kit.BoxPlot = make('box_plot');
  kit.ViolinPlot = make('violin_plot');
  kit.BulletChart = make('bullet_chart');
  kit.ChoroplethMap = make('choropleth_map');
  kit.GeoMap = make('geo_map');
  kit.DagView = make('dag_view');
  kit.GanttChart = make('gantt_chart');
  kit.ChordDiagram = make('chord_diagram');
  kit.Sunburst = make('sunburst');
  kit.Icicle = make('icicle');
  kit.Ridgeline = make('ridgeline');
  kit.Streamgraph = make('streamgraph');
  kit.HorizonChart = make('horizon_chart');
  kit.ParallelCoordinates = make('parallel_coordinates');
  kit.Marimekko = make('marimekko');
  kit.Alluvial = make('alluvial');
  kit.RadialBar = make('radial_bar');
  kit.PolarArea = make('polar_area');
  kit.WaffleChart = make('waffle_chart');
  kit.DepthChart = make('depth_chart');
  kit.VolumeProfile = make('volume_profile');
  kit.CohortGrid = make('cohort_grid');

  /* ── catalog completion: editors ── */
  kit.RichTextEditor = make('rich_text_editor');
  kit.MarkdownEditor = make('markdown_editor');
  kit.TerminalView = make('terminal_view');
  kit.JsonSchemaEditor = make('json_schema_editor');
  kit.Spreadsheet = make('spreadsheet');
  kit.FormulaEditor = make('formula_editor');
  kit.SqlEditor = make('sql_editor');
  kit.RegexEditor = make('regex_editor');
  kit.FormBuilder = make('form_builder');
  kit.WorkflowBuilder = make('workflow_builder');
  kit.NodeEditor = make('node_editor');
  kit.Whiteboard = make('whiteboard');
  kit.DiagramEditor = make('diagram_editor');
  kit.ChartBuilder = make('chart_builder');
  kit.DashboardBuilder = make('dashboard_builder');
  kit.QueryBuilder = make('query_builder');
  kit.FilterBuilder = make('filter_builder');
  kit.ToolBuilder = make('tool_builder');
  kit.McpInspector = make('mcp_inspector');
  kit.ColorSchemeEditor = make('color_scheme_editor');

  /* ── catalog completion: ai-native ── */
  kit.ChatSlashCommand = make('chat_slash_command');
  kit.ChatTyping = make('chat_typing');
  kit.ChatThinking = make('chat_thinking');
  kit.ChatWaveform = make('chat_waveform');
  kit.ChatProviderPicker = make('chat_provider_picker');
  kit.ChatCost = make('chat_cost');
  kit.ChatContextWindow = make('chat_context_window');
  kit.ChatMemory = make('chat_memory');
  kit.ChatTask = make('chat_task');
  kit.ChatCanvas = make('chat_canvas');
  kit.ChatGenerativeUi = make('chat_generative_ui');
  kit.ChatMcp = make('chat_mcp');
  kit.AgentHandoff = make('agent_handoff');
  kit.AgentPolicy = make('agent_policy');
  kit.AgentAudit = make('agent_audit');
  kit.AgentHealth = make('agent_health');
  kit.AgentScouter = make('agent_scouter');
  kit.PromptVariables = make('prompt_variables');
  kit.PromptPreview = make('prompt_preview');
  kit.PromptTest = make('prompt_test');
  kit.EvalDashboard = make('eval_dashboard');
  kit.DatasetViewer = make('dataset_viewer');
  kit.StreamingTable = make('streaming_table');
  kit.ContextAttachments = make('context_attachments');

  /* ── catalog completion: domain ── */
  kit.PriceTicker = make('price_ticker');
  kit.OrderBook = make('order_book');
  kit.TradeFeed = make('trade_feed');
  kit.PortfolioTable = make('portfolio_table');
  kit.RiskMeter = make('risk_meter');
  kit.PositionSizer = make('position_sizer');
  kit.VitalsMonitor = make('vitals_monitor');
  kit.WaveformMonitor = make('waveform_monitor');
  kit.AlarmPanel = make('alarm_panel');
  kit.HmiPanel = make('hmi_panel');
  kit.GaugeCluster = make('gauge_cluster');
  kit.TrendChart = make('trend_chart');
  kit.TelemetryGrid = make('telemetry_grid');
  kit.Joystick = make('joystick');
  kit.CameraFeed = make('camera_feed');
  kit.SafetyBanner = make('safety_banner');
  kit.ReplayViewer = make('replay_viewer');
  kit.AuditTrail = make('audit_trail');
  kit.TraceInspector = make('trace_inspector');
  kit.A11yTreeViewer = make('a11y_tree_viewer');
  kit.ContrastChecker = make('contrast_checker');
  kit.FocusDebugger = make('focus_debugger');
  kit.LayoutInspector = make('layout_inspector');
  kit.NodeMap = make('node_map');
  kit.QuizCard = make('quiz_card');
  kit.ProgressTracker = make('progress_tracker');
  kit.Leaderboard = make('leaderboard');
  kit.ScoreBoard = make('score_board');
  kit.ReceiptView = make('receipt_view');
  kit.PaymentPad = make('payment_pad');

  /* ── catalog completion: platform-specific ── */
  kit.WatchFace = make('watch_face');
  kit.Complication = make('complication');
  kit.CrownScrubber = make('crown_scrubber');
  kit.HapticRing = make('haptic_ring');
  kit.SpatialNav = make('spatial_nav');
  kit.RemoteHint = make('remote_hint');
  kit.DriverDistractionGuard = make('driver_distraction_guard');
  kit.LargeTouchBar = make('large_touch_bar');
  kit.VoiceBar = make('voice_bar');
  kit.SpatialPanel = make('spatial_panel');
  kit.GazeCursor = make('gaze_cursor');
  kit.PinchCursor = make('pinch_cursor');
  kit.HandTrackingHint = make('hand_tracking_hint');
  kit.MenuBarExtra = make('menu_bar_extra');
  kit.TrayIcon = make('tray_icon');
  kit.WindowControls = make('window_controls');
  kit.DockBadge = make('dock_badge');
  kit.ShareSheet = make('share_sheet');
  kit.NotificationBanner = make('notification_banner');
  kit.KeyboardAccessory = make('keyboard_accessory');
  kit.SplitView = make('split_view');
  kit.PointerHover = make('pointer_hover');
  kit.HingeAware = make('hinge_aware');
  kit.PostureAware = make('posture_aware');
  kit.AttractLoop = make('attract_loop');
  kit.IdleReset = make('idle_reset');
  kit.PaymentPadKiosk = make('payment_pad_kiosk');

  /* ── catalog completion: standalone partial rows ── */
  kit.Box = make('box');
  kit.Scrim = make('scrim');
  kit.DismissableLayer = make('dismissable_layer');
  kit.Inset = make('inset');
  kit.Frame = make('frame');
  kit.ButtonGroup = make('button_group');
  kit.FilterChip = make('filter_chip');
  kit.RichTextInput = make('rich_text_input');
  kit.NavigationBar = make('navigation_bar');
  kit.NavigationRail = make('navigation_rail');
  kit.FileTree = make('file_tree');
  kit.ModalStack = make('modal_stack');
  kit.Tour = make('tour');
  kit.Panel = make('panel');
  kit.Tile = make('tile');
  kit.Collapsible = make('collapsible');
  kit.DataGrid = make('data_grid');
  kit.Kpi = make('kpi');
  kit.Metric = make('metric');
  kit.StatusDot = make('status_dot');
  kit.Kanban = make('kanban');
  kit.RichTextView = make('rich_text_view');
  kit.Snackbar = make('snackbar');
  kit.Notification = make('notification');
  kit.ConnectionStatus = make('connection_status');
  kit.AreaPlot = make('area_plot');
  kit.ScatterPlot = make('scatter_plot');
  kit.Heatmap = make('heatmap');
  kit.GaugeChart = make('gauge_chart');
  kit.CodeEditor = make('code_editor');
  kit.ChatMention = make('chat_mention');
  kit.ChatToolResult = make('chat_tool_result');
  kit.ChatSource = make('chat_source');
  kit.ChatSuggestion = make('chat_suggestion');
  kit.ChatFeedback = make('chat_feedback');
  kit.ChatRegenerate = make('chat_regenerate');
  kit.ChatStop = make('chat_stop');
  kit.ChatStreaming = make('chat_streaming');
  kit.ChatModelPicker = make('chat_model_picker');
  kit.ChatTokenUsage = make('chat_token_usage');
  kit.ChatPlan = make('chat_plan');
  kit.ChatApproval = make('chat_approval');
  kit.AgentBudget = make('agent_budget');

  /* ── catalog completion: media ── */
  kit.CameraPreview = make('camera_preview');
  kit.ScreenShareView = make('screen_share_view');
  kit.FileUpload = make('file_upload');
  kit.Dropzone = make('dropzone');
  kit.FilePreview = make('file_preview');
  kit.PdfViewer = make('pdf_viewer');
  kit.VideoTrimmer = make('video_trimmer');
  kit.AudioTrimmer = make('audio_trimmer');
  kit.GifPicker = make('gif_picker');
  kit.SvgViewer = make('svg_viewer');


  /* ── Data display ──────────────────────────────────────────────── */
  kit.StatRow = make('stat_row');
  kit.Delta = make('delta', 'value');
  kit.KeyValue = make('key_value');
  kit.DescriptionList = make('description_list');
  kit.EmptyState = make('empty_state', 'text');
  kit.ErrorState = make('error_state', 'text');
  kit.LoadingState = make('loading_state', 'text');
  kit.Presence = make('presence', 'label');
  kit.Meter = make('meter');
  kit.Rating = make('rating');
  kit.AvatarGroup = make('avatar_group', 'names');
  kit.Timeline = make('timeline', 'items');

  /* ── Forms ─────────────────────────────────────────────────────── */
  kit.Field = make('field');
  kit.FormActions = make('form_actions');
  kit.SearchField = make('search_field');
  kit.NumberField = make('number_field');
  kit.PasswordField = make('password_field');
  kit.OtpField = make('otp_field');
  kit.CheckboxGroup = make('checkbox_group', 'items');
  kit.RadioGroup = make('radio_group', 'items');
  kit.SwitchRow = make('switch_row');
  kit.SliderRow = make('slider_row');
  kit.ValidationSummary = make('validation_summary', 'errors');
  kit.FileDrop = make('file_drop');

  /* ── Navigation ────────────────────────────────────────────────── */
  kit.Breadcrumb = make('breadcrumb', 'items');
  kit.Pagination = make('pagination');
  kit.Steps = make('steps', 'items');
  kit.Toolbar = make('toolbar', 'items');
  kit.Menu = make('menu', 'items');
  kit.Tree = make('tree', 'items');
  kit.Footer = make('footer', 'links');

  /* ── Overlays ──────────────────────────────────────────────────── */
  kit.Drawer = make('drawer', 'body');
  kit.Popover = make('popover', 'body');
  kit.Tooltip = make('tooltip', 'text');
  kit.Banner = make('banner', 'text');
  kit.CommandPalette = make('command_palette');
  kit.ContextMenu = make('context_menu', 'items');
  kit.ConfirmDialog = make('confirm_dialog', 'body');

  /* ── Feedback & status ─────────────────────────────────────────── */
  kit.Alert = make('alert', 'text');
  kit.StatusBar = make('status_bar', 'label');
  kit.ProgressLine = make('progress_line', 'label');
  kit.ToastStack = make('toast_stack', 'items');
  kit.Checklist = make('checklist', 'items');
  kit.NotificationBell = make('notification_bell');
  kit.ConnectionState = make('connection_state', 'label');

  /* ── Assistant / agent ─────────────────────────────────────────── */
  kit.AgentMessage = make('agent_message', 'text');
  kit.ToolCall = make('tool_call');
  kit.Reasoning = make('reasoning', 'steps');
  kit.Composer = make('composer');
  kit.Citation = make('citation');
  kit.DiffBlock = make('diff_block', 'lines');
  kit.AgentStatus = make('agent_status', 'label');
  kit.Artifact = make('artifact');

  /* Design-token introspection. The authoritative palette lives in
   * `sofuu-ui/src/kit/style.rs`; this mirror is read-only metadata for
   * user code and never drives layout. */
  kit.tokens = {
    tones: {
      neutral: 0x65656d, info: 0x2f6f8f, ok: 0x28704f,
      warn: 0x9c5f0d, danger: 0xa83b32,
    },
    light: {
      bg: 0xfafafa, surface_0: 0xf4f4f5, surface_1: 0xffffff,
      surface_2: 0xf4f4f5, surface_3: 0xe7e7ea,
      text_1: 0x18181b, text_2: 0x3f3f46, text_3: 0x5a5a61, text_4: 0x65656d,
      ink_bg: 0x18181b, ink_fg: 0xfafafa,
      border: 0x18181b, border_strong: 0x18181b, focus_ring: 0x18181b,
    },
    dark: {
      bg: 0x0b0b0c, surface_0: 0x0f0f11, surface_1: 0x161618,
      surface_2: 0x1c1c20, surface_3: 0x26262b,
      text_1: 0xf4f4f5, text_2: 0xd4d4d8, text_3: 0xa1a1a9, text_4: 0x8e8e96,
      ink_bg: 0xf4f4f5, ink_fg: 0x161618,
      border: 0xffffff, border_strong: 0xffffff, focus_ring: 0xf4f4f5,
    },
    type: {
      caption: 11, label: 12, body: 13, title: 15,
      heading: 20, display: 28, mono: 12,
    },
    density: {
      compact: { control: 28, row: 32 },
      default: { control: 36, row: 40 },
      comfortable: { control: 44, row: 48 },
    },
    color: function (rgb, alpha) {
      var a = (alpha === undefined) ? 255 : alpha;
      return (((rgb & 0xff) << 16) | (rgb & 0xff00) | ((rgb >> 16) & 0xff) |
        ((a & 0xff) << 24)) >>> 0;
    },
    tone: function (name, alpha) {
      var t = kit.tokens.tones[name] || kit.tokens.tones.neutral;
      return kit.tokens.color(t, alpha);
    },
    radius: function (r) {
      if (r === undefined) return [6, 6, 6, 6];
      if (typeof r === 'number') return [r, r, r, r];
      if (Array.isArray(r) && r.length === 4) return r;
      if (Array.isArray(r) && r.length === 2) return [r[0], r[0], r[1], r[1]];
      return [6, 6, 6, 6];
    },
    modes: ['mobile', 'tablet', 'desktop'],
  };

  sofuu.uiKit = kit;
})();
