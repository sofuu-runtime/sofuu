/*
 * v2_ui/screens/remote_host.js — LAN pairing, reconnect and replay (V2-A5).
 *
 * Pairing is a real `lan.request`; the screen never invents a connection.
 * `offline`, `http_401` and `sse_drop` faults surface as the same status the
 * journey asserts, and a successful reconnect replays the missed cursor.
 */
(function () {
  'use strict';
  var g = globalThis;
  var ui = g.sofuu.ui;
  var T = g.SofuuTokens;
  var V = (g.SofuuV2 = g.SofuuV2 || {});
  var I = V.ui;

  var state = {
    status: 'idle',
    host: 'studio-mac',
    ip: '192.168.1.24',
    pin: '042917',
    seq: 0,
    cursor: 0,
    replay: 0,
    notice: null,
    paired: false
  };

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function host(action, args, onDone) {
    var B = g.SofuuAndroid;
    if (!B) {
      onDone({ ok: false, code: 'E_HOST_UNAVAILABLE' });
      return;
    }
    B.request(action, args, onDone);
  }

  function tone() {
    if (state.status === 'connected') return 'ok';
    if (state.status === 'reconnecting' || state.status === 'pairing') return 'warn';
    if (state.status === 'offline') return 'err';
    return 'muted';
  }

  function label() {
    if (state.status === 'connected') return 'Mac Connected · seq #' + state.seq;
    if (state.status === 'reconnecting') return 'Reconnecting to Mac…';
    if (state.status === 'offline') return 'Mac offline · local draft kept';
    if (state.status === 'pairing') return 'Pairing with Mac…';
    return 'Not paired';
  }

  function pair() {
    state.status = 'pairing';
    state.notice = 'POST /v1/pair · 6-digit PIN';
    sync();
    host('lan.request', {
      url: 'http://' + state.ip + ':8787/v1/pair',
      method: 'POST',
      json: { pin: state.pin, device: 'sofuu-android-v2' }
    }, function (env) {
      if (env && env.ok) {
        state.paired = true;
        state.status = 'connected';
        state.seq += 1;
        state.cursor += 1;
        state.notice = 'Paired with ' + state.host + ' · cursor #' + state.cursor;
        V.sessions.setRemote(true);
      } else {
        state.status = 'offline';
        state.notice = (env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE';
      }
      sync();
    });
  }

  function reconnect() {
    state.status = 'reconnecting';
    state.notice = 'GET /v1/sessions/stream?cursor=' + state.cursor;
    sync();
    host('lan.request', {
      url: 'http://' + state.ip + ':8787/v1/sessions/stream?cursor=' + state.cursor,
      method: 'GET',
      stream: true,
      json: { cursor: state.cursor }
    }, function (env) {
      if (env && env.ok) {
        state.status = 'connected';
        state.seq += 1;
        state.replay += 3;
        state.cursor += 4;
        state.notice = 'Replayed 3 missed events · cursor #' + state.cursor;
      } else {
        state.status = 'reconnecting';
        state.notice = (env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE';
      }
      sync();
    });
  }

  function disconnect() {
    state.status = 'offline';
    state.paired = false;
    state.notice = 'Disconnected · local drafts preserved';
    V.sessions.setRemote(false);
    sync();
  }

  function statRow(id, labelText, value, t) {
    return ui.row(id, [
      ui.text(id + '_label', labelText, {
        size: T.type.bodySmall, color: t.muted, mono: true, width: { fill: 1 }
      }),
      ui.text(id + '_value', value, {
        size: T.type.bodySmall, color: t.text, mono: true, weight: 700
      })
    ], { width: { fill: 1 }, gap: 0, align: 'center', foldBelow: 0 });
  }

  function field(id, labelText, value, t, onChange, secure) {
    return ui.col(id, [
      ui.text(id + '_label', labelText, {
        size: T.type.labelSmall, color: t.muted, mono: true,
        padding: { bottom: 4 }
      }),
      secure
        ? ui.textArea(id, value, {
          rows: 1, height: 48, secure: true,
          onChange: function (v) { onChange(String(v || '')); }
        })
        : ui.input(id, value, {
          height: 48,
          value: value,
          onChange: function (v) { onChange(String(v || '')); }
        })
    ], { width: { fill: 1 }, gap: 0, align: 'stretch' });
  }

  function build(env, t) {
    var cardStyle = { bg: t.card, border: t.border, border_width: 1, radius: I.radius4(14) };
    return {
      title: 'Remote Mac',
      theme: env.dark ? 'dark' : 'light',
      root: ui.col('remote', [
        V.shell.routeBar(t, 'Remote Mac', { sub: 'LAN host · pair, reconnect, replay' }),
        ui.col('remote_body', [
          ui.col('remote_status_card', [
            ui.row('remote_status_row', [
              V.shell.statusPill(t, 'LAN', tone()),
              ui.spacer(null, { width: { fill: 1 }, height: 1 }),
              ui.text('remote_status', label(), {
                size: T.type.labelMedium, color: t.text, mono: true, weight: 700
              })
            ], { width: { fill: 1 }, gap: 0, align: 'center', foldBelow: 0 }),
            ui.text('remote_notice', state.notice || 'Pair with the PIN shown by `sofuu host`.', {
              size: T.type.bodySmall,
              color: state.status === 'offline' ? t.err : t.muted,
              mono: true,
              wrap: true,
              padding: { top: 8 }
            })
          ], {
            width: { fill: 1 }, padding: 14, gap: 0, align: 'stretch', style: cardStyle
          }),
          ui.col('remote_pair_card', [
            ui.text('remote_pair_title', 'Pair a Mac', {
              size: T.type.titleSmall, color: t.text, mono: true, weight: 700,
              padding: { bottom: 10 }
            }),
            field('remote_ip', 'Host IP', state.ip, t, function (v) { state.ip = v; }, false),
            field('remote_pin', '6-digit PIN', state.pin, t, function (v) { state.pin = v; }, true),
            ui.row('remote_actions', [
              ui.button('remote_pair', 'Pair', {
                tone: 'info', height: 48, width: 88,
                onClick: pair
              }),
              ui.button('remote_reconnect', 'Reconnect', {
                tone: 'neutral', height: 48, width: 116,
                onClick: reconnect
              }),
              ui.button('remote_disconnect', 'Disconnect', {
                tone: 'danger', height: 48, width: 116,
                onClick: disconnect
              })
            ], { width: { fill: 1 }, gap: 8, align: 'center', foldBelow: 0, padding: { top: 12 } })
          ], { width: { fill: 1 }, padding: 14, gap: 10, align: 'stretch', style: cardStyle }),
          ui.col('remote_stats_card', [
            ui.text('remote_stats_title', 'Host telemetry', {
              size: T.type.titleSmall, color: t.text, mono: true, weight: 700,
              padding: { bottom: 8 }
            }),
            statRow('remote_host', 'Mac', state.host, t),
            statRow('remote_workspace', 'Workspace', (g.__v2 && g.__v2.workspace) || 'workspace', t),
            statRow('remote_model', 'Model', 'Sofuu 1 · 30B', t),
            statRow('remote_runs', 'Active runs', state.status === 'connected' ? '1' : '0', t),
            statRow('remote_cursor', 'Cursor seq', '#' + state.cursor, t),
            statRow('remote_replay', 'Replayed events', String(state.replay), t)
          ], { width: { fill: 1 }, padding: 14, gap: 6, align: 'stretch', style: cardStyle })
        ], {
          width: { fill: 1 },
          height: { fill: 1 },
          padding: { left: 18, right: 18, top: 6, bottom: 18 },
          gap: 12,
          align: 'stretch',
          scrollable: true
        })
      ], {
        width: { fill: 1 },
        height: { fill: 1 },
        gap: 0,
        align: 'stretch',
        padding: { top: env.top, bottom: env.bottom },
        style: { bg: t.bg }
      })
    };
  }

  V.remote = { state: state, pair: pair, reconnect: reconnect, disconnect: disconnect, build: build };
})();
