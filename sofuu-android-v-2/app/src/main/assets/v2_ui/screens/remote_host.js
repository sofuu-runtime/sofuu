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
    host: '',
    ip: '',
    pin: '',
    seq: 0,
    cursor: 0,
    replay: 0,
    notice: null,
    paired: false,
    model: '',
    sessionId: '',
    epoch: '',
    streaming: false,
    loaded: false,
    probing: false
  };

  function sync() {
    if (typeof V.mount === 'function') V.mount();
  }

  function host(action, args, onDone) {
    var B = g.SofuuHost || g.SofuuAndroid;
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

  function adopt(env) {
    if (!env || !env.ok) return;
    state.paired = !!env.paired;
    state.status = env.connected ? 'connected' : (state.paired ? 'offline' : 'idle');
    if (env.address) state.ip = String(env.address).replace(/^https?:\/\//, '');
    if (env.hostName) state.host = String(env.hostName);
    else if (env.host) state.host = String(env.host);
    if (env.model !== undefined) state.model = String(env.model || '');
    state.cursor = Number(env.cursor) || 0;
    state.seq = state.cursor;
    state.epoch = env.epoch ? String(env.epoch) : state.epoch;
    state.replay = Number(env.replay) || 0;
    state.streaming = !!env.streaming;
    if (env.sessionId) state.sessionId = String(env.sessionId);
  }

  function probe() {
    if (state.loaded || state.probing) return;
    state.probing = true;
    host('host.status', {}, function (env) {
      state.probing = false;
      state.loaded = true;
      if (env && env.ok) {
        adopt(env);
        if (!state.paired) state.notice = 'Not paired — enter the address and PIN from `sofuu host`.';
      } else {
        state.notice = (env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE';
      }
      sync();
    });
  }

  function pair() {
    if (!state.ip || !state.pin) {
      state.status = state.paired ? 'connected' : 'idle';
      state.notice = 'Enter the host address and PIN printed by `sofuu host`.';
      sync();
      return;
    }
    state.status = 'pairing';
    state.notice = 'POST /v1/pair · 6-digit PIN';
    sync();
    host('host.pair', { address: state.ip, pin: state.pin }, function (env) {
      if (env && env.ok) {
        adopt(env);
        state.paired = true;
        state.status = 'connected';
        state.notice = 'Paired with ' + (state.host || 'host') + ' · cursor #' + state.cursor;
        V.sessions.setRemote(true);
      } else {
        state.status = 'offline';
        state.notice = (env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE';
        if (env && env.message) state.notice += ' · ' + env.message;
      }
      sync();
    });
  }

  function reconnect() {
    state.status = 'reconnecting';
    state.notice = 'GET /v1/sessions → snapshot latestSeq';
    sync();
    host('host.reconnect', {}, function (env) {
      if (env && env.ok) {
        adopt(env);
        state.paired = true;
        state.status = 'connected';
        state.notice = 'Replayed ' + state.replay + ' missed events · cursor #' + state.cursor;
        V.sessions.setRemote(true);
      } else {
        state.status = (env && env.code === 'E_HOST_NOT_PAIRED') ? 'idle' : 'offline';
        state.notice = (env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE';
        if (env && env.message) state.notice += ' · ' + env.message;
      }
      sync();
    });
  }

  function disconnect() {
    host('host.disconnect', {}, function (env) {
      state.paired = false;
      state.status = 'idle';
      state.host = '';
      state.cursor = 0;
      state.seq = 0;
      state.replay = 0;
      state.epoch = '';
      state.sessionId = '';
      state.streaming = false;
      state.notice = (env && env.ok)
        ? 'Disconnected · local drafts preserved'
        : ((env && env.code) ? String(env.code) : 'E_HOST_UNAVAILABLE');
      V.sessions.setRemote(false);
      sync();
    });
  }

  /* host.event: live SSE frames from the host (desktop curl follower or the
   * Android coroutine follower). Ring frames move the cursor; a drop flips
   * the screen offline with its typed code so the pill never lies. */
  function onHostEvent(ev) {
    if (!ev || typeof ev !== 'object') return;
    if (ev.kind === 'stream') {
      var drop = ev.payload || {};
      if (drop.type !== 'drop') return;
      state.streaming = false;
      state.status = state.paired ? 'offline' : 'idle';
      state.notice = (drop.code || 'E_SSE_DROP') + (drop.message ? ' · ' + drop.message : '');
      sync();
      return;
    }
    var seq = (typeof ev.seq === 'number') ? ev.seq : 0;
    if (ev.sid && !state.sessionId) state.sessionId = String(ev.sid);
    if (ev.kind === 'sync') {
      var p = ev.payload || {};
      if (p.epoch) state.epoch = String(p.epoch);
      if (typeof p.latestSeq === 'number') {
        state.seq = p.latestSeq;
        state.cursor = p.type === 'reset' ? p.latestSeq : Math.max(state.cursor, p.latestSeq);
        if (p.type === 'reset') state.replay = 0;
      }
      if (state.paired) state.status = 'connected';
      sync();
      return;
    }
    if (seq > state.cursor) state.cursor = seq;
    if (seq > state.seq) state.seq = seq;
    if (ev.kind === 'start') state.streaming = true;
    if (ev.kind === 'done' || ev.kind === 'stop') state.streaming = false;
    if (ev.kind === 'answer_delta') return;
    if (ev.kind === 'approval_request') {
      var ap = ev.payload || {};
      state.notice = 'Approval requested · ' + (ap.tool || ap.name || 'review in chat');
    }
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
    probe();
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
            statRow('remote_host', 'Host', state.host || '—', t),
            statRow('remote_workspace', 'Workspace', (g.__v2 && g.__v2.workspace) || 'workspace', t),
            statRow('remote_model', 'Model', state.model || '—', t),
            statRow('remote_runs', 'Active runs', state.status === 'connected' ? (state.streaming ? '1' : '0') : '0', t),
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

  if (g.SofuuHost && typeof g.SofuuHost.on === 'function') {
    g.SofuuHost.on('host.event', onHostEvent);
  }

  V.remote = { state: state, pair: pair, reconnect: reconnect, disconnect: disconnect, build: build };
})();
