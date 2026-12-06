/* scripts/bench/idle_keepalive.js — the Baseline/Idle RSS gate's live loop.
 *
 * Boots the runtime, opens no brains/models, and holds an interval timer
 * alive for SOFUU_IDLE_SECS seconds. Prints READY once the timer is armed;
 * the parent samples RSS from outside. At the deadline it clears the timer
 * and exits, so the sample window contains engine-idle work only.
 */
(function () {
  'use strict';
  var env = (typeof process !== 'undefined' && process.env) || {};
  var secs = parseFloat(env.SOFUU_IDLE_SECS || '60');
  var ticks = 0;
  var timer = setInterval(function () { ticks++; }, 250);
  console.log('READY');
  setTimeout(function () {
    clearInterval(timer);
    console.log('TICKS ' + ticks);
    if (typeof process !== 'undefined' && process.exit) process.exit(0);
  }, Math.max(1000, secs * 1000));
})();
