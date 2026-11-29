// [확실] Interactive GF-to-G1 Robot Dodge Laboratory (view module, loaded by app.js on #lab).
// Real computation happens only in the local lab server (lab/backend/lab_server.py). Without it
// this page shows the launch geometry editor and says plainly that nothing is being computed.
(() => {
'use strict';
const API = 'api/lab';
const esc = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const $ = s => document.querySelector(s);
const fmt = (v, d = 2, u = '') => v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(d) + u;
const ARM_COLOR = {G0: '#087e8b', G1sym: '#285ec4', TTC_d321: '#ad572c', NO_DODGE: '#7a8691'};
const ARM_NAME = {G0: 'G0', G1sym: 'G1sym', TTC_d321: 'TTC ⑦-d321', NO_DODGE: 'NO-DODGE'};
const CAUSE_EN = {'경보 없음·늦음': 'no alarm or too late', '방향 선택 (정면 - 조준 쪽으로 이동)': 'direction (frontal: moved toward the aim side)', '운동 능력·시간 (정면 - 조준 반대쪽 또는 중앙 조준)': 'motor capacity / time (frontal)', '방향 선택 (GF 쪽 판독 오류)': 'direction (side decoded wrongly)', '운동 능력·시간 (올바른 쪽으로 움직였으나 맞음)': 'motor capacity / time (moved the right way, still hit)'};
const D450_EXAMPLE = {bearing_deg: 15, distance_m: 6, speed_m_s: 10, aim_dy_m: 0.15, launch_s: 1.0, seed: 7};
const LIMITS = {bearing_deg: [-80, 80], distance_m: [2, 12], speed_m_s: [4, 16], aim_dy_m: [-0.6, 0.6], launch_s: [0.6, 1.5], seed: [0, 2147483647]};
const BONES = [['pelvis', 'torso_link'], ['torso_link', 'head_link'],
  ...['left', 'right'].flatMap(s => [['pelvis', s + '_hip_pitch_link'], [s + '_hip_pitch_link', s + '_hip_roll_link'], [s + '_hip_roll_link', s + '_hip_yaw_link'], [s + '_hip_yaw_link', s + '_knee_link'], [s + '_knee_link', s + '_ankle_pitch_link'], [s + '_ankle_pitch_link', s + '_ankle_roll_link'],
    ['torso_link', s + '_shoulder_pitch_link'], [s + '_shoulder_pitch_link', s + '_shoulder_roll_link'], [s + '_shoulder_roll_link', s + '_shoulder_yaw_link'], [s + '_shoulder_yaw_link', s + '_elbow_pitch_link'], [s + '_elbow_pitch_link', s + '_elbow_roll_link'], [s + '_elbow_roll_link', s + '_palm_link']])];

let S = null;   // page state (reset on every visit)

function view() {
  const num = (id, label, step, unit, help) => `<label class="lab-field"><span>${label}</span><input id="${id}" type="number" step="${step}" min="${LIMITS[id][0]}" max="${LIMITS[id][1]}" aria-describedby="${id}-help"><small id="${id}-help">${unit} · ${help}</small></label>`;
  return `<div class="page-head"><p class="eyebrow">Interactive Lab · exploratory</p><h1>Launch a ball at the GF-to-G1 loop</h1>
  <p class="lede">Place a ball in 3D, fire it, and follow one causal chain: visual features → LC4/LPLC2 input → GF circuit → alarm decoder → L4 dodge command → Unitree G1 R0clip policy → contact judgment. Each launch is a new exploratory run. It is not part of, and never merged with, the registered D450/D452 results.</p></div>
  <div id="lab-mode" class="lab-mode" role="status" aria-live="polite">Checking for a local lab server…</div>
  <div class="lab-grid">
    <section class="frame lab-stage" aria-label="3D launch editor">
      <div class="lab-stage-head"><strong>3D launch editor</strong><span id="lab-stage-note" class="muted">Drag on the floor: press at the launch point, release toward the aim. Right-drag or Shift-drag orbits. Wheel zooms.</span></div>
      <canvas id="lab-3d" width="900" height="560" tabindex="0" aria-label="3D scene. The numeric fields set the same launch."></canvas>
      <div class="lab-play"><button id="lab-playbtn" disabled aria-label="Play recorded run">▶</button><input id="lab-time" type="range" min="0" max="0" value="0" disabled aria-label="Run time"><output id="lab-clock">—</output></div>
      <p class="caption" id="lab-3d-caption">Before a run, the robot is a placeholder marker. After a run, the figure is drawn from recorded simulator body positions (a skeleton, not a mesh render).</p>
    </section>
    <section class="frame lab-controls" aria-label="Launch settings">
      <h2>Launch</h2>
      <div class="lab-fields">
        ${num('bearing_deg', 'Bearing', 0.1, 'deg, + = robot left', 'approach direction')}
        ${num('distance_m', 'Distance', 0.1, 'm from aim point', 'D450: 6 m')}
        ${num('aim_dy_m', 'Aim offset', 0.01, 'm on robot lateral axis', 'D450: ±0.15 m, approach side')}
        ${num('speed_m_s', 'Speed', 0.1, 'm/s', 'D450: 10 m/s')}
        ${num('launch_s', 'Launch time', 0.02, 's after reset', 'D450: 1.0–1.5 s')}
        ${num('seed', 'Seed', 1, 'worker Poisson + reset RNG', 'same seed → same neural noise')}
      </div>
      <fieldset class="lab-arms"><legend>Conditions (same ball)</legend>
        ${Object.keys(ARM_NAME).map(a => `<label><input type="checkbox" name="arm" value="${a}" ${a === 'G0' ? 'checked' : ''}> <span class="swatch" style="background:${ARM_COLOR[a]}"></span>${ARM_NAME[a]}</label>`).join('')}
      </fieldset>
      <div id="lab-envelope" class="lab-envelope"></div>
      <div class="lab-buttons"><button id="lab-launch" class="primary" disabled>Launch (real computation)</button><button id="lab-example">D450-like example</button></div>
      <p class="caption" id="lab-progress" aria-live="polite"></p>
      <details class="lab-explain"><summary>What each condition uses</summary>
        <ul><li><b>G0</b>: GF circuit, registered alarm decoder <code>f3_alarm_decoders.json</code>, threshold from <code>f3_alarm_timing_v5c_pooled_fa010.json</code>.</li>
        <li><b>G1sym</b>: the same GF circuit with the symmetric decoder <code>d443/alarm_decoders_g1sym.json</code> and <code>d443/alarm_timing_g1sym.json</code>.</li>
        <li><b>TTC ⑦-d321</b>: engineered time-to-contact integrator, no connectome, D321 calibration.</li>
        <li><b>NO-DODGE</b>: command 0, a contact reference only.</li></ul>
        <p>The server reads the definitions from the frozen research code and refuses to run if they differ. The exact file hashes are written into each run's <code>config.json</code>.</p></details>
    </section>
  </div>
  <section id="lab-results" class="lab-results" hidden>
    <div class="lab-results-head"><div><p class="eyebrow">This run · real computation · exploratory</p><h2 id="lab-run-title">Run</h2></div><div id="lab-downloads" class="lab-downloads"></div></div>
    <div id="lab-table"></div>
    <div class="lab-grid2">
      <figure class="frame lab-camera"><figcaption><strong>What the detector saw</strong> <span class="muted" id="lab-cam-arm"></span><br><small>Grey head-camera crop (55 × 160) fed to the worker at this step. Shown only around the flight.</small></figcaption><canvas id="lab-cam" width="480" height="165"></canvas></figure>
      <div class="frame lab-now" id="lab-now"></div>
    </div>
    <figure class="frame lab-timeline"><figcaption><strong>Signal chain over time</strong> <span class="muted">Select a condition to trace:</span> <select id="lab-trace-arm"></select></figcaption>
      <canvas id="lab-timeline" width="1200" height="620" aria-label="Time series of the selected condition"></canvas>
      <p class="caption" id="lab-timeline-note"></p></figure>
  </section>
  <section class="frame lab-history"><h2>Runs on this machine</h2><div id="lab-history"><p class="muted">No server, no history.</p></div></section>
  <section class="lab-pages"><h2>Can this run on GitHub Pages?</h2><p>No, not the same computation. The loop needs Isaac Lab/PhysX with an RTX camera render, the R0clip PyTorch checkpoint and a brian2 GF simulation. None of these run in a static browser page. On a static host this page shows the geometry editor and this notice only. It does not replay recordings as if they were new launches. The existing recordings are in <a href="#compare">Compare</a>, labelled as recordings. The full assessment is in <code>lab/PAGES_FEASIBILITY.md</code>.</p></section>`;
}

async function bind(alive) {
  S = {alive, cfg: {...D450_EXAMPLE}, arms: ['G0'], status: null, run: null, result: null, step: 0, playing: false,
    cam: {az: Math.PI + 0.55, el: 0.5, dist: 10, target: [3.2, 0, 0.3]}, drag: null, lastTs: 0, frame: null, pollTimer: null};
  for (const k of Object.keys(LIMITS)) { const el = $('#' + k); el.value = S.cfg[k]; el.addEventListener('input', () => { const v = Number(el.value); if (Number.isFinite(v)) { S.cfg[k] = v; refreshEnvelope(); draw3d(); } }); }
  document.querySelectorAll('input[name=arm]').forEach(cb => cb.addEventListener('change', () => { S.arms = [...document.querySelectorAll('input[name=arm]:checked')].map(x => x.value); refreshButtons(); }));
  $('#lab-example').addEventListener('click', () => setCfg(D450_EXAMPLE));
  $('#lab-launch').addEventListener('click', () => launch({...S.cfg, arms: S.arms}));
  $('#lab-time').addEventListener('input', e => { S.step = Number(e.target.value); S.playing = false; updatePlay(); renderStep(); });
  $('#lab-playbtn').addEventListener('click', () => { if (!S.result) return; if (S.step >= maxStep()) S.step = 0; S.playing = !S.playing; updatePlay(); });
  $('#lab-trace-arm').addEventListener('change', () => renderStep());
  setup3d();
  refreshEnvelope();
  draw3d();
  await refreshStatus();
  const tick = ts => {
    if (!S.alive()) { clearTimeout(S.pollTimer); return; }
    if (S.playing && S.result) {
      if (ts - S.lastTs > 40) { S.step = Math.min(maxStep(), S.step + 1); S.lastTs = ts; renderStep(); if (S.step >= maxStep()) { S.playing = false; updatePlay(); } }
    }
    S.frame = requestAnimationFrame(tick);
  };
  S.frame = requestAnimationFrame(tick);
  const statusLoop = async () => { if (!S.alive() || S.noServer) return; await refreshStatus(); S.pollTimer = setTimeout(statusLoop, 5000); };
  S.pollTimer = setTimeout(statusLoop, 5000);
}

// ------------------------------------------------------------------ server -------- //
async function api(path, opts) {
  const r = await fetch(API + path, {cache: 'no-store', ...opts});
  let body = null;
  try { body = await r.json(); } catch { body = null; }
  return {ok: r.ok, status: r.status, body};
}

async function refreshStatus() {
  let st = null;
  // [확실] only a loopback host can be the local lab server; a static host (e.g. GitHub Pages) is never probed
  const local = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
  if (local && !S.noServer) { try { const r = await api('/status'); if (r.ok && r.body && r.body.mode === 'local-real') st = r.body; else if (r.status === 404) S.noServer = true; } catch { st = null; } }
  if (!S.alive()) return;
  S.status = st;
  const box = $('#lab-mode');
  if (!st) {
    box.className = 'lab-mode off';
    box.innerHTML = '<b>STATIC PAGE · NO COMPUTATION.</b> No local lab server answered. Launching is disabled, and nothing here is a simulation result. To run the real loop on a machine with Isaac Lab and the frozen research checkout: <code>python3 lab/backend/lab_server.py</code>, then open the address it prints.';
    $('#lab-history').innerHTML = '<p class="muted">No server, no history.</p>';
  } else {
    const e = st.engine || {}, r = st.research || {};
    const problems = [...(r.problems || []), ...(e.problems || [])];
    const state = e.state || 'unknown';
    box.className = 'lab-mode ' + (state === 'ready' ? 'live' : state === 'busy' || state === 'starting' ? 'wait' : 'off');
    box.innerHTML = `<b>LOCAL REAL COMPUTATION · engine ${esc(state)}.</b> Research checkout <code>${esc((r.head || '').slice(0, 8))}</code> ${r.code_unchanged_vs_head ? '(closed-loop code unchanged vs HEAD)' : ''} · single-environment Isaac Lab · physics dt ${esc(e.physics_dt_s ?? '—')} s × ${esc(e.hold ?? '—')} per 0.02 s policy step.` +
      (state === 'starting' ? ' Isaac Lab takes about 1–2 minutes to start.' : '') + (problems.length ? '<br><b>Refused:</b> ' + problems.map(esc).join('; ') : '');
    loadHistory();
  }
  refreshButtons();
}

function refreshButtons() {
  const ok = S.status && S.status.engine && S.status.engine.state === 'ready' && S.arms.length > 0 && !S.pending;
  $('#lab-launch').disabled = !ok;
  $('#lab-launch').title = !S.status ? 'No local lab server' : S.arms.length ? '' : 'Pick at least one condition';
}

async function loadHistory() {
  const r = await api('/runs').catch(() => null);
  if (!r || !r.ok || !S.alive()) return;
  const runs = r.body.runs;
  $('#lab-history').innerHTML = runs.length ? '<div class="table-wrap"><table><thead><tr><th>Run</th><th>Bearing</th><th>Dist.</th><th>Aim</th><th>Speed</th><th>Seed</th><th>Conditions</th><th>D450 envelope</th><th>State</th><th></th></tr></thead><tbody>' + runs.map(x => `<tr><td><code>${esc(x.run_id)}</code></td><td>${fmt(x.request.bearing_deg, 1)}°</td><td>${fmt(x.request.distance_m, 1)}</td><td>${fmt(x.request.aim_dy_m, 2)}</td><td>${fmt(x.request.speed_m_s, 1)}</td><td>${esc(x.request.seed)}</td><td>${x.request.arms.map(a => esc(ARM_NAME[a])).join(', ')}</td><td>${x.inside_d450_envelope ? 'inside' : 'exploratory'}</td><td>${esc(x.state)}</td><td><button data-open="${esc(x.run_id)}">Open</button></td></tr>`).join('') + '</tbody></table></div>' : '<p class="muted">No runs yet.</p>';
  document.querySelectorAll('[data-open]').forEach(b => b.addEventListener('click', () => openRun(b.dataset.open)));
}

async function launch(body) {
  S.pending = true; refreshButtons();
  $('#lab-progress').textContent = 'Submitting…';
  const r = await api('/runs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}).catch(e => ({ok: false, body: {error: e.message}}));
  if (!r.ok) { S.pending = false; refreshButtons(); $('#lab-progress').textContent = 'Not started: ' + (r.body?.error || r.status) + (r.body?.problems ? ' — ' + r.body.problems.join('; ') : ''); return; }
  poll(r.body.run_id);
}

async function openRun(id) { S.pending = true; refreshButtons(); poll(id); }

async function poll(id) {
  if (!S.alive()) return;
  const r = await api('/runs/' + encodeURIComponent(id)).catch(() => null);
  if (!r || !r.ok) { S.pending = false; refreshButtons(); $('#lab-progress').textContent = 'Lost contact with the lab server.'; return; }
  const st = r.body.status;
  if (st.state === 'engine_done' && r.body.result) { S.pending = false; refreshButtons(); $('#lab-progress').textContent = ''; showResult(r.body); loadHistory(); return; }
  if (st.state === 'failed') { S.pending = false; refreshButtons(); $('#lab-progress').textContent = 'Run failed: ' + st.error; return; }
  const arm = st.current_arm ? ARM_NAME[st.current_arm] : '';
  $('#lab-progress').textContent = st.state === 'queued' ? 'Queued for the engine…' : `Running ${arm}: ${st.phase === 'replay' ? 'diagnostic GF replay (CPU)' : `physics step ${st.step ?? 0}/${st.steps ?? '?'}`} · done: ${(st.arms_done || []).map(a => ARM_NAME[a]).join(', ') || 'none'}`;
  setTimeout(() => poll(id), 1000);
}

// ------------------------------------------------------------------ results ------- //
function showResult(body) {
  S.run = body; S.result = body.result; S.step = 0; S.playing = false;
  const c = body.config, req = c.request;
  setCfg(req, false);
  const arms = S.result.arms.filter(a => a.series);
  $('#lab-results').hidden = false;
  $('#lab-run-title').textContent = `Run ${body.run_id}`;
  const env = c.envelope;
  const dl = (f, l) => `<a class="button" href="${API}/runs/${encodeURIComponent(body.run_id)}/download/${f}" download>${l}</a>`;
  $('#lab-downloads').innerHTML = dl('config.json', 'Config') + dl('result.json', 'Result log') + arms.map(a => dl(a.arm + '.npz', ARM_NAME[a.arm] + ' raw')).join('') + '<button id="lab-rerun">Re-run same config</button>';
  $('#lab-rerun').addEventListener('click', () => launch(c.rerun.body));
  const rows = arms.map(a => {
    const ev = a.events || {}, ag = a.replay_agreement;
    const outcome = a.hit ? '<b class="bad">HIT</b>' : '<b class="good">avoided</b>';
    const dodgeSide = ev.cmd_sign == null ? '—' : ev.cmd_sign > 0 ? 'left (+y)' : 'right (−y)';
    const ballSide = ev.side_at_alarm == null ? '—' : ev.side_at_alarm > 0 ? 'left' : 'right';
    return `<tr><td><span class="swatch" style="background:${ARM_COLOR[a.arm]}"></span>${esc(ARM_NAME[a.arm])}</td><td>${outcome}${a.fell ? ' · fell' : ''}</td><td>${fmt(ev.t_alarm_s, 2, ' s')}${ev.pre_launch_alarm ? ' (pre-launch)' : ''}</td><td>${fmt(ev.lead_s, 2, ' s')}</td><td>${ballSide}</td><td>${dodgeSide}</td><td>${fmt(ev.alarm_to_move_s, 2, ' s')}</td><td>${fmt(ev.lateral_at_arrival_m, 3, ' m')}</td><td title="${esc(a.failure_cause || '')}">${esc(a.failure_cause ? (CAUSE_EN[a.failure_cause] || a.failure_cause) : '—')}</td><td>${a.kind !== 'worker' ? 'n/a' : ag ? (ag.match ? 'matches live' : 'mismatch') : 'missing'}</td></tr>`;
  }).join('');
  $('#lab-table').innerHTML = `<div class="lab-badges"><span class="badge real">Real computation · Isaac Lab + research GF/TTC worker + R0clip</span><span class="badge">Exploratory · not D450/D452 evidence</span><span class="badge ${env.inside_d450_envelope ? '' : 'warn'}">${env.inside_d450_envelope ? 'Inside the D450 launch envelope (still a single new run)' : 'Outside the D450 envelope: ' + esc(env.reasons.join('; '))}</span><span class="badge">seed ${esc(req.seed)} · physics is not bit-reproducible (GPU contact solver)</span></div>
  <div class="table-wrap"><table><thead><tr><th>Condition</th><th>Outcome</th><th>Alarm</th><th>Lead</th><th>Decoded ball side</th><th>Dodge</th><th>Alarm→2 cm</th><th>Lateral at arrival</th><th>Failure cause (registered rule)</th><th>Diagnostic replay</th></tr></thead><tbody>${rows}</tbody></table></div>
  <p class="caption">Ball side and dodge use the robot frame at the alarm: + = left. Lead = arrival time − alarm time. Arrival is ${fmt(c.derived.flight_s, 2)} s after launch at t = ${fmt(req.launch_s, 2)} s. "Hit" is any ball contact with the robot body before the ball first touches the floor (research contact rule).</p>`;
  $('#lab-trace-arm').innerHTML = arms.map(a => `<option value="${a.arm}">${esc(ARM_NAME[a.arm])}</option>`).join('');
  const T = Math.max(...arms.map(a => a.series.steps));
  const slider = $('#lab-time'); slider.max = T - 1; slider.value = 0; slider.disabled = false; $('#lab-playbtn').disabled = false;
  $('#lab-3d-caption').textContent = 'Figures are recorded simulator body positions per condition, drawn as skeletons in the robot frame at launch (not mesh renders). The ball is the recorded PhysX ball.';
  S.step = Math.max(0, (arms[0].series.launch_step || 0) - 10);
  updatePlay(); renderStep();
  $('#lab-results').scrollIntoView({behavior: 'smooth', block: 'start'});
}

const maxStep = () => S.result ? Math.max(...S.result.arms.filter(a => a.series).map(a => a.series.steps)) - 1 : 0;
function updatePlay() { $('#lab-playbtn').textContent = S.playing ? '❚❚' : '▶'; $('#lab-time').value = S.step; }

function renderStep() {
  if (!S.result) return;
  const arms = S.result.arms.filter(a => a.series);
  const k = S.step;
  const t = (k + 1) * 0.02;
  $('#lab-clock').textContent = t.toFixed(2) + ' s';
  $('#lab-time').value = k;
  draw3d();
  const sel = arms.find(a => a.arm === $('#lab-trace-arm').value) || arms[0];
  drawCamera(sel, k);
  drawTimeline(sel, k);
  const s = sel.series, rp = s.replay && s.replay.agreement && s.replay.agreement.match ? s.replay : null;
  const ev = sel.events || {};
  const stage = t < ev.t_launch_s ? 'waiting for launch' : t < ev.t_arrive_s ? 'ball in flight' : 'after arrival';
  $('#lab-now').innerHTML = `<h3>At t = ${t.toFixed(2)} s · ${esc(ARM_NAME[sel.arm])}</h3><dl class="lab-dl">
    <dt>Phase</dt><dd>${stage}</dd>
    <dt>Ball angular size</dt><dd>${fmt(s.size_deg[k], 2, '°')}${s.detected ? '' : ''}</dd>
    <dt>LC4 input L / R</dt><dd>${rp ? fmt(rp.inputs.LC4_left?.[k], 0) + ' / ' + fmt(rp.inputs.LC4_right?.[k], 0) + ' Hz' : '—'}</dd>
    <dt>LPLC2 input L / R</dt><dd>${rp ? fmt(rp.inputs.LPLC2_left?.[k], 0) + ' / ' + fmt(rp.inputs.LPLC2_right?.[k], 0) + ' Hz' : '—'}</dd>
    <dt>GF spikes L / R (80 ms window)</dt><dd>${rp && rp.gf_left[k] != null ? fmt(rp.gf_left[k], 0) + ' / ' + fmt(rp.gf_right[k], 0) : sel.kind === 'worker' && sel.arm.startsWith('TTC') ? 'TTC: no GF' : '—'}</dd>
    <dt>Alarm score / threshold</dt><dd>${fmt(s.score[k], 3)} / ${rp ? fmt(rp.threshold, 3) : sel.signal_report ? fmt(sel.signal_report.threshold, 3) : '—'}</dd>
    <dt>Alarm (latched)</dt><dd>${s.alarm[k] ? '<b class="bad">ON</b>' : 'off'}</dd>
    <dt>Decoded side</dt><dd>${s.side[k] > 0 ? 'left' : s.side[k] < 0 ? 'right' : '—'}</dd>
    <dt>L4 lateral command</dt><dd>${fmt(s.cmd_vy[k], 2, ' m/s')}</dd>
    <dt>Ball contact force</dt><dd>${fmt(s.contact[k], 1, ' N')}${s.hit[k] ? ' · <b class="bad">hit</b>' : ''}</dd></dl>`;
}

function drawCamera(arm, k) {
  const cv = $('#lab-cam'), g = cv.getContext('2d'), c = arm.series.crops;
  g.fillStyle = '#172b3b'; g.fillRect(0, 0, cv.width, cv.height);
  $('#lab-cam-arm').textContent = ARM_NAME[arm.arm];
  const i = k - c.first_step;
  if (i < 0 || i >= c.frames.length) { g.fillStyle = '#9fb0bd'; g.font = '13px system-ui'; g.fillText('No crop stored for this step (only around the flight)', 16, 86); return; }
  const raw = atob(c.frames[i]), img = g.createImageData(c.cols, c.rows);
  for (let p = 0; p < raw.length; p++) { const v = raw.charCodeAt(p); img.data[4 * p] = img.data[4 * p + 1] = img.data[4 * p + 2] = v; img.data[4 * p + 3] = 255; }
  const off = document.createElement('canvas'); off.width = c.cols; off.height = c.rows; off.getContext('2d').putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false; g.drawImage(off, 0, 0, cv.width, cv.height);
  const uv = arm.series.ball_uv[k];
  if (uv && uv[2] > 0 && uv[1] < c.rows) { g.strokeStyle = '#ffb000'; g.lineWidth = 1.5; g.beginPath(); g.arc(uv[0] * cv.width / c.cols, uv[1] * cv.height / c.rows, 9, 0, 7); g.stroke(); }
}

function drawTimeline(arm, k) {
  const cv = $('#lab-timeline'), g = cv.getContext('2d'), W = cv.width, H = cv.height, s = arm.series;
  const rp = s.replay && s.replay.agreement && s.replay.agreement.match ? s.replay : null;
  g.clearRect(0, 0, W, H); g.fillStyle = '#fff'; g.fillRect(0, 0, W, H);
  const L = 150, R = W - 20, T = s.steps, x = i => L + (R - L) * i / (T - 1);
  const ev = arm.events || {};
  const rows = [
    {name: 'Visual input', sub: rp ? 'LC4+LPLC2 rate, Hz (L —, R - -)' : 'ball angular size, deg', series: rp ? [[sumKeys(rp.inputs, 'left'), '#087e8b', []], [sumKeys(rp.inputs, 'right'), '#ad572c', [5, 4]]] : [[s.size_deg, '#087e8b', []]]},
    {name: 'GF L / R', sub: rp && rp.gf_left[0] != null ? 'spikes per 80 ms window (L —, R - -)' : arm.arm.startsWith('TTC') ? 'TTC arm: integrator, no GF' : 'cumulative max (live)', series: rp && rp.gf_left[0] != null ? [[rp.gf_left, '#087e8b', []], [rp.gf_right, '#ad572c', [5, 4]]] : arm.arm.startsWith('TTC') && rp ? [[rp.ttc_rate, '#ad572c', []]] : [[s.cell_left, '#087e8b', []], [s.cell_right, '#ad572c', [5, 4]]]},
    {name: 'Alarm score', sub: 'decoder probability vs threshold; shaded = latched', series: [[s.score, '#172b3b', []]], thr: rp ? rp.threshold : arm.signal_report ? arm.signal_report.threshold : null, shade: s.alarm},
    {name: 'L4 command', sub: 'lateral m/s (+ = left)', series: [[s.cmd_vy, '#285ec4', []]], sym: true},
    {name: 'Robot lateral', sub: 'm from launch pose (+ = left)', series: [[lateral(s), '#285ec4', []]], sym: true},
    {name: 'Contact', sub: 'shaded = research hit flag; line = contact force at policy-step end, N (can miss a short impact)', series: [[s.contact, '#b3261e', []]], shade: s.hit}];
  const h = (H - 30) / rows.length;
  g.font = '12px system-ui'; g.textBaseline = 'middle';
  rows.forEach((row, r) => {
    const y0 = 10 + r * h, y1 = y0 + h - 14;
    g.fillStyle = '#172b3b'; g.fillText(row.name, 8, y0 + 10); g.fillStyle = '#526371'; g.font = '10px system-ui'; wrap(g, row.sub, 8, y0 + 26, L - 14); g.font = '12px system-ui';
    g.strokeStyle = '#d9e0e5'; g.strokeRect(L, y0, R - L, y1 - y0);
    const vals = row.series.flatMap(([v]) => v.filter(Number.isFinite));
    let lo = Math.min(0, ...vals), hi = Math.max(1e-6, ...vals, row.thr ?? -Infinity);
    if (row.sym) { const m = Math.max(Math.abs(lo), Math.abs(hi), 1e-3); lo = -m; hi = m; }
    const y = v => y1 - (y1 - y0) * (v - lo) / (hi - lo || 1);
    if (row.shade) { g.fillStyle = 'rgba(179,38,30,.10)'; row.shade.forEach((on, i) => { if (on) g.fillRect(x(i), y0, (R - L) / T + 0.5, y1 - y0); }); }
    if (row.thr != null) { g.strokeStyle = '#b3261e'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(L, y(row.thr)); g.lineTo(R, y(row.thr)); g.stroke(); g.setLineDash([]); }
    for (const [v, col, dash] of row.series) {
      g.strokeStyle = col; g.lineWidth = 1.6; g.setLineDash(dash); g.beginPath(); let pen = false;
      v.forEach((val, i) => { if (!Number.isFinite(val)) { pen = false; return; } pen ? g.lineTo(x(i), y(val)) : g.moveTo(x(i), y(val)); pen = true; });
      g.stroke(); g.setLineDash([]);
    }
    g.fillStyle = '#526371'; g.font = '10px system-ui'; g.fillText(fmtShort(hi), R - 40, y0 + 7); g.fillText(fmtShort(lo), R - 40, y1 - 6); g.font = '12px system-ui';
  });
  const marks = [['launch', ev.t_launch_s, '#526371'], ['GF view', ev.t_gf_entry_s, '#087e8b'], ['alarm', ev.t_alarm_s, '#b3261e'], ['arrival', ev.t_arrive_s, '#172b3b'], ['contact', ev.t_first_contact_s, '#b3261e']];
  g.font = '10px system-ui';
  marks.forEach(([n, t, col], j) => { if (t == null) return; const xi = x(t / 0.02 - 1); g.strokeStyle = col; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(xi, 6); g.lineTo(xi, H - 22); g.stroke(); g.setLineDash([]); g.fillStyle = col; g.fillText(n, xi + 3, H - 14 + (j % 2) * 9 - 4); });
  g.strokeStyle = '#ffb000'; g.lineWidth = 2; g.beginPath(); g.moveTo(x(k), 4); g.lineTo(x(k), H - 22); g.stroke(); g.lineWidth = 1;
  $('#lab-timeline-note').textContent = arm.kind !== 'worker' ? 'NO-DODGE has no detector: only the robot and contact rows carry data.' :
    rp ? 'Instantaneous LC4/LPLC2 rates and GF spike counts come from a CPU replay of the exact crops this run fed the worker. The replay reproduced the live alarm score (|Δ| ≤ 1e-4) and latch at every step. Decisions shown are the live run\'s.' :
      'The diagnostic replay did not reproduce the live run exactly, so instantaneous input/GF traces are hidden. The rows show live values only (cumulative max for GF).';
}
const sumKeys = (o, side) => { const ks = Object.keys(o).filter(k => k.endsWith('_' + side)); return ks.length ? o[ks[0]].map((_, i) => ks.reduce((a, k) => a + (o[k][i] ?? 0), 0)) : []; };
const fmtShort = v => Math.abs(v) >= 1000 ? (v / 1000).toFixed(1) + 'k' : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2);
function wrap(g, text, x0, y0, w) { let line = '', yy = y0; for (const word of text.split(' ')) { if (g.measureText(line + word).width > w) { g.fillText(line, x0, yy); line = ''; yy += 12; } line += word + ' '; } g.fillText(line, x0, yy); }
function lateral(s) { const q = s.root_quat[0], yaw = Math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])), ax = [-Math.sin(yaw), Math.cos(yaw)], p0 = s.root[0]; return s.root.map(p => (p[0] - p0[0]) * ax[0] + (p[1] - p0[1]) * ax[1]); }

// ------------------------------------------------------------------ 3D ------------ //
function setCfg(c, redraw = true) {
  for (const k of Object.keys(LIMITS)) if (c[k] !== undefined) { S.cfg[k] = Number(c[k]); $('#' + k).value = S.cfg[k]; }
  if (c.arms) { S.arms = [...c.arms]; document.querySelectorAll('input[name=arm]').forEach(cb => { cb.checked = S.arms.includes(cb.value); }); }
  refreshEnvelope(); refreshButtons(); if (redraw) draw3d();
}

function refreshEnvelope() {
  const c = S.cfg, why = [], b = Math.abs(c.bearing_deg);
  if (b < 0.25 || b > 26) why.push('|bearing| outside 0.25–26°');
  if (Math.abs(c.distance_m - 6) > 1e-6) why.push('distance ≠ 6 m');
  if (Math.abs(c.speed_m_s - 10) > 1e-6) why.push('speed ≠ 10 m/s');
  if (Math.abs(Math.abs(c.aim_dy_m) - 0.15) > 1e-6) why.push('|aim| ≠ 0.15 m'); else if (b >= 5 && (c.aim_dy_m > 0) !== (c.bearing_deg > 0)) why.push('aim not on the approach side');
  if (c.launch_s < 1 - 1e-9 || c.launch_s > 1.5 + 1e-9) why.push('launch outside 1.0–1.5 s');
  const lim = Object.entries(LIMITS).filter(([k, [lo, hi]]) => !(c[k] >= lo && c[k] <= hi)).map(([k]) => k);
  const fov = Math.abs(c.bearing_deg) > 33.7 ? ' The head camera sees about ±33.7°, so this ball may never be seen.' : '';
  $('#lab-envelope').innerHTML = lim.length ? `<b class="bad">Outside the demo limits:</b> ${lim.join(', ')}` : why.length ? `<b>Exploratory geometry.</b> Differs from the D450 envelope: ${why.join('; ')}. The decoders and thresholds were calibrated at 10 m/s from 6 m.${fov}` : `<b>Inside the D450 launch envelope.</b> A new launch here is still one exploratory run, not a D450 data point.${fov}`;
  S.limitBad = lim.length > 0;
  if ($('#lab-launch')) $('#lab-launch').disabled = $('#lab-launch').disabled || S.limitBad;
}

function setup3d() {
  const cv = $('#lab-3d');
  const resize = () => { const w = Math.min(900, cv.parentElement.clientWidth - 2 || 900); cv.width = Math.max(300, w); cv.height = Math.round(cv.width * 0.62); draw3d(); };
  window.addEventListener('resize', () => { if (S.alive()) resize(); });
  resize();
  cv.addEventListener('contextmenu', e => e.preventDefault());
  // [확실] test hook: world point (robot frame, m) → CSS pixel position on the page
  cv.labProject = p => { const q = project(p, camBasis(), cv), r = cv.getBoundingClientRect(); return q ? [r.left + q[0] * r.width / cv.width, r.top + q[1] * r.height / cv.height] : null; };
  cv.addEventListener('pointerdown', e => {
    cv.setPointerCapture(e.pointerId);
    const orbit = e.button === 2 || e.shiftKey || e.button === 1;
    if (orbit) { S.drag = {mode: 'orbit', x: e.clientX, y: e.clientY, az: S.cam.az, el: S.cam.el}; return; }
    if (S.pending) return;
    const p = pick(e); if (!p) return;
    S.drag = {mode: 'launch', p, q: p};
  });
  cv.addEventListener('pointermove', e => {
    if (!S.drag) return;
    if (S.drag.mode === 'orbit') { S.cam.az = S.drag.az - (e.clientX - S.drag.x) * 0.01; S.cam.el = Math.max(0.08, Math.min(1.45, S.drag.el + (e.clientY - S.drag.y) * 0.01)); draw3d(); return; }
    const q = pick(e); if (q) { S.drag.q = q; applyDrag(); }
  });
  const end = () => { if (S.drag && S.drag.mode === 'launch') applyDrag(true); S.drag = null; draw3d(); };
  cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
  cv.addEventListener('wheel', e => { e.preventDefault(); S.cam.dist = Math.max(3, Math.min(30, S.cam.dist * (1 + Math.sign(e.deltaY) * 0.1))); draw3d(); }, {passive: false});
  cv.addEventListener('keydown', e => { const k = {ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05]}[e.key]; if (k) { e.preventDefault(); S.cam.az += k[0]; S.cam.el = Math.max(0.08, Math.min(1.45, S.cam.el + k[1])); draw3d(); } });
}

function applyDrag() {
  const {p, q} = S.drag;
  let aim = S.cfg.aim_dy_m;
  const dx = q[0] - p[0], dy = q[1] - p[1];
  if (Math.hypot(dx, dy) > 0.3 && dx < -0.05) { const t = -p[0] / dx; aim = p[1] + t * dy; }
  aim = Math.max(-0.6, Math.min(0.6, aim));
  const bx = p[0], by = p[1] - aim;
  if (bx <= 0.5) return;
  setCfg({aim_dy_m: round(aim, 3), bearing_deg: round(Math.atan2(by, bx) * 180 / Math.PI, 2), distance_m: round(Math.min(12, Math.max(2, Math.hypot(bx, by))), 2)}, true);
}
const round = (v, d) => Math.round(v * 10 ** d) / 10 ** d;

function camBasis() {
  const {az, el, dist, target} = S.cam;
  const eye = [target[0] + dist * Math.cos(el) * Math.cos(az), target[1] + dist * Math.cos(el) * Math.sin(az), target[2] + dist * Math.sin(el)];
  const f = norm(sub(target, eye)), r = norm(cross(f, [0, 0, 1])), u = cross(r, f);
  return {eye, f, r, u};
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], norm = a => { const n = Math.hypot(...a) || 1; return a.map(v => v / n); };
function project(p, B, cv) { const d = sub(p, B.eye), z = dot(d, B.f); if (z < 0.05) return null; const s = cv.height * 1.1 / z; return [cv.width / 2 + dot(d, B.r) * s, cv.height / 2 - dot(d, B.u) * s, z]; }
function pick(e) {
  const cv = $('#lab-3d'), rect = cv.getBoundingClientRect(), B = camBasis();
  const sx = (e.clientX - rect.left) * cv.width / rect.width, sy = (e.clientY - rect.top) * cv.height / rect.height;
  const k = cv.height * 1.1, dir = norm([0, 1, 2].map(i => B.f[i] + B.r[i] * (sx - cv.width / 2) / k - B.u[i] * (sy - cv.height / 2) / k));
  if (dir[2] >= -1e-4) return null; const t = -B.eye[2] / dir[2]; return [B.eye[0] + t * dir[0], B.eye[1] + t * dir[1], 0];
}

// robot frame at launch: x forward, y left (same frame as the launch parameters)
function robotFrame(series) {
  const k = Math.min(series.launch_step, series.steps - 1), q = series.root_quat[k];
  const yaw = Math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])), o = series.root[k], c = Math.cos(-yaw), s = Math.sin(-yaw);
  return p => { const dx = p[0] - o[0], dy = p[1] - o[1]; return [dx * c - dy * s, dx * s + dy * c, p[2]]; };
}

function draw3d() {
  const cv = $('#lab-3d'); if (!cv || !S) return;
  const g = cv.getContext('2d'), B = camBasis(), P = p => project(p, B, cv);
  g.fillStyle = '#f3f5f7'; g.fillRect(0, 0, cv.width, cv.height);
  g.strokeStyle = '#d9e0e5'; g.lineWidth = 1;
  for (let i = -6; i <= 14; i++) { line3(g, P, [i, -8, 0], [i, 8, 0]); }
  for (let j = -8; j <= 8; j++) { line3(g, P, [-6, j, 0], [14, j, 0]); }
  g.strokeStyle = '#9fb0bd'; line3(g, P, [0, -1.2, 0], [0, 1.2, 0]);
  label(g, P([0, 1.35, 0]), 'robot lateral axis (aim line)', '#526371');
  const c = S.cfg, b = c.bearing_deg * Math.PI / 180, aim = [0, c.aim_dy_m, 0], L = [c.distance_m * Math.cos(b), c.aim_dy_m + c.distance_m * Math.sin(b), 0];
  // camera field of view wedge (±33.7°) from the head
  g.fillStyle = 'rgba(8,126,139,.06)'; poly(g, [P([0, 0, 0.02]), P([14 * Math.cos(0.588), 14 * Math.sin(0.588), 0.02]), P([14 * Math.cos(-0.588), 14 * Math.sin(-0.588), 0.02])]);
  label(g, P([9, 0, 0]), 'head-camera view ±33.7°', '#087e8b');
  const showRun = S.result && S.result.arms.some(a => a.series);
  if (showRun) {
    const arms = S.result.arms.filter(a => a.series), tf = robotFrame(arms[0].series), k = S.step;
    for (const a of arms) {
      const s = a.series, tfa = robotFrame(s), names = S.result.engine && S.result.engine.body_names;
      if (!names) continue;
      const idx = Object.fromEntries(names.map((n, i) => [n, i])), body = s.bodies[Math.min(k, s.steps - 1)].map(tfa);
      g.strokeStyle = ARM_COLOR[a.arm]; g.lineWidth = 4; g.lineCap = 'round';
      for (const [u, v] of BONES) if (idx[u] !== undefined && idx[v] !== undefined) line3(g, P, body[idx[u]], body[idx[v]]);
      const h = P(body[idx.head_link]); if (h) { g.fillStyle = ARM_COLOR[a.arm]; g.beginPath(); g.arc(h[0], h[1], 7, 0, 7); g.fill(); }
      const trail = s.root.slice(0, k + 1).map(tfa);
      g.lineWidth = 1.5; g.globalAlpha = .6; for (let i = 1; i < trail.length; i++) line3(g, P, [trail[i - 1][0], trail[i - 1][1], 0.01], [trail[i][0], trail[i][1], 0.01]); g.globalAlpha = 1;
    }
    for (const a of arms) {
      const s = a.series, tfa = robotFrame(s), bp = tfa(s.ball[Math.min(k, s.steps - 1)]);
      if (Math.hypot(bp[0], bp[1]) < 30) { const q = P(bp); if (q) { const r = Math.max(3, cv.height * 1.1 * 0.11 / q[2]); g.fillStyle = s.hit[k] ? '#b3261e' : '#ffb000'; g.strokeStyle = ARM_COLOR[a.arm]; g.lineWidth = 2; g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.fill(); g.stroke(); } }
      if (s.alarm[k]) { const j = arms.indexOf(a), hd = tfa(s.bodies[k][(S.result.engine.body_names || []).indexOf('head_link')]); label(g, P([hd[0], hd[1], hd[2] + 0.35 + 0.22 * j]), 'ALARM · ' + ARM_NAME[a.arm], ARM_COLOR[a.arm]); }
    }
    void tf;
  } else {
    g.strokeStyle = '#172b3b'; g.lineWidth = 6; g.lineCap = 'round'; line3(g, P, [0, 0, 0], [0, 0, 1.0]); const h = P([0, 0, 1.15]); if (h) { g.fillStyle = '#172b3b'; g.beginPath(); g.arc(h[0], h[1], 7, 0, 7); g.fill(); }
    label(g, P([0, 0, 1.45]), 'G1 position (placeholder marker)', '#172b3b');
  }
  // planned launch: start, path, aim point
  g.strokeStyle = '#ad572c'; g.lineWidth = 2; g.setLineDash([6, 5]); line3(g, P, [L[0], L[1], 0.55], [aim[0], aim[1], 0.55]); g.setLineDash([]);
  g.strokeStyle = 'rgba(173,87,44,.5)'; line3(g, P, L, [L[0], L[1], 0.55]);
  const lp = P([L[0], L[1], 0.55]); if (lp) { g.fillStyle = '#ad572c'; g.beginPath(); g.arc(lp[0], lp[1], 7, 0, 7); g.fill(); label(g, P([L[0], L[1], 0.95]), `launch · ${c.bearing_deg.toFixed(1)}° · ${c.distance_m.toFixed(1)} m · ${c.speed_m_s.toFixed(1)} m/s`, '#ad572c'); }
  const ap = P([aim[0], aim[1], 0]); if (ap) { g.strokeStyle = '#ad572c'; g.lineWidth = 2; g.beginPath(); g.moveTo(ap[0] - 6, ap[1] - 6); g.lineTo(ap[0] + 6, ap[1] + 6); g.moveTo(ap[0] + 6, ap[1] - 6); g.lineTo(ap[0] - 6, ap[1] + 6); g.stroke(); label(g, P([0, aim[1], -0.25]), `aim ${c.aim_dy_m.toFixed(2)} m`, '#ad572c'); }
  label(g, P([3, 0, 0]), 'forward +x', '#9fb0bd'); label(g, P([0, 3, 0]), 'left +y', '#9fb0bd');
}
function line3(g, P, a, b) { const p = P(a), q = P(b); if (!p || !q) return; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); }
function poly(g, pts) { if (pts.some(p => !p)) return; g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.closePath(); g.fill(); }
function label(g, p, text, col) { if (!p) return; g.font = '12px system-ui'; g.fillStyle = col; g.fillText(text, p[0] + 6, p[1]); }

window.LoomingLab = {view, bind};
})();
