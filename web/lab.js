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
  <p class="lede">Place a ball in 3D and follow one causal chain: visual features → LC4/LPLC2 input → GF circuit → alarm decoder → L4 dodge command → Unitree G1 R0clip policy → contact judgment. Four modes are kept strictly apart. <b>Robot dodge</b> shows real runs of the full loop that were computed in advance for a grid of launches. <b>Recorded replay</b> plays the registered D450 episodes. <b>Local real computation</b> runs a new exploratory episode on your machine. <b>Remote real computation</b> is planned and not available.</p></div>
  <div class="lab-tabs" role="tablist" aria-label="Computation mode">
    <button role="tab" id="tab-gallery" data-mode="gallery" aria-controls="lab-results"><span class="tab-dot gallery"></span><b>Robot dodge</b><small>precomputed real runs · works on any host</small></button>
    <button role="tab" id="tab-replay" data-mode="replay" aria-controls="lab-replay"><span class="tab-dot replay"></span><b>Recorded replay</b><small>registered D450 run · works on any host</small></button>
    <button role="tab" id="tab-local" data-mode="local" aria-controls="lab-results"><span class="tab-dot local"></span><b>Local real computation</b><small>needs the lab server on this machine</small></button>
    <button role="tab" id="tab-remote" data-mode="remote" aria-controls="lab-remote"><span class="tab-dot remote"></span><b>Remote real computation</b><small>planned · not available</small></button>
  </div>
  <div id="lab-mode" class="lab-mode" role="status" aria-live="polite">Checking for a local lab server…</div>
  <div class="lab-grid">
    <section class="frame lab-stage" aria-label="3D launch editor">
      <div class="lab-stage-head"><strong id="lab-stage-title">3D launch editor</strong><span id="lab-stage-note" class="muted">Drag on the floor: press at the launch point, release toward the aim. Right-drag or Shift-drag orbits. Wheel zooms.</span></div>
      <div id="lab-gview" class="lab-gview" hidden><button id="gv-video" class="chip on" aria-pressed="true">Real G1 video</button><button id="gv-skel" class="chip" aria-pressed="false">3D skeleton</button><span class="muted" id="gv-note">rendered from this run's recorded joint angles · 0.5× speed</span></div>
      <video id="lab-gvideo" class="lab-gvideo" muted playsinline preload="auto" hidden aria-label="Real G1 appearance rendered from the recorded run"></video>
      <canvas id="lab-3d" width="900" height="560" tabindex="0" aria-label="3D scene. The numeric fields set the same launch."></canvas>
      <div class="lab-play"><button id="lab-playbtn" disabled aria-label="Play recorded run">▶</button><input id="lab-time" type="range" min="0" max="0" value="0" disabled aria-label="Run time"><output id="lab-clock">—</output></div>
      <p class="caption" id="lab-3d-caption">Before a run, the robot is a placeholder marker. After a run, the figure is drawn from recorded simulator body positions (a skeleton, not a mesh render).</p>
    </section>
    <section class="frame lab-controls" aria-label="Launch settings">
      <h2>Launch</h2>
      <div id="lab-gallery-pick" class="lab-gpick" hidden>
        <p class="caption">Pick where the ball comes from. Each choice opens one real run that was computed in advance under the D450 conditions (6 m, 10 m/s, aimed 15 cm to the approach side, launch at 1.2 s), with the GF circuit and the symmetric decoder G1sym.</p>
        <div class="lab-gpick-row"><span>Ball comes from</span><div id="gp-bearing" class="lab-chips" role="group" aria-label="Ball direction"></div></div>
        <div class="lab-gpick-row"><span>Aimed at</span><div id="gp-aim" class="lab-chips" role="group" aria-label="Aim point"></div></div>
        <div class="lab-gpick-row"><span>Highlight condition</span><div id="gp-arm" class="lab-chips" role="group" aria-label="Condition to highlight"></div></div>
        <p id="gp-status" class="caption" aria-live="polite"></p>
      </div>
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
      <div class="lab-buttons"><button id="lab-find" class="primary">Show recorded ball</button><button id="lab-launch" class="primary" disabled>Launch (real computation)</button><button id="lab-remote-btn" class="primary" disabled>Remote run (not available)</button><button id="lab-example">D450-like example</button></div>
      <p class="caption" id="lab-mode-note"></p>
      <p class="caption" id="lab-progress" aria-live="polite"></p>
      <details class="lab-explain"><summary>What each condition uses</summary>
        <ul><li><b>G0</b>: GF circuit, registered alarm decoder <code>f3_alarm_decoders.json</code>, threshold from <code>f3_alarm_timing_v5c_pooled_fa010.json</code>.</li>
        <li><b>G1sym</b>: the same GF circuit with the symmetric decoder <code>d443/alarm_decoders_g1sym.json</code> and <code>d443/alarm_timing_g1sym.json</code>.</li>
        <li><b>TTC ⑦-d321</b>: engineered time-to-contact integrator, no connectome, D321 calibration.</li>
        <li><b>NO-DODGE</b>: command 0, a contact reference only.</li></ul>
        <p>The server reads the definitions from the frozen research code and refuses to run if they differ. The exact file hashes are written into each run's <code>config.json</code>.</p></details>
    </section>
  </div>
  <section id="lab-replay" class="lab-results" role="tabpanel" aria-labelledby="tab-replay" hidden>
    <div class="lab-results-head"><div><p class="eyebrow replay">Recorded replay · registered run · not a new computation</p><h2 id="rp-title">Recorded balls</h2></div><div id="rp-links" class="lab-downloads"></div></div>
    <label class="lab-run-pick">Recorded run <select id="rp-run"><option value="d450">D450 confirmation run · 256 balls</option><option value="d452">D452 mirror-pair run · 96 pairs = 192 balls</option></select></label>
    <div id="rp-match" class="lab-match" aria-live="polite"></div>
    <div id="rp-stale" class="rp-stale" role="status" hidden></div>
    <div id="rp-table"></div>
    <div class="lab-grid2">
      <figure class="frame lab-camera"><figcaption><strong>Recorded launch conditions</strong> <span class="muted" id="rp-map-n">recorded balls · colour = outcome of</span> <select id="rp-map-arm"></select><br><small>Every point is an archived episode (10 m/s, 6 m, aim ±0.15 m). The cross is your setting. Click a point to replay it.</small></figcaption><canvas id="rp-map" width="560" height="360" aria-label="Map of recorded launch conditions"></canvas></figure>
      <div class="frame lab-now" id="rp-now"><p class="muted">Pick a recorded ball to see its signals.</p></div>
    </div>
    <figure class="frame lab-timeline lab-replay-signals"><figcaption><strong>Recorded signals</strong> <span class="muted">condition:</span> <select id="rp-arm"></select></figcaption>
      <canvas id="rp-timeline" width="1200" height="470" aria-label="Recorded time series"></canvas>
      <p class="caption">Archived per-step values (20 ms) of the registered run: alarm score, latch, decoded side, L4 command, robot root and ball contact. Camera crops, instantaneous GF spikes and limb positions were not recorded in that run, so they are not shown. Nothing here is recomputed.</p></figure>
  </section>
  <section id="lab-remote" class="frame lab-remote" role="tabpanel" aria-labelledby="tab-remote" hidden>
    <h2>Remote real computation · planned, not available</h2>
    <p>No public GPU service exists for this loop. A remote version would run the same frozen code as Local real computation, one queued job at a time per GPU, with sign-in, quotas and time limits. The design, resource figures and cost inputs are in <code>lab/REMOTE_GPU_DESIGN.md</code>. Until such a service is approved and deployed, this button stays disabled. No request leaves your browser.</p>
  </section>
  <section id="lab-results" class="lab-results" role="tabpanel" aria-labelledby="tab-local" hidden>
    <div class="lab-results-head"><div><p class="eyebrow" id="lab-results-eyebrow">This run · real computation · exploratory</p><h2 id="lab-run-title">Run</h2></div><div id="lab-downloads" class="lab-downloads"></div></div>
    <div id="lab-table"></div>
    <div class="lab-grid2">
      <figure class="frame lab-camera"><figcaption><strong>What the detector saw</strong> <span class="muted" id="lab-cam-arm"></span><br><small>Grey head-camera crop (55 × 160) fed to the worker at this step. Shown only around the flight.</small></figcaption><canvas id="lab-cam" width="480" height="165"></canvas></figure>
      <div class="frame lab-now" id="lab-now"></div>
    </div>
    <figure class="frame lab-timeline"><figcaption><strong>Signal chain over time</strong> <span class="muted">Select a condition to trace:</span> <select id="lab-trace-arm"></select></figcaption>
      <canvas id="lab-timeline" width="1200" height="620" aria-label="Time series of the selected condition"></canvas>
      <p class="caption" id="lab-timeline-note"></p></figure>
  </section>
  <section id="lab-history-box" class="frame lab-history"><h2>Runs on this machine</h2><div id="lab-history"><p class="muted">No server, no history.</p></div></section>
  <section class="lab-pages"><h2>What runs where</h2><p>On a static host such as GitHub Pages, <b>Robot dodge</b> and <b>Recorded replay</b> work. Robot dodge plays real runs that were computed in advance; Recorded replay plays archived D450/D452 episodes. Neither computes anything new in your browser. A new launch geometry needs Isaac Lab/PhysX with an RTX camera, the R0clip checkpoint and the brian2 GF circuit. Today those run only through the local lab server. The assessment is in <code>lab/PAGES_FEASIBILITY.md</code>.</p></section>`;
}

async function bind(alive) {
  S = {alive, mode: 'gallery', gsel: {bearing: 13, aim: 0.15}, rrun: 'd450', rindex: null, replay: null, cfg: {...D450_EXAMPLE}, arms: ['G0'], status: null, run: null, result: null, step: 0, playing: false,
    cam: {az: Math.PI + 0.55, el: 0.5, dist: 10, target: [3.2, 0, 0.3]}, drag: null, lastTs: 0, frame: null, pollTimer: null};
  for (const k of Object.keys(LIMITS)) { const el = $('#' + k); el.value = S.cfg[k]; el.addEventListener('input', () => { const v = Number(el.value); if (Number.isFinite(v)) { S.cfg[k] = v; refreshEnvelope(); if (S.mode === 'replay') refreshMatch(); draw3d(); } }); }
  document.querySelectorAll('input[name=arm]').forEach(cb => cb.addEventListener('change', () => { S.arms = [...document.querySelectorAll('input[name=arm]:checked')].map(x => x.value); refreshButtons(); }));
  $('#lab-example').addEventListener('click', () => setCfg(D450_EXAMPLE));
  const tabs = [...document.querySelectorAll('.lab-tabs [data-mode]')];
  tabs.forEach((b, i) => { b.addEventListener('click', () => setMode(b.dataset.mode)); b.addEventListener('keydown', e => { const d = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (d) { e.preventDefault(); const n = tabs[(i + d + tabs.length) % tabs.length]; n.focus(); setMode(n.dataset.mode); } }); });
  $('#lab-find').addEventListener('click', () => { const m = S.matches && S.matches.ok && S.matches.list[0]; if (m) loadBall(m.b.file); });
  $('#rp-arm').addEventListener('change', () => renderStep());
  $('#rp-map-arm').addEventListener('change', () => drawMap());
  $('#rp-map').addEventListener('click', mapClick);
  $('#rp-run').addEventListener('change', async e => { S.replay = null; S.step = 0; $('#rp-table').innerHTML = ''; $('#rp-links').innerHTML = ''; $('#rp-title').textContent = 'Recorded balls'; $('#rp-now').innerHTML = '<p class="muted">Pick a recorded ball to see its signals.</p>'; await loadIndex(e.target.value); setMode('replay'); });
  $('#lab-launch').addEventListener('click', () => launch({...S.cfg, arms: S.arms}));
  $('#lab-time').addEventListener('input', e => { S.step = Number(e.target.value); S.playing = false; if (useVideo()) { const v = $('#lab-gvideo'); v.pause(); v.currentTime = (S.step + 0.5) * 0.02; } updatePlay(); renderStep(); });
  $('#lab-playbtn').addEventListener('click', () => { if (!active()) return; if (S.step >= maxStep()) S.step = 0; S.playing = !S.playing; if (useVideo()) { const v = $('#lab-gvideo'); if (S.playing) { v.currentTime = (S.step + 0.5) * 0.02; v.play().catch(() => {}); } else v.pause(); } updatePlay(); });
  $('#gv-video').addEventListener('click', () => setGView(true));
  $('#gv-skel').addEventListener('click', () => setGView(false));
  $('#lab-gvideo').addEventListener('ended', () => { S.playing = false; S.step = maxStep(); updatePlay(); renderStep(); });
  $('#lab-trace-arm').addEventListener('change', () => { S.garm = $('#lab-trace-arm').value; if (S.mode === 'gallery') { renderGalleryPick(); syncVideo(); } renderStep(); });
  setup3d();
  refreshEnvelope();
  draw3d();
  await loadIndex();
  await loadGalleryIndex();
  setMode(location.hash.split('/')[1] || 'gallery', false);
  await refreshStatus();
  const tick = ts => {
    if (!S.alive()) { clearTimeout(S.pollTimer); return; }
    if (S.playing && active() && useVideo()) {
      const v = $('#lab-gvideo'), k = Math.min(maxStep(), Math.floor(v.currentTime / 0.02));
      if (k !== S.step) { S.step = k; renderStep(); }
    } else if (S.playing && active()) {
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
  if (st) loadHistory(); else $('#lab-history').innerHTML = '<p class="muted">No server, no history.</p>';
  renderBanner();
  refreshButtons();
}

function renderBanner() {
  const box = $('#lab-mode'), st = S.status;
  if (S.mode === 'gallery') {
    box.className = 'lab-mode gallery';
    box.innerHTML = '<b>ROBOT DODGE · PRECOMPUTED REAL RUNS.</b> Each choice opens one run of the full loop (head camera → LC4/LPLC2 → GF circuit or TTC → alarm → G1 dodge → contact) that was computed in advance with Isaac Lab and the frozen research code. Your browser only plays it back. These runs are exploratory and are not part of the D450/D452 results. One run per setting: a re-run can change an outcome that sits near the alarm threshold.';
    return;
  }
  if (S.mode === 'replay') {
    box.className = 'lab-mode replay';
    box.innerHTML = `<b>RECORDED REPLAY · NO COMPUTATION.</b> You are browsing archived episodes of a registered run (${esc(RUN_TITLE[S.rrun] || S.rrun)} × G0/G1sym/TTC, seed fixed by its plan). Settings choose which recorded ball to show. A setting outside the recorded conditions is reported as unsupported and is never filled in with a different ball.`;
    return;
  }
  if (S.mode === 'remote') {
    box.className = 'lab-mode off';
    box.innerHTML = '<b>REMOTE REAL COMPUTATION · NOT AVAILABLE.</b> Planned only. No service is deployed and nothing is sent anywhere.';
    return;
  }
  if (!st) {
    box.className = 'lab-mode off';
    box.innerHTML = '<b>LOCAL REAL COMPUTATION · NO SERVER.</b> No local lab server answered, so launching is disabled and no new result can appear. To run the real loop on a machine with Isaac Lab and the frozen research checkout: <code>python3 lab/backend/lab_server.py</code>, then open the address it prints.';
    return;
  }
  const e = st.engine || {}, r = st.research || {};
  const problems = [...(r.problems || []), ...(e.problems || [])];
  const state = e.state || 'unknown';
  const stopped = ['stopped', 'exited', 'idle_stopped'].includes(state);   // 'off' = server started with --no-engine: no start button
  box.className = 'lab-mode ' + (state === 'ready' ? 'live' : state === 'busy' || state === 'starting' ? 'wait' : 'off');
  box.innerHTML = `<b>LOCAL REAL COMPUTATION · engine ${esc(state.replace('_', ' '))}.</b> Research checkout <code>${esc((r.head || '').slice(0, 8))}</code> ${r.code_unchanged_vs_head ? '(closed-loop code unchanged vs HEAD)' : ''} · single-environment Isaac Lab` +
    (e.physics_dt_s ? ` · physics dt ${esc(e.physics_dt_s)} s × ${esc(e.hold)} per 0.02 s policy step` : '') +
    (e.idle_minutes ? ` · stops itself after ${esc(e.idle_minutes)} idle minutes to free the GPU` : '') +
    (state === 'starting' ? '. Isaac Lab takes from about 15 s (warm) to a few minutes (cold) to start.' : '') +
    (stopped ? ' <button id="lab-engine-start">Start engine</button>' : '') +
    (problems.length ? '<br><b>Refused:</b> ' + problems.map(esc).join('; ') : '');
  const sb = $('#lab-engine-start');
  if (sb) sb.addEventListener('click', async () => { sb.disabled = true; const r2 = await api('/engine/start', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'}).catch(() => null); if (!r2 || !r2.ok) box.insertAdjacentHTML('beforeend', '<br>Could not start: ' + esc(r2?.body?.error || 'no answer')); setTimeout(refreshStatus, 1500); });
}

function refreshButtons() {
  if (!$('#lab-launch')) return;
  const ok = S.mode === 'local' && S.status && S.status.engine && S.status.engine.state === 'ready' && S.arms.length > 0 && !S.pending;
  $('#lab-launch').disabled = !ok;
  $('#lab-launch').title = !S.status ? 'No local lab server' : S.arms.length ? '' : 'Pick at least one condition';
}

async function loadHistory() {
  const r = await api('/runs').catch(() => null);
  if (!r || !r.ok || !S.alive()) return;
  const runs = r.body.runs;
  const sum = x => x.summary ? Object.entries(x.summary).map(([a, v]) => `${esc(ARM_NAME[a])}: ${v.hit ? 'hit' : 'avoid'}${v.t_alarm_s == null ? '' : ' @' + fmt(v.t_alarm_s, 2)}`).join('<br>') : '—';
  let html = runs.length ? '<div class="table-wrap"><table><thead><tr><th>Run</th><th>Bearing</th><th>Dist.</th><th>Aim</th><th>Speed</th><th>Launch</th><th>Seed</th><th>D450 envelope</th><th>Result (alarm s)</th><th>State</th><th></th></tr></thead><tbody>' + runs.map(x => `<tr><td><code>${esc(x.run_id)}</code></td><td>${fmt(x.request.bearing_deg, 1)}°</td><td>${fmt(x.request.distance_m, 1)}</td><td>${fmt(x.request.aim_dy_m, 2)}</td><td>${fmt(x.request.speed_m_s, 1)}</td><td>${fmt(x.request.launch_s, 2)}</td><td>${esc(x.request.seed)}</td><td>${x.inside_d450_envelope ? 'inside' : 'exploratory'}</td><td>${sum(x)}</td><td>${esc(x.state)}</td><td><button data-open="${esc(x.run_id)}">Open</button></td></tr>`).join('') + '</tbody></table></div>' : '<p class="muted">No runs yet.</p>';
  // [확실] reproducibility: identical configuration (geometry, speed, launch, seed) run more than once
  const groups = {};
  for (const x of runs) if (x.summary) (groups[x.config_key] ??= []).push(x);
  const rep = Object.values(groups).filter(g => g.length > 1);
  if (rep.length) {
    html += '<h3 class="lab-h3">Same configuration, repeated</h3><p class="caption">Physics, the neural seed and the diagnostic replay repeat exactly. RTX camera frames of the moving ball do not, so the alarm can move by several steps, and near the threshold the outcome can change (measured: G0 hit, hit, avoid for one setting). Each row compares runs whose settings are identical.</p><div class="table-wrap"><table><thead><tr><th>Setting</th><th>Runs</th>' + ['G0', 'G1sym', 'TTC_d321', 'NO_DODGE'].map(a => `<th>${ARM_NAME[a]}: outcomes · alarm times (spread)</th>`).join('') + '</tr></thead><tbody>' +
      rep.map(g => { const q = g[0].request; return `<tr><td>${fmt(q.bearing_deg, 1)}°, aim ${fmt(q.aim_dy_m, 2)}, ${fmt(q.speed_m_s, 1)} m/s, ${fmt(q.distance_m, 1)} m, launch ${fmt(q.launch_s, 2)} s, seed ${esc(q.seed)}</td><td>${g.length}</td>` + ['G0', 'G1sym', 'TTC_d321', 'NO_DODGE'].map(a => { const v = g.map(x => x.summary[a]).filter(Boolean); if (!v.length) return '<td>—</td>'; const ts = v.map(y => y.t_alarm_s).filter(t => t != null); const spread = ts.length > 1 ? Math.max(...ts) - Math.min(...ts) : 0; return `<td>${v.map(y => y.hit ? 'hit' : 'avoid').join(', ')} · ${ts.map(t => fmt(t, 2)).join(', ') || 'no alarm'}${ts.length > 1 ? ` (${fmt(spread, 2)} s)` : ''}</td>`; }).join('') + '</tr>'; }).join('') + '</tbody></table></div>';
  }
  $('#lab-history').innerHTML = html;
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
  $('#lab-results').hidden = !(S.mode === 'local' || S.mode === 'gallery');
  $('#lab-run-title').textContent = `Run ${body.run_id}`;
  $('#lab-results-eyebrow').textContent = S.mode === 'gallery' ? 'Precomputed real run · exploratory · not a new computation in your browser' : 'This run · real computation · exploratory';
  const env = c.envelope;
  const gal = S.mode === 'gallery';
  const dl = (f, l) => gal ? `<a class="button" href="${GBASE}${encodeURIComponent(body.run_id)}/${f === 'config.json' || f === 'result.json' ? 'run.json' : f}" download>${l}</a>` : `<a class="button" href="${API}/runs/${encodeURIComponent(body.run_id)}/download/${f}" download>${l}</a>`;
  $('#lab-downloads').innerHTML = (gal ? dl('result.json', 'Config + result log') : dl('config.json', 'Config') + dl('result.json', 'Result log')) + arms.map(a => dl(a.arm + '.npz', ARM_NAME[a.arm] + ' raw')).join('') + (gal ? '' : '<button id="lab-rerun">Re-run same config</button>');
  if (!gal) $('#lab-rerun').addEventListener('click', () => launch(c.rerun.body));
  const rows = arms.map(a => {
    const ev = a.events || {}, ag = a.replay_agreement;
    const outcome = a.hit ? '<b class="bad">HIT</b>' : '<b class="good">avoided</b>';
    const dodgeSide = ev.cmd_sign == null ? '—' : ev.cmd_sign > 0 ? 'left (+y)' : 'right (−y)';
    const ballSide = ev.side_at_alarm == null ? '—' : ev.side_at_alarm > 0 ? 'left' : 'right';
    return `<tr><td><span class="swatch" style="background:${ARM_COLOR[a.arm]}"></span>${esc(ARM_NAME[a.arm])}</td><td>${outcome}${a.fell ? ' · fell' : ''}</td><td>${fmt(ev.t_alarm_s, 2, ' s')}${ev.pre_launch_alarm ? ' (pre-launch)' : ''}</td><td>${fmt(ev.lead_s, 2, ' s')}</td><td>${ballSide}</td><td>${dodgeSide}</td><td>${fmt(ev.alarm_to_move_s, 2, ' s')}</td><td>${fmt(ev.lateral_at_arrival_m, 3, ' m')}</td><td title="${esc(a.failure_cause || '')}">${esc(a.failure_cause ? (CAUSE_EN[a.failure_cause] || a.failure_cause) : '—')}</td><td>${a.kind !== 'worker' ? 'n/a' : ag ? (ag.match ? 'matches live' : 'mismatch') : 'missing'}</td></tr>`;
  }).join('');
  $('#lab-table').innerHTML = `<div class="lab-badges"><span class="badge real">Real computation · Isaac Lab + research GF/TTC worker + R0clip</span>${S.mode === 'gallery' ? `<span class="badge">Computed in advance on ${esc(String(c.created_at).slice(0, 10))} · one run of this setting · shown as recorded</span>` : ''}<span class="badge">Exploratory · not D450/D452 evidence</span><span class="badge ${env.inside_d450_envelope ? '' : 'warn'}">${env.inside_d450_envelope ? 'Inside the D450 launch envelope (still a single new run)' : 'Outside the D450 envelope: ' + esc(env.reasons.join('; '))}</span><span class="badge">seed ${esc(req.seed)} · physics repeats exactly; RTX camera frames do not, so one run near the alarm threshold is one sample</span></div>
  <div class="table-wrap"><table><thead><tr><th>Condition</th><th>Outcome</th><th>Alarm</th><th>Lead</th><th>Decoded ball side</th><th>Dodge</th><th>Alarm→2 cm</th><th>Lateral at arrival</th><th>Failure cause (registered rule)</th><th>Diagnostic replay</th></tr></thead><tbody>${rows}</tbody></table></div>
  <p class="caption">Ball side and dodge use the robot frame at the alarm: + = left. Lead = arrival time − alarm time. Arrival is ${fmt(c.derived.flight_s, 2)} s after launch at t = ${fmt(req.launch_s, 2)} s. "Hit" is any ball contact with the robot body before the ball first touches the floor (research contact rule).</p>`;
  $('#lab-trace-arm').innerHTML = arms.map(a => `<option value="${a.arm}">${esc(ARM_NAME[a.arm])}</option>`).join('');
  const T = Math.max(...arms.map(a => a.series.steps));
  const slider = $('#lab-time'); slider.max = T - 1; slider.value = 0; slider.disabled = false; $('#lab-playbtn').disabled = false;
  $('#lab-3d-caption').textContent = S.mode === 'gallery' ? 'Real G1 video: the G1 visual meshes placed at this run\'s recorded joint angles and root pose for every 20 ms step (research CPU renderer, no physics re-run). 3D skeleton: the recorded body positions of the run. The ball is the recorded PhysX ball; it turns red after contact.' : 'Figures are recorded simulator body positions per condition, drawn as skeletons in the robot frame at launch (not mesh renders). The ball is the recorded PhysX ball.';
  S.step = Math.max(0, (arms[0].series.launch_step || 0) - 10);
  updatePlay(); renderStep();
  if (S.mode !== 'gallery') $('#lab-results').scrollIntoView({behavior: 'smooth', block: 'start'});
}

const active = () => S.mode === 'replay' ? S.replay : (S.mode === 'local' || S.mode === 'gallery') ? S.result : null;
const maxStep = () => S.mode === 'replay' ? (S.replay ? S.replay.steps - 1 : 0) : S.result ? Math.max(...S.result.arms.filter(a => a.series).map(a => a.series.steps)) - 1 : 0;
function updatePlay() { $('#lab-playbtn').textContent = S.playing ? '❚❚' : '▶'; $('#lab-time').value = S.step; }

function renderStep() {
  if (S.mode === 'replay') return renderReplayStep();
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
  if (!c) { g.fillStyle = '#9fb0bd'; g.font = '13px system-ui'; g.fillText('Loading camera frames…', 16, 86); return; }
  const i = k - c.first_step;
  if (i < 0 || i >= c.frames.length) { g.fillStyle = '#9fb0bd'; g.font = '13px system-ui'; g.fillText('No crop stored for this step (only around the flight)', 16, 86); return; }
  const raw = atob(c.frames[i]), img = g.createImageData(c.cols, c.rows);
  if (!img || !img.data) return;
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
function wrap(g, text, x0, y0, w) { text = window.I18N ? window.I18N.t(text) : text; let line = '', yy = y0; for (const word of text.split(' ')) { if ((g.measureText(line + word)?.width ?? 0) > w) { g.fillText(line, x0, yy); line = ''; yy += 12; } line += word + ' '; } g.fillText(line, x0, yy); }
function lateral(s) { const q = s.root_quat[0], yaw = Math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])), ax = [-Math.sin(yaw), Math.cos(yaw)], p0 = s.root[0]; return s.root.map(p => (p[0] - p0[0]) * ax[0] + (p[1] - p0[1]) * ax[1]); }

// ------------------------------------------------------------------ 3D ------------ //
function setCfg(c, redraw = true) {
  for (const k of Object.keys(LIMITS)) if (c[k] !== undefined) { S.cfg[k] = Number(c[k]); $('#' + k).value = S.cfg[k]; }
  if (c.arms) { S.arms = [...c.arms]; document.querySelectorAll('input[name=arm]').forEach(cb => { cb.checked = S.arms.includes(cb.value); }); }
  refreshEnvelope(); refreshButtons(); if (S.mode === 'replay') refreshMatch(); if (redraw) draw3d();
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
    const orbit = e.button === 2 || e.shiftKey || e.button === 1 || S.mode === 'gallery';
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
  const gal = S.mode === 'gallery';
  g.strokeStyle = '#9fb0bd'; line3(g, P, [0, -1.2, 0], [0, 1.2, 0]);
  if (!gal) label(g, P([0, 1.35, 0]), 'robot lateral axis (aim line)', '#526371');
  const c = S.cfg, b = c.bearing_deg * Math.PI / 180, aim = [0, c.aim_dy_m, 0], L = [c.distance_m * Math.cos(b), c.aim_dy_m + c.distance_m * Math.sin(b), 0];
  // camera field of view wedge (±33.7°) from the head
  g.fillStyle = 'rgba(8,126,139,.06)'; poly(g, [P([0, 0, 0.02]), P([14 * Math.cos(0.588), 14 * Math.sin(0.588), 0.02]), P([14 * Math.cos(-0.588), 14 * Math.sin(-0.588), 0.02])]);
  if (!gal) label(g, P([9, 0, 0]), 'head-camera view ±33.7°', '#087e8b');
  const showRun = (S.mode === 'local' || S.mode === 'gallery') && S.result && S.result.arms.some(a => a.series);
  if (S.mode === 'replay' && S.replay) drawReplay3d(g, P, cv);
  if (showRun) {
    const arms = S.result.arms.filter(a => a.series), tf = robotFrame(arms[0].series), k = S.step;
    const focus = $('#lab-trace-arm') && $('#lab-trace-arm').value, alpha = a => !focus || a.arm === focus ? 1 : 0.16;
    arms.sort((x, y) => (x.arm === focus) - (y.arm === focus));
    for (const a of arms) {
      g.globalAlpha = alpha(a);
      const s = a.series, tfa = robotFrame(s), names = S.result.engine && S.result.engine.body_names;
      if (!names) continue;
      const idx = Object.fromEntries(names.map((n, i) => [n, i])), body = s.bodies[Math.min(k, s.steps - 1)].map(tfa);
      g.strokeStyle = ARM_COLOR[a.arm]; g.lineWidth = gal ? 6 : 4; g.lineCap = 'round';
      for (const [u, v] of BONES) if (idx[u] !== undefined && idx[v] !== undefined) line3(g, P, body[idx[u]], body[idx[v]]);
      const h = P(body[idx.head_link]); if (h) { g.fillStyle = ARM_COLOR[a.arm]; g.beginPath(); g.arc(h[0], h[1], gal ? 10 : 7, 0, 7); g.fill(); }
      const trail = s.root.slice(0, k + 1).map(tfa);
      g.lineWidth = 1.5; g.globalAlpha = .6 * alpha(a); for (let i = 1; i < trail.length; i++) line3(g, P, [trail[i - 1][0], trail[i - 1][1], 0.01], [trail[i][0], trail[i][1], 0.01]); g.globalAlpha = 1;
    }
    for (const a of arms) {
      if (gal && focus && a.arm !== focus) continue;
      const s = a.series, tfa = robotFrame(s), bp = tfa(s.ball[Math.min(k, s.steps - 1)]);
      if (Math.hypot(bp[0], bp[1]) < 30) { const q = P(bp); if (q) { const r = Math.max(3, cv.height * 1.1 * 0.11 / q[2]); g.fillStyle = s.hit[k] ? '#b3261e' : '#ffb000'; g.strokeStyle = ARM_COLOR[a.arm]; g.lineWidth = 2; g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.fill(); g.stroke(); } }
      if (s.alarm[k] && (!focus || a.arm === focus)) { const j = 0, hd = tfa(s.bodies[k][(S.result.engine.body_names || []).indexOf('head_link')]); label(g, P([hd[0], hd[1], hd[2] + 0.35 + 0.22 * j]), 'ALARM · ' + ARM_NAME[a.arm], ARM_COLOR[a.arm]); }
    }
    void tf;
  } else if (!(S.mode === 'replay' && S.replay)) {
    g.strokeStyle = '#172b3b'; g.lineWidth = 6; g.lineCap = 'round'; line3(g, P, [0, 0, 0], [0, 0, 1.0]); const h = P([0, 0, 1.15]); if (h) { g.fillStyle = '#172b3b'; g.beginPath(); g.arc(h[0], h[1], 7, 0, 7); g.fill(); }
    label(g, P([0, 0, 1.45]), 'G1 position (placeholder marker)', '#172b3b');
  }
  // planned launch: start, path, aim point
  g.strokeStyle = '#ad572c'; g.lineWidth = 2; g.setLineDash([6, 5]); line3(g, P, [L[0], L[1], 0.55], [aim[0], aim[1], 0.55]); g.setLineDash([]);
  g.strokeStyle = 'rgba(173,87,44,.5)'; line3(g, P, L, [L[0], L[1], 0.55]);
  const lp = P([L[0], L[1], 0.55]); if (lp) { g.fillStyle = '#ad572c'; g.beginPath(); g.arc(lp[0], lp[1], 7, 0, 7); g.fill(); label(g, P([L[0], L[1], 0.95]), gal ? 'launch' : `launch · ${c.bearing_deg.toFixed(1)}° · ${c.distance_m.toFixed(1)} m · ${c.speed_m_s.toFixed(1)} m/s`, '#ad572c'); }
  const ap = P([aim[0], aim[1], 0]); if (ap) { g.strokeStyle = '#ad572c'; g.lineWidth = 2; g.beginPath(); g.moveTo(ap[0] - 6, ap[1] - 6); g.lineTo(ap[0] + 6, ap[1] + 6); g.moveTo(ap[0] + 6, ap[1] - 6); g.lineTo(ap[0] - 6, ap[1] + 6); g.stroke(); label(g, P([0, aim[1], -0.25]), `aim ${c.aim_dy_m.toFixed(2)} m`, '#ad572c'); }
  if (!gal) { label(g, P([3, 0, 0]), 'forward +x', '#9fb0bd'); label(g, P([0, 3, 0]), 'left +y', '#9fb0bd'); }
  if (gal && showRun) { const sel = S.result.arms.find(a => a.arm === $('#lab-trace-arm').value) || S.result.arms[0], k = S.step, hitNow = sel.series.hit.slice(0, k + 1).some(Boolean);
    g.font = 'bold 15px system-ui'; g.fillStyle = ARM_COLOR[sel.arm]; g.fillText(ARM_NAME[sel.arm], 12, 22);
    g.fillStyle = hitNow ? '#b3261e' : '#526371'; g.fillText(hitNow ? 'HIT' : sel.series.alarm[k] ? 'ALARM · dodging' : (k + 1) * 0.02 < S.run.config.request.launch_s ? 'waiting for the ball' : 'ball in flight', 12, 42);
    if (k >= sel.series.steps - 1 && !sel.hit) { g.fillStyle = '#0b6b3a'; g.fillText('AVOIDED', 12, 42); } }
}
function line3(g, P, a, b) { const p = P(a), q = P(b); if (!p || !q) return; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); }
function poly(g, pts) { if (pts.some(p => !p)) return; g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.closePath(); g.fill(); }
function label(g, p, text, col) { if (!p) return; g.font = '12px system-ui'; g.fillStyle = col; g.fillText(text, p[0] + 6, p[1]); }

// ------------------------------------------------------------------ modes --------- //
function setMode(m, push = true) {
  if (!['gallery', 'replay', 'local', 'remote'].includes(m)) m = 'gallery';
  if (m !== S.mode && (m === 'local' || m === 'gallery') && S.result) { S.result = null; S.run = null; }
  if (m !== 'gallery' && S.cfgSaved) { const c = S.cfgSaved; S.cfgSaved = null; S.mode = m; setCfg(c, false); }
  if (push) history.replaceState(null, '', '#lab/' + m);
  S.mode = m; S.playing = false; S.step = 0;
  document.querySelectorAll('.lab-tabs [data-mode]').forEach(b => { const on = b.dataset.mode === m; b.setAttribute('aria-selected', on); b.classList.toggle('active', on); b.tabIndex = on ? 0 : -1; });
  $('#lab-replay').hidden = m !== 'replay';
  $('#lab-remote').hidden = m !== 'remote';
  $('#lab-results').hidden = !(m === 'local' || m === 'gallery') || !S.result;
  $('#lab-gallery-pick').hidden = m !== 'gallery';
  if (m !== 'gallery') { $('#lab-gvideo').pause(); $('#lab-gvideo').hidden = true; $('#lab-gview').hidden = true; $('#lab-3d').hidden = false; }
  document.querySelector('.lab-grid').classList.toggle('gallery', m === 'gallery');
  $('#lab-stage-title').textContent = m === 'gallery' ? '3D view' : '3D launch editor';
  $('#lab-mode-note').hidden = m === 'gallery'; document.querySelector('.lab-buttons').hidden = m === 'gallery'; $('#lab-progress').hidden = m === 'gallery'; document.querySelector('.lab-controls > h2').textContent = m === 'gallery' ? 'Choose a ball' : 'Launch';
  $('#lab-stage-note').textContent = m === 'gallery' ? 'Drag to turn the view. Wheel or pinch zooms the page.' : 'Drag on the floor: press at the launch point, release toward the aim. Right-drag or Shift-drag orbits. Wheel zooms.';
  document.querySelector('.lab-fields').hidden = m === 'gallery'; document.querySelector('.lab-arms').hidden = m === 'gallery'; $('#lab-envelope').hidden = m === 'gallery'; $('#lab-example').hidden = m === 'gallery';
  $('#lab-history-box').hidden = m !== 'local';
  $('#lab-find').hidden = m !== 'replay'; $('#lab-launch').hidden = m !== 'local'; $('#lab-remote-btn').hidden = m !== 'remote';
  $('#seed').disabled = m === 'replay';
  document.querySelectorAll('input[name=arm]').forEach(cb => { cb.disabled = m === 'replay'; });
  $('#lab-mode-note').textContent = m === 'gallery' ? 'Each figure is a recorded skeleton from the simulator body positions of that run (not a mesh render). Drag the 3D view to turn it.' : m === 'replay' ? 'Recorded replay always shows the three registered conditions on the same ball (NO-DODGE was not part of D450/D452). The seed is fixed by the registered plan.' :
    m === 'local' ? 'Each launch runs the frozen research loop on this machine and is labelled exploratory.' : 'Not available: no remote service is deployed.';
  $('#lab-3d-caption').textContent = m === 'replay' ? 'Recorded replay: each condition is a neutral marker at the recorded robot root position, with a tick for its heading. Limb motion was not recorded, so none is drawn. Ball positions are the recorded PhysX ball.' :
    'Before a run, the robot is a placeholder marker. After a run, the figure is drawn from recorded simulator body positions (a skeleton, not a mesh render).';
  const slider = $('#lab-time'), act = active();
  slider.disabled = !act; $('#lab-playbtn').disabled = !act; slider.max = act ? maxStep() : 0;
  renderBanner(); refreshButtons();
  if (m === 'replay') refreshMatch();
  if (m === 'gallery') { renderGalleryPick(); if (!S.result) openGallery(); }
  if (act) renderStep(); else { $('#lab-clock').textContent = '—'; draw3d(); }
}

// ------------------------------------------------------------------ gallery ------- //
const GBASE = 'data/lab_gallery/';
async function loadGalleryIndex() {
  try { const r = await fetch(GBASE + 'index.json'); if (!r.ok) throw Error('HTTP ' + r.status); S.gindex = await r.json();
    if (!S.gindex.runs.some(e => e.bearing_deg === S.gsel.bearing && e.aim_dy_m === S.gsel.aim)) S.gsel = {bearing: S.gindex.runs[0].bearing_deg, aim: S.gindex.runs[0].aim_dy_m}; }
  catch (e) { S.gindex = null; }
}
const sideWord = b => b > 0 ? 'left' : b < 0 ? 'right' : 'front';
function renderGalleryPick() {
  const gi = S.gindex;
  if (!gi) { $('#gp-status').textContent = 'The precomputed runs could not be loaded.'; return; }
  const chip = (attr, v, label, on) => `<button class="chip${on ? ' on' : ''}" data-${attr}="${v}" aria-pressed="${on}">${label}</button>`;
  $('#gp-bearing').innerHTML = gi.bearings_deg.map(b => chip('b', b, b === 0 ? 'front 0°' : `${sideWord(b)} ${Math.abs(b)}°`, b === S.gsel.bearing)).join('');
  const aims = [...new Set(gi.runs.filter(r => r.bearing_deg === S.gsel.bearing).map(r => r.aim_dy_m))].sort((x, y) => x - y);
  $('#gp-aim').parentElement.hidden = aims.length < 2;
  $('#gp-aim').innerHTML = aims.map(a => chip('a', a, a === 0 ? 'body centre' : `${Math.abs(a * 100)} cm ${sideWord(a)}`, a === S.gsel.aim)).join('');
  const armSel = $('#lab-trace-arm') && $('#lab-trace-arm').value || 'G0';
  const garms = RARMS.filter(a => gi.runs.some(r => r.summary[a]));
  $('#gp-arm').innerHTML = garms.map(a => chip('arm', a, ARM_NAME[a], a === armSel)).join('');
  $('#gp-arm').parentElement.hidden = garms.length < 2;
  document.querySelectorAll('#gp-arm [data-arm]').forEach(x => x.addEventListener('click', () => { if ($('#lab-trace-arm').querySelector(`option[value="${x.dataset.arm}"]`)) $('#lab-trace-arm').value = x.dataset.arm; S.garm = x.dataset.arm; renderGalleryPick(); renderStep(); syncVideo(); }));
  document.querySelectorAll('#gp-bearing [data-b]').forEach(x => x.addEventListener('click', () => { S.gsel.bearing = Number(x.dataset.b); const r = gi.runs.filter(e => e.bearing_deg === S.gsel.bearing); if (r.length && !r.some(e => e.aim_dy_m === S.gsel.aim)) S.gsel.aim = r[0].aim_dy_m; renderGalleryPick(); openGallery(); }));
  document.querySelectorAll('#gp-aim [data-a]').forEach(x => x.addEventListener('click', () => { S.gsel.aim = Number(x.dataset.a); renderGalleryPick(); openGallery(); }));
}
const useVideo = () => S.mode === 'gallery' && S.gvideo !== false && !!S.result && !$('#lab-gvideo').hidden;
function setGView(video) {
  S.gvideo = video;
  $('#gv-video').classList.toggle('on', video); $('#gv-video').setAttribute('aria-pressed', video);
  $('#gv-skel').classList.toggle('on', !video); $('#gv-skel').setAttribute('aria-pressed', !video);
  syncVideo();
}
function syncVideo() {
  const v = $('#lab-gvideo'), e = S.gentry, show = S.mode === 'gallery' && S.gvideo !== false && !!e && !!S.result && !!(e.files || {})[galArm() + '.mp4'];
  $('#lab-gview').hidden = !(S.mode === 'gallery' && e && (e.files || {})[galArm() + '.mp4']);
  v.hidden = !show; $('#lab-3d').hidden = show;
  if (!show) { v.pause(); draw3d(); return; }
  const src = GBASE + e.run_id + '/' + galArm() + '.mp4';
  if (!v.src.endsWith(src)) { v.src = src; v.playbackRate = 0.5; v.defaultPlaybackRate = 0.5; }
  v.currentTime = (S.step + 0.5) * 0.02;
  if (S.playing) v.play().catch(() => { S.playing = false; updatePlay(); }); else v.pause();
}
const galArm = () => ($('#lab-trace-arm') && $('#lab-trace-arm').value) || S.garm || 'G0';
async function openGallery() {
  const gi = S.gindex; if (!gi) return;
  const e = gi.runs.find(r => r.bearing_deg === S.gsel.bearing && r.aim_dy_m === S.gsel.aim);
  if (!e) { $('#gp-status').textContent = 'No precomputed run for this choice.'; return; }
  S.gentry = e;
  const token = (S.gtoken = (S.gtoken || 0) + 1);
  $('#gp-status').textContent = 'Loading the recorded run…';
  try {
    const body = await (await fetch(GBASE + e.run_id + '/run.json')).json();
    if (token !== S.gtoken || !S.alive() || S.mode !== 'gallery') return;
    S.cfgSaved ??= {...S.cfg};          // the editor's own setting is restored when leaving Robot dodge
    S.cam = {az: Math.PI + 0.5, el: 0.3, dist: 4.6, target: [0.9, 0, 0.6]};
    showResult(body);
    if (S.garm) $('#lab-trace-arm').value = S.garm;
    renderGalleryPick(); renderStep();
    $('#gp-status').textContent = 'Playing. Use ▶ and the slider below the 3D view to replay.';
    S.playing = true; updatePlay(); syncVideo();
    const crops = await (await fetch(GBASE + e.run_id + '/crops.json')).json();
    if (token !== S.gtoken || !S.result) return;
    for (const a of S.result.arms) if (a.series && crops[a.arm]) a.series.crops = crops[a.arm];
    if (!S.playing) renderStep();
  } catch (err) { if (token === S.gtoken) $('#gp-status').textContent = 'Could not load this run (' + err.message + ').'; }
}

// ------------------------------------------------------------------ replay -------- //
const RUN_TITLE = {d450: 'D450 confirmation run · 256 balls', d452: 'D452 mirror-pair run · 96 pairs = 192 balls'};
const rbase = () => `data/replay/${S.rrun}/`;
const RARMS = ['G0', 'G1sym', 'TTC_d321'];
async function loadIndex(run = S.rrun || 'd450') {
  S.rrun = run; S.rindexes ??= {};
  try { if (!S.rindexes[run]) { const r = await fetch(rbase() + 'index.json'); if (!r.ok) throw Error('HTTP ' + r.status); S.rindexes[run] = await r.json(); } S.rindex = S.rindexes[run]; }
  catch (e) { S.rindex = null; $('#rp-match').innerHTML = '<p class="bad">The replay index could not be loaded (' + esc(e.message) + '). Serve the built site over HTTP.</p>'; }
  $('#rp-map-arm').innerHTML = $('#rp-arm').innerHTML = RARMS.map(a => `<option value="${a}">${ARM_NAME[a]}</option>`).join('');
  drawMap();
}

function unsupported(c) {
  const sc = S.rindex.supported_conditions, why = [], b = Math.abs(c.bearing_deg);
  if (Math.abs(c.speed_m_s - sc.speed_m_s) > 1e-6) why.push(`speed ${fmt(c.speed_m_s, 1)} m/s (every recorded ball flew ${sc.speed_m_s} m/s)`);
  if (Math.abs(c.distance_m - sc.distance_m) > 1e-6) why.push(`distance ${fmt(c.distance_m, 2)} m (recorded balls start ${sc.distance_m} m from the aim point)`);
  if (Math.abs(Math.abs(c.aim_dy_m) - sc.aim_abs_m) > 1e-6) why.push(`aim ${fmt(c.aim_dy_m, 2)} m (recorded aims are ±${sc.aim_abs_m} m)`);
  else if (b >= 5 && (c.aim_dy_m > 0) !== (c.bearing_deg > 0)) why.push('aim on the far side (recorded balls aim at the approach side outside the frontal band)');
  if (b < sc.bearing_abs_deg[0] || b > sc.bearing_abs_deg[1]) why.push(`|bearing| ${fmt(b, 2)}° (recorded range ${sc.bearing_abs_deg[0]}–${sc.bearing_abs_deg[1]}°)`);
  if (c.launch_s < sc.launch_s[0] - 1e-9 || c.launch_s > sc.launch_s[1] + 1e-9) why.push(`launch ${fmt(c.launch_s, 2)} s (recorded range ${sc.launch_s[0]}–${sc.launch_s[1]} s)`);
  return why;
}

function refreshStale() {
  const p = S.replayParams, c = S.cfg, el = $('#rp-stale');
  if (!el) return;
  const stale = !!(S.replay && p && ['bearing_deg', 'aim_dy_m', 'distance_m', 'speed_m_s', 'launch_s'].some(k => Math.abs(c[k] - p[k]) > 1e-6));
  el.hidden = !stale;
  document.querySelectorAll('#rp-table, #rp-now, .lab-replay-signals').forEach(n => n.classList.toggle('rp-dim', stale));
  if (stale) el.innerHTML = `<b>Settings changed. The panels below still show recorded ball b${S.replay.block}·e${S.replay.env}</b> (bearing ${fmt(p.bearing_deg, 2)}°, aim ${fmt(p.aim_dy_m, 2)} m, launch ${fmt(p.launch_s, 2)} s). They are not results for your new setting.`;
}

function refreshMatch() {
  if (!S.rindex) return;
  refreshStale();
  const c = S.cfg, why = unsupported(c), box = $('#rp-match');
  if (why.length) {
    S.matches = {ok: false, why};
    box.innerHTML = `<div class="lab-envelope warn-box"><b>No recorded episode for this setting.</b> It differs from every recorded ${esc(S.rrun.toUpperCase())} ball in: ${why.map(esc).join('; ')}. Recorded replay never substitutes a different ball or interpolates between balls. To see this setting, it must be computed: use <b>Local real computation</b> (or the planned remote service). You can still browse the recorded balls on the map below.</div>`;
    $('#lab-find').disabled = true; drawMap(); return;
  }
  const list = S.rindex.balls.filter(b => Math.sign(b.aim_dy_m) === Math.sign(c.aim_dy_m))
    .map(b => ({b, db: b.bearing_deg - c.bearing_deg, dl: b.launch_step * 0.02 - c.launch_s}))
    .sort((x, y) => (Math.abs(x.db) + 2 * Math.abs(x.dl)) - (Math.abs(y.db) + 2 * Math.abs(y.dl))).slice(0, 5);
  S.matches = {ok: true, list};
  const exact = m => Math.abs(m.db) <= 0.05 && Math.abs(m.dl) <= 0.011;
  box.innerHTML = `<div class="lab-envelope"><b>${exact(list[0]) ? 'A recorded ball matches this setting.' : 'No recorded ball has exactly this setting. These are the nearest recorded balls.'}</b> Each is an archived episode with its own bearing and launch time. The differences are listed and nothing is adjusted.
    <div class="table-wrap"><table><thead><tr><th>Recorded ball</th><th>Bearing</th><th>Δ bearing</th><th>Launch</th><th>Δ launch</th><th>Aim</th><th>G0 / G1sym / TTC</th><th></th></tr></thead><tbody>${list.map(m => `<tr><td><code>b${m.b.block}·e${m.b.env}</code></td><td>${fmt(m.b.bearing_deg, 2)}°</td><td>${(m.db >= 0 ? '+' : '') + fmt(m.db, 2)}°</td><td>${fmt(m.b.launch_step * 0.02, 2)} s</td><td>${(m.dl >= 0 ? '+' : '') + fmt(m.dl, 2)} s</td><td>${fmt(m.b.aim_dy_m, 2)} m</td><td>${RARMS.map(a => outcomeMark(m.b.outcomes[a])).join(' / ')}</td><td><button data-ball="${esc(m.b.file)}">Replay</button></td></tr>`).join('')}</tbody></table></div></div>`;
  box.querySelectorAll('[data-ball]').forEach(bt => bt.addEventListener('click', () => loadBall(bt.dataset.ball)));
  $('#lab-find').disabled = false; drawMap();
}
const outcomeMark = o => o === 'avoid' ? '<span class="good">avoid</span>' : '<span class="bad">hit</span>';

async function loadBall(file, requested = {...S.cfg}) {
  const r = await fetch(rbase() + file).catch(() => null);
  if (!r || !r.ok || !S.alive()) { $('#rp-match').insertAdjacentHTML('afterbegin', '<p class="bad">Could not load ' + esc(file) + '</p>'); return; }
  const d = await r.json();
  d.steps = d.arms.G0.alarm.length; d.file = file;
  S.replay = d; S.step = Math.max(0, d.launch_step - 10); S.playing = false;
  // [확실] the editor now shows the recorded ball's own parameters; what the visitor had set is kept for comparison
  S.replayParams = {bearing_deg: d.bearing_deg, aim_dy_m: d.aim_dy_m, distance_m: d.distance_m, speed_m_s: d.speed_m_s, launch_s: round(d.launch_step * 0.02, 2)};
  const asked = requested, diffs = [];
  if (Math.abs(asked.bearing_deg - d.bearing_deg) > 1e-6) diffs.push(`bearing ${fmt(asked.bearing_deg, 2)}° → ${fmt(d.bearing_deg, 2)}°`);
  if (Math.abs(asked.launch_s - S.replayParams.launch_s) > 1e-6) diffs.push(`launch ${fmt(asked.launch_s, 2)} s → ${fmt(S.replayParams.launch_s, 2)} s`);
  if (Math.abs(asked.aim_dy_m - d.aim_dy_m) > 1e-6) diffs.push(`aim ${fmt(asked.aim_dy_m, 2)} m → ${fmt(d.aim_dy_m, 2)} m`);
  setCfg(S.replayParams, false);
  const slider = $('#lab-time'); slider.max = d.steps - 1; slider.disabled = false; $('#lab-playbtn').disabled = false;
  $('#rp-title').textContent = `${d.run ? d.run.toUpperCase() + ' · ' : ''}Recorded ball b${d.block}·e${d.env}${d.pair ? ' · pair ' + d.pair : ''} · bearing ${fmt(d.bearing_deg, 2)}° · aim ${fmt(d.aim_dy_m, 2)} m · launch ${fmt(d.launch_step * 0.02, 2)} s`;
  $('#rp-links').innerHTML = `<a class="button" href="${rbase() + esc(file)}" download>Replay data (JSON)</a>` + RARMS.map(a => `<a class="button" href="${esc(d.arms[a].source.npz)}" download>${ARM_NAME[a]} source npz</a>`).join('');
  const thr = S.rindex.thresholds;
  const partner = d.pair ? S.rindex.balls.find(b => b.pair === d.pair && b.file !== file) : null;
  $('#rp-table').innerHTML = (diffs.length ? `<div class="rp-asked"><b>Shown: a recorded ball, not your setting.</b> No recorded ball has exactly the setting you chose; the nearest one differs in ${diffs.map(esc).join(', ')}. The editor now shows the recorded ball's own values. Every outcome and curve below belongs to that recorded episode. None of it is a result for the setting you chose, which would need a new computation.</div>` : `<div class="rp-asked ok"><b>Shown: the recorded ball that matches your setting.</b></div>`) + `<div class="lab-badges"><span class="badge replaybadge">Recorded replay · registered ${esc((d.run || S.rrun).toUpperCase())} run</span>${partner ? `<button class="badge-btn" id="rp-partner">Open mirror partner (${esc(partner.side)}, ${fmt(partner.bearing_deg, 2)}°)</button>` : ''}<span class="badge">Not a new computation</span><span class="badge">Same ball for all three conditions</span></div>
  <div class="table-wrap"><table><thead><tr><th>Condition</th><th>Recorded outcome</th><th>Alarm</th><th>Lead</th><th>Decoded ball side</th><th>Dodge</th><th>Threshold</th><th>Source (env ${d.env})</th></tr></thead><tbody>${RARMS.map(a => { const x = d.arms[a], i = x.alarm.indexOf(1), ci = x.cmd_cms.findIndex(v => v !== 0);
    return `<tr><td><span class="swatch" style="background:${ARM_COLOR[a]}"></span>${ARM_NAME[a]}</td><td>${x.outcome === 'hit' ? '<b class="bad">HIT</b>' : '<b class="good">avoided</b>'}${x.fell ? ' · fell' : ''}</td><td>${x.first_alarm_step == null ? '—' : fmt(x.first_alarm_step * 0.02, 2, ' s')}</td><td>${fmt(x.lead_s, 2, ' s')}</td><td>${i < 0 ? '—' : x.side[i] > 0 ? 'left' : x.side[i] < 0 ? 'right' : '—'}</td><td>${ci < 0 ? '—' : x.cmd_cms[ci] > 0 ? 'left (+y)' : 'right (−y)'}</td><td>${fmt(thr[a].value, 6)}</td><td><code>${esc(x.source.npz.split('/').pop())}</code> <small class="muted">sha ${esc(x.source.sha256.slice(0, 10))}…</small></td></tr>`; }).join('')}</tbody></table></div>
  <p class="caption">Outcome, alarm step and lead come from the registered episode table (<code>data/${esc(d.run || S.rrun)}_episodes.csv</code>); the curves come from the archived npz of the same episode. Alarm time = first latched step × 20 ms, the same convention as the local lab.</p>`;
  if (partner) $('#rp-partner').addEventListener('click', () => { setCfg({bearing_deg: partner.bearing_deg, aim_dy_m: partner.aim_dy_m, distance_m: 6, speed_m_s: 10, launch_s: round(partner.launch_step * 0.02, 2)}); loadBall(partner.file); });
  updatePlay(); renderStep(); drawMap();
  $('#rp-title').scrollIntoView({behavior: 'smooth', block: 'start'});
}

function replayFrame(d, a) {     // robot frame at launch: rotate world axes by −yaw(launch)
  const x = d.arms[a], yaw = x.yaw_cdeg[Math.min(d.launch_step, d.steps - 1)] / 100 * Math.PI / 180, c = Math.cos(-yaw), s = Math.sin(-yaw), z0 = x.ref_z_mm / 1000;
  return p => p == null ? null : [(p[0] * c - p[1] * s) / 1000, (p[0] * s + p[1] * c) / 1000, p[2] / 1000 + z0];
}

function drawReplay3d(g, P, cv) {
  const d = S.replay, k = Math.min(S.step, d.steps - 1);
  RARMS.forEach((a, j) => {
    // [확실] neutral marker only: recorded root position and heading. Limb motion was not recorded, so none is drawn.
    const x = d.arms[a], tf = replayFrame(d, a), r = tf(x.root_mm[k]), yaw = (x.yaw_cdeg[k] - x.yaw_cdeg[d.launch_step]) / 100 * Math.PI / 180;
    const col = ARM_COLOR[a], fwd = [Math.cos(yaw) * 0.3, Math.sin(yaw) * 0.3];
    g.strokeStyle = col; g.lineWidth = 5; g.lineCap = 'round'; g.globalAlpha = 0.85;
    const base = [r[0], r[1], 0], top = [r[0], r[1], 1.25], neck = top;
    line3(g, P, base, top);
    g.lineWidth = 2; line3(g, P, [r[0], r[1], 1.0], [r[0] + fwd[0], r[1] + fwd[1], 1.0]);
    const h = P(top); if (h) { g.fillStyle = col; g.beginPath(); g.arc(h[0], h[1], 5, 0, 7); g.fill(); }
    g.globalAlpha = 0.55; g.lineWidth = 1.5;
    for (let i = 1; i <= k; i++) { const p0 = tf(x.root_mm[i - 1]), p1 = tf(x.root_mm[i]); line3(g, P, [p0[0], p0[1], 0.01], [p1[0], p1[1], 0.01]); }
    g.globalAlpha = 1;
    const b = tf(x.ball_mm[k]);
    if (b) { const q = P(b); if (q) { const rad = Math.max(3, cv.height * 1.1 * 0.11 / q[2]); g.fillStyle = x.hit[k] ? '#b3261e' : '#ffb000'; g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.arc(q[0], q[1], rad, 0, 7); g.fill(); g.stroke(); } }
    if (x.alarm[k]) label(g, P([neck[0], neck[1], neck[2] + 0.55 + 0.22 * j]), 'ALARM · ' + ARM_NAME[a], col);
  });
  label(g, P([0, 0, 2.1]), 'recorded replay · markers = recorded robot root position and heading (limb motion not recorded)', '#6b4fa0');
}

function renderReplayStep() {
  const d = S.replay; if (!d) return;
  const k = Math.min(S.step, d.steps - 1), t = (k + 1) * 0.02, a = $('#rp-arm').value || 'G0', x = d.arms[a];
  $('#lab-clock').textContent = t.toFixed(2) + ' s'; $('#lab-time').value = k;
  draw3d();
  const tl = d.launch_step * 0.02, ta = tl + d.flight_s, thr = S.rindex.thresholds[a].value;
  $('#rp-now').innerHTML = `<h3>At t = ${t.toFixed(2)} s · ${esc(ARM_NAME[a])} · recorded</h3><dl class="lab-dl">
    <dt>Phase</dt><dd>${t < tl ? 'waiting for launch' : t < ta ? 'ball in flight' : 'after arrival'}</dd>
    <dt>Alarm score / threshold</dt><dd>${fmt(x.score_e4[k] / 1e4, 4)} / ${fmt(thr, 6)}</dd>
    <dt>Alarm (latched)</dt><dd>${x.alarm[k] ? '<b class="bad">ON</b>' : 'off'}</dd>
    <dt>Decoded side</dt><dd>${x.side[k] > 0 ? 'left' : x.side[k] < 0 ? 'right' : '—'}</dd>
    <dt>L4 lateral command</dt><dd>${fmt(x.cmd_cms[k] / 100, 2, ' m/s')}</dd>
    <dt>Hit flag</dt><dd>${x.hit[k] ? '<b class="bad">hit</b>' : '—'}</dd>
    <dt>LC4/LPLC2 input, GF spikes, camera</dt><dd>not recorded in ${esc((d.run || S.rrun).toUpperCase())}</dd></dl>`;
  drawReplayTimeline(d, a, k);
}

function drawReplayTimeline(d, a, k) {
  const cv = $('#rp-timeline'), g = cv.getContext('2d'), W = cv.width, H = cv.height, x = d.arms[a], T = d.steps;
  g.fillStyle = '#fff'; g.fillRect(0, 0, W, H);
  const L = 150, R = W - 20, X = i => L + (R - L) * i / (T - 1);
  const yaw0 = x.yaw_cdeg[d.launch_step] / 100 * Math.PI / 180, ax = [-Math.sin(yaw0), Math.cos(yaw0)], r0 = x.root_mm[d.launch_step];
  const lateral = x.root_mm.map(p => ((p[0] - r0[0]) * ax[0] + (p[1] - r0[1]) * ax[1]) / 1000);
  const rows = [{name: 'Alarm score', sub: 'decoder probability vs threshold; shaded = latched', v: x.score_e4.map(v => v / 1e4), thr: S.rindex.thresholds[a].value, shade: x.alarm, col: '#172b3b'},
    {name: 'Decoded side', sub: '+1 left, −1 right', v: x.side, sym: true, col: '#6b4fa0'},
    {name: 'L4 command', sub: 'lateral m/s (+ = left)', v: x.cmd_cms.map(v => v / 100), sym: true, col: '#285ec4'},
    {name: 'Robot lateral', sub: 'm from launch pose (+ = left)', v: lateral, sym: true, col: '#285ec4', shade2: x.hit}];
  const h = (H - 30) / rows.length; g.font = '12px system-ui'; g.textBaseline = 'middle';
  rows.forEach((row, ri) => {
    const y0 = 10 + ri * h, y1 = y0 + h - 14;
    g.fillStyle = '#172b3b'; g.fillText(row.name, 8, y0 + 10); g.fillStyle = '#526371'; g.font = '10px system-ui'; wrap(g, row.sub, 8, y0 + 26, L - 14); g.font = '12px system-ui';
    g.strokeStyle = '#d9e0e5'; g.strokeRect(L, y0, R - L, y1 - y0);
    let lo = Math.min(0, ...row.v), hi = Math.max(1e-6, ...row.v, row.thr ?? -Infinity);
    if (row.sym) { const m = Math.max(Math.abs(lo), Math.abs(hi), 1e-3); lo = -m; hi = m; }
    const Y = v => y1 - (y1 - y0) * (v - lo) / (hi - lo || 1);
    const sh = row.shade || row.shade2; if (sh) { g.fillStyle = row.shade ? 'rgba(179,38,30,.10)' : 'rgba(179,38,30,.25)'; sh.forEach((on, i) => { if (on) g.fillRect(X(i), y0, (R - L) / T + 0.5, y1 - y0); }); }
    if (row.thr != null) { g.strokeStyle = '#b3261e'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(L, Y(row.thr)); g.lineTo(R, Y(row.thr)); g.stroke(); g.setLineDash([]); }
    g.strokeStyle = row.col; g.lineWidth = 1.6; g.beginPath(); row.v.forEach((v, i) => i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))); g.stroke();
    g.fillStyle = '#526371'; g.font = '10px system-ui'; g.fillText(fmtShort(hi), R - 40, y0 + 7); g.fillText(fmtShort(lo), R - 40, y1 - 6); g.font = '12px system-ui';
  });
  const tl = d.launch_step * 0.02, marks = [['launch', tl, '#526371'], ['arrival', tl + d.flight_s, '#172b3b'], ['alarm', x.first_alarm_step == null ? null : x.first_alarm_step * 0.02, '#b3261e']];
  g.font = '10px system-ui';
  marks.forEach(([n, t, col], j) => { if (t == null) return; const xi = X(t / 0.02 - 1); g.strokeStyle = col; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(xi, 6); g.lineTo(xi, H - 22); g.stroke(); g.setLineDash([]); g.fillStyle = col; g.fillText(n, xi + 3, H - 14 + (j % 2) * 9 - 4); });
  g.strokeStyle = '#ffb000'; g.lineWidth = 2; g.beginPath(); g.moveTo(X(k), 4); g.lineTo(X(k), H - 22); g.stroke(); g.lineWidth = 1;
}

// recorded-conditions map: x = bearing (deg), y = launch time (s); point colour = outcome of the chosen arm
const MAP = {l: 50, r: 20, t: 20, b: 40, xr: [-27, 27], yr: [0.98, 1.52]};
function mapXY(cv, b, t) { return [MAP.l + (cv.width - MAP.l - MAP.r) * (b - MAP.xr[0]) / (MAP.xr[1] - MAP.xr[0]), cv.height - MAP.b - (cv.height - MAP.t - MAP.b) * (t - MAP.yr[0]) / (MAP.yr[1] - MAP.yr[0])]; }
function drawMap() {
  const cv = $('#rp-map'); if (!cv || !S || !S.rindex) return;
  const g = cv.getContext('2d'), arm = $('#rp-map-arm').value || 'G0';
  g.fillStyle = '#fff'; g.fillRect(0, 0, cv.width, cv.height);
  g.strokeStyle = '#d9e0e5'; g.fillStyle = '#526371'; g.font = '11px system-ui';
  for (const b of [-25, -18, -11, -5, 0, 5, 11, 18, 25]) { const [x] = mapXY(cv, b, 1); g.beginPath(); g.moveTo(x, MAP.t); g.lineTo(x, cv.height - MAP.b); g.stroke(); g.fillText(b + '°', x - 8, cv.height - MAP.b + 14); }
  for (const t of [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]) { const [, y] = mapXY(cv, 0, t); g.beginPath(); g.moveTo(MAP.l, y); g.lineTo(cv.width - MAP.r, y); g.stroke(); g.fillText(t.toFixed(1) + ' s', 8, y + 4); }
  g.fillText('bearing (+ = robot left) →', cv.width / 2 - 60, cv.height - 8);
  for (const b of S.rindex.balls) {
    const [x, y] = mapXY(cv, b.bearing_deg, b.launch_step * 0.02), avoid = b.outcomes[arm] === 'avoid';
    g.fillStyle = avoid ? '#087e8b' : '#b3261e'; g.beginPath();
    if (b.aim_dy_m > 0) g.arc(x, y, 3.6, 0, 7); else g.rect(x - 3.2, y - 3.2, 6.4, 6.4);
    g.fill();
    if (S.replay && S.replay.file === b.file) { g.strokeStyle = '#ffb000'; g.lineWidth = 3; g.beginPath(); g.arc(x, y, 8, 0, 7); g.stroke(); g.lineWidth = 1; }
  }
  const c = S.cfg, [cx, cy] = mapXY(cv, c.bearing_deg, c.launch_s);
  g.strokeStyle = S.matches && S.matches.ok ? '#172b3b' : '#b3261e'; g.lineWidth = 2; g.beginPath(); g.moveTo(cx - 8, cy); g.lineTo(cx + 8, cy); g.moveTo(cx, cy - 8); g.lineTo(cx, cy + 8); g.stroke(); g.lineWidth = 1;
  g.fillStyle = '#526371'; g.fillText(`● aim +0.15  ■ aim −0.15 · teal avoid, red hit (${S.rrun.toUpperCase()} ${ARM_NAME[arm]}: ${S.rindex.avoid_totals[arm]}/${S.rindex.n_balls} avoided)`, MAP.l, 12);
  $('#rp-map-n').textContent = `${S.rindex.n_balls} ${S.rrun.toUpperCase()} balls · colour = outcome of`;
}
function mapClick(e) {
  const cv = $('#rp-map'), r = cv.getBoundingClientRect(), mx = (e.clientX - r.left) * cv.width / r.width, my = (e.clientY - r.top) * cv.height / r.height;
  let best = null, bd = 1e9;
  for (const b of S.rindex?.balls || []) { const [x, y] = mapXY(cv, b.bearing_deg, b.launch_step * 0.02), dd = Math.hypot(x - mx, y - my); if (dd < bd) { bd = dd; best = b; } }
  if (best && bd < 14) { setCfg({bearing_deg: best.bearing_deg, aim_dy_m: best.aim_dy_m, distance_m: 6, speed_m_s: 10, launch_s: round(best.launch_step * 0.02, 2)}); loadBall(best.file); }
}

function redraw() { if (!S || !S.alive || !S.alive() || !$('#lab-3d')) return; if (active()) renderStep(); else draw3d(); if (S.mode === 'replay') drawMap(); }
window.LoomingLab = {view, bind, redraw};
})();
