// [확실] Real-Chrome end-to-end check of the Interactive Lab (Chrome DevTools Protocol, no extra packages).
// Uses a throw-away profile, real mouse events on the 3D canvas and a real Launch click.
//   node lab/tests/chrome_check.mjs --url http://127.0.0.1:8768/connectome-looming-alarm/#lab --out <dir> [--launch] [--static]
import {spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const URL_ = arg('--url', 'http://127.0.0.1:8768/connectome-looming-alarm/#lab');
const OUT = arg('--out', path.join(os.tmpdir(), 'lab-chrome'));
const LAUNCH = process.argv.includes('--launch'), STATIC = process.argv.includes('--static');
const W = Number(arg('--width', 1440)), H = Number(arg('--height', 1000));
await fs.mkdir(OUT, {recursive: true});
const profile = await fs.mkdtemp(path.join(os.tmpdir(), 'lab-chrome-profile-'));
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn('google-chrome', ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run',
  '--no-default-browser-check', `--window-size=${W},${H}`, 'about:blank'], {stdio: 'ignore'});
const sleep = ms => new Promise(r => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); if (targets.length) break; } catch {} await sleep(200); }
const page = targets.find(t => t.type === 'page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r, {once: true}));
let id = 0; const pending = new Map(), logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === 'Runtime.exceptionThrown') logs.push({level: 'exception', text: m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text});
  if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) logs.push({level: m.params.type, text: m.params.args.map(a => a.value ?? a.description).join(' ')});
  if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') logs.push({level: 'log-error', text: m.params.entry.text + ' ' + (m.params.entry.url || '')}); });
const cdp = (method, params = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, m => m.error ? rej(Error(method + ': ' + m.error.message)) : res(m.result)); ws.send(JSON.stringify({id: i, method, params})); });
const js = async expr => { const r = await cdp('Runtime.evaluate', {expression: expr, awaitPromise: true, returnByValue: true}); if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || 'eval failed'); return r.result.value; };
const waitFor = async (expr, ms = 30000, what = expr) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (await js(expr).catch(() => false)) return; await sleep(500); } throw Error('timeout: ' + what); };
const shot = async (name, full = false) => { const r = await cdp('Page.captureScreenshot', {format: 'png', captureBeyondViewport: full}); const f = path.join(OUT, name + '.png'); await fs.writeFile(f, Buffer.from(r.data, 'base64')); return f; };
const mouse = (type, x, y, extra = {}) => cdp('Input.dispatchMouseEvent', {type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: 1, ...extra});
const report = {url: URL_, chrome: (await cdp('Browser.getVersion')).product, viewport: [W, H], checks: [], shots: []};
const check = (name, ok, detail = '') => { report.checks.push({name, ok: !!ok, detail}); if (!ok) console.error('FAIL', name, detail); };
async function replayScenario() {
  const set = async (o) => js(`(()=>{const o=${JSON.stringify(o)};for(const[k,v]of Object.entries(o)){const e=document.querySelector('#'+k);e.value=v;e.dispatchEvent(new Event('input'))}})()`);
  await waitFor(`!!document.querySelector('#rp-match table')`, 10000, 'match table');
  await set({bearing_deg: 15, distance_m: 6, speed_m_s: 10, aim_dy_m: 0.15, launch_s: 1.2});
  await sleep(200);
  report.replay_match = await js(`document.querySelector('#rp-match').innerText`);
  check('supported setting lists nearest recorded balls with differences', /nearest recorded balls|matches this setting/.test(report.replay_match) && /Δ bearing/i.test(report.replay_match));
  await js(`document.querySelector('#lab-find').click()`);
  await waitFor(`/Recorded ball b/.test(document.querySelector('#rp-title').textContent)`, 10000, 'replay loaded');
  const file = await js(`(()=>{const t=document.querySelector('#rp-title').textContent.match(/b(\\d+)·e(\\d+)/);return 'ball_b'+t[1]+'_e'+t[2]+'.json'})()`);
  const idx = await js(`fetch('data/replay/d450/index.json').then(r=>r.json())`);
  const row = idx.balls.find(b => b.file === file);
  const shown = await js(`[...document.querySelectorAll('#rp-table tbody tr')].map(r=>[r.children[0].textContent.trim(), r.children[1].textContent.trim().toLowerCase()])`);
  report.replay_shown = {file, shown, registered: row && row.outcomes};
  check('replayed outcomes equal the registered D450 outcomes', row && shown.length === 3 && shown.every(([n, o], i) => o.startsWith(row.outcomes[['G0', 'G1sym', 'TTC_d321'][i]] === 'avoid' ? 'avoided' : 'hit')), JSON.stringify(report.replay_shown));
  check('replay labelled not a new computation', /not a new computation/i.test(await js(`document.querySelector('#rp-table').innerText`)));
  const asked = await js(`document.querySelector('.rp-asked').innerText`);
  check('a nearest (non-identical) record says it is not the visitor\'s setting', /not your setting/i.test(asked) && /None of it is a result for the setting you chose/.test(asked), asked);
  check('editor snaps to the recorded ball\'s own values', Math.abs(await js(`+document.querySelector('#bearing_deg').value`) - row.bearing_deg) < 1e-9 && Math.abs(await js(`+document.querySelector('#launch_s').value`) - row.launch_step * 0.02) < 1e-9);
  check('no camera, GF or limb data is drawn in replay', /not recorded/.test(await js(`document.querySelector('#rp-now').innerText`)) && /Limb motion was not recorded/.test(await js(`document.querySelector("#lab-3d-caption").innerText`)));
  const first = row.lead_s ? Math.round((row.launch_step * 0.02 + 0.6 - row.lead_s.G0) / 0.02) - 1 : 80;
  await js(`(()=>{const s=document.querySelector('#lab-time');s.value=${first + 2};s.dispatchEvent(new Event('input'))})()`);
  await js(`document.querySelector('#lab-3d').scrollIntoView({block:'start'})`); await sleep(300);
  report.shots.push(await shot('20_replay_3d'));
  await js(`document.querySelector('#rp-title').scrollIntoView({block:'start'})`); await sleep(300);
  report.shots.push(await shot('21_replay_table_map'));
  await js(`document.querySelector('#rp-timeline').scrollIntoView({block:'center'})`); await sleep(300);
  report.shots.push(await shot('22_replay_timeline'));
  // a setting that no recorded ball has: must be refused, never substituted
  const before = await js(`document.querySelector('#rp-title').textContent`);
  await set({distance_m: 8});
  await sleep(200);
  const msg = await js(`document.querySelector('#rp-match').innerText`);
  check('unrecorded setting is refused, not substituted', /No recorded episode for this setting/.test(msg) && /distance/.test(msg) && await js(`document.querySelector('#lab-find').disabled`), msg);
  await js(`document.querySelector('#rp-match').scrollIntoView({block:'start'})`); await sleep(200);
  report.shots.push(await shot('23_replay_unsupported'));
  check('previous replay stays labelled as the recorded ball it is', before === await js(`document.querySelector('#rp-title').textContent`));
  check('changing the setting marks the shown replay as stale', await js(`!document.querySelector('#rp-stale').hidden && document.querySelector('#rp-table').classList.contains('rp-dim')`));
  // pick a ball on the map
  await js(`document.querySelector('#rp-map').scrollIntoView({block:'center'})`); await sleep(900);   // let smooth scrolling settle
  const pt = await js(`(()=>{const cv=document.querySelector('#rp-map');const r=cv.getBoundingClientRect();return [r.left,r.top,r.width/cv.width,r.height/cv.height]})()`);
  const tgt = idx.balls.find(b => b.bearing_deg < -15 && b.outcomes.G0 === 'hit') || idx.balls[0];
  const px = 50 + (560 - 70) * (tgt.bearing_deg + 27) / 54, py = 360 - 40 - (360 - 60) * (tgt.launch_step * 0.02 - 0.98) / 0.54;
  report.map_rect_top_measured = pt[1]; report.scroll_measured = await js(`[scrollY, visualViewport.offsetTop, visualViewport.pageTop]`);
  report.map_aspect = {x_scale: pt[2], y_scale: pt[3], viewport: await js(`[innerWidth, document.documentElement.scrollWidth, visualViewport.scale, visualViewport.width]`)};
  await js(`(()=>{window.__clicks=[];document.querySelector('#rp-map').addEventListener('click',e=>window.__clicks.push([e.clientX,e.clientY,e.currentTarget.getBoundingClientRect().top,scrollY,visualViewport.offsetTop,visualViewport.pageTop]),{once:true})})()`);
  check('map canvas is not distorted (x and y display scales within 2 %)', Math.abs(pt[2] / pt[3] - 1) < 0.02, JSON.stringify(report.map_aspect));
  // input coordinates are relative to the visual viewport, getBoundingClientRect to the layout viewport
  const vv = await js(`[visualViewport.offsetLeft, visualViewport.offsetTop]`);
  const cx = pt[0] + px * pt[2] - vv[0], cy = pt[1] + py * pt[3] - vv[1];
  if (W < 600) {   // phones deliver taps; synthetic mouse events are offset in mobile emulation (layout vs visual viewport)
    await cdp('Emulation.setTouchEmulationEnabled', {enabled: true, maxTouchPoints: 1});
    await cdp('Input.dispatchTouchEvent', {type: 'touchStart', touchPoints: [{x: cx, y: cy}]});
    await cdp('Input.dispatchTouchEvent', {type: 'touchEnd', touchPoints: []});
  } else { await mouse('mousePressed', cx, cy); await mouse('mouseReleased', cx, cy); }
  report.map_click = {target: tgt.file, bearing: tgt.bearing_deg, launch: tgt.launch_step * 0.02, at: [pt[0] + px * pt[2], pt[1] + py * pt[3]], scale: [pt[2], pt[3]]};
  try { await waitFor(`document.querySelector('#rp-title').textContent.includes('b${tgt.block}·e${tgt.env}')`, 8000, 'map click loads ball'); }
  catch (e) { report.map_click.loaded = await js(`document.querySelector('#rp-title').textContent`); report.map_click.client = await js(`window.__clicks`); throw e; }
  check('clicking the map loads that recorded ball and resets the setting to it', Math.abs(await js(`+document.querySelector('#bearing_deg').value`) - tgt.bearing_deg) < 1e-6);
  // D452 mirror pairs: switch the recorded run, replay a ball, then its mirror partner
  await js(`(()=>{const e=document.querySelector('#rp-run');e.value='d452';e.dispatchEvent(new Event('change'))})()`);
  await sleep(500);
  await set({bearing_deg: -12, distance_m: 6, speed_m_s: 10, aim_dy_m: -0.15, launch_s: 1.2});
  await sleep(200);
  await js(`document.querySelector('#lab-find').click()`);
  await waitFor(`/D452 · Recorded ball b\\d+·e\\d+ · pair/.test(document.querySelector('#rp-title').textContent)`, 10000, 'd452 replay');
  const idx2 = await js(`fetch('data/replay/d452/index.json').then(r=>r.json())`);
  const t1 = await js(`document.querySelector('#rp-title').textContent`);
  await js(`document.querySelector('#rp-partner').click()`);
  await waitFor(`document.querySelector('#rp-title').textContent !== ${JSON.stringify(t1)}`, 8000, 'partner loaded');
  const t2 = await js(`document.querySelector('#rp-title').textContent`);
  const pair = (t1.match(/pair (\S+)/) || [])[1], pair2 = (t2.match(/pair (\S+)/) || [])[1];
  const shown2 = await js(`[...document.querySelectorAll('#rp-table tbody tr')].map(r=>r.children[1].textContent.trim().toLowerCase())`);
  const f2 = await js(`(()=>{const t=document.querySelector('#rp-title').textContent.match(/b(\\d+)·e(\\d+)/);return 'ball_b'+t[1]+'_e'+t[2]+'.json'})()`);
  const row2 = idx2.balls.find(b => b.file === f2);
  report.d452 = {t1, t2, shown2, registered: row2 && row2.outcomes};
  check('D452 mirror partner shares the pair id and shows registered outcomes', pair && pair === pair2 && row2 && shown2.every((o, i) => o.startsWith(row2.outcomes[['G0', 'G1sym', 'TTC_d321'][i]] === 'avoid' ? 'avoided' : 'hit')), JSON.stringify(report.d452));
  await js(`document.querySelector('#rp-title').scrollIntoView({block:'start'})`); await sleep(300);
  report.shots.push(await shot('24_d452_partner'));
}

try {
  await cdp('Runtime.enable'); await cdp('Log.enable'); await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride', {width: W, height: H, deviceScaleFactor: 1, mobile: W < 600});
  await cdp('Page.navigate', {url: URL_});
  await waitFor(`!!document.querySelector('#lab-3d')`, 20000, 'lab view');
  await waitFor(`!/Checking/.test(document.querySelector('#lab-mode').textContent)`, 20000, 'mode resolved');
  const mode = await js(`document.querySelector('#lab-mode').textContent`);
  report.mode = mode;
  check('default mode is Robot dodge, labelled precomputed real runs', /ROBOT DODGE · PRECOMPUTED REAL RUNS/.test(mode), mode);
  await waitFor(`/^Run \\d{8}T/.test(document.querySelector('#lab-run-title')?.textContent||'')`, 20000, 'gallery run loaded');
  check('gallery opens a real run, labelled computed in advance, with no re-run button', /Computed in advance/.test(await js(`document.querySelector('#lab-table').textContent`)) && await js(`!document.querySelector('#lab-rerun') && document.querySelectorAll('#gp-bearing .chip').length >= 1`));
  { const st = await js(`Promise.all([...document.querySelectorAll('#lab-downloads a')].map(async a=>[a.getAttribute('href'),(await fetch(a.href,{headers:{Range:'bytes=0-0'},cache:'no-store'})).status]))`); report.gallery_downloads = st; check('gallery downloads answer', st.length >= 2 && st.every(x => x[1] === 200 || x[1] === 206), JSON.stringify(st)); }
  report.shots.push(await shot('00_gallery_default'));
  if (process.argv.includes('--replay')) { await js(`document.querySelector('#tab-replay').click()`); await sleep(400); check('replay tab labelled no computation', /RECORDED REPLAY · NO COMPUTATION/.test(await js(`document.querySelector('#lab-mode').textContent`))); await replayScenario(); }
  const tab = async m => { await js(`document.querySelector('#tab-${m}').click()`); await sleep(300); return js(`document.querySelector('#lab-mode').textContent`); };
  const remote = await tab('remote');
  check('remote tab says not available and its button is disabled', /REMOTE REAL COMPUTATION · NOT AVAILABLE/.test(remote) && await js(`document.querySelector('#lab-remote-btn').disabled && !document.querySelector('#lab-remote').hidden`), remote);
  const localMode = await tab('local');
  if (STATIC) {
    check('local tab without server says no server', /LOCAL REAL COMPUTATION · NO SERVER/.test(localMode), localMode);
    check('launch disabled without server', await js(`document.querySelector('#lab-launch').disabled`));
  } else if (process.argv.includes('--history')) {
    await waitFor(`/Same configuration, repeated/.test(document.querySelector('#lab-history').innerText)`, 20000, 'history groups');
    report.history = await js(`document.querySelector('#lab-history').innerText`);
    check('history shows the repeated configuration with per-condition outcomes', /G0[^\n]*hit, hit, avoid|hit, avoid, hit|avoid, hit, hit/.test(report.history), report.history.slice(-600));
    { const bt = await js(`document.querySelector('#lab-mode').textContent`); check('engine off is shown, launch disabled', /engine off/.test(bt) && await js(`document.querySelector('#lab-launch').disabled`), bt); }
    await js(`document.querySelector('#lab-history-box').scrollIntoView({block:'start'})`); await sleep(300);
    report.shots.push(await shot('30_history_repeats'));
  } else {
    await waitFor(`/engine ready/.test(document.querySelector('#lab-mode').textContent)`, 240000, 'engine ready');
    check('live mode labelled real computation', /LOCAL REAL COMPUTATION · engine ready/.test(await js(`document.querySelector('#lab-mode').textContent`)));
  }
  report.shots.push(await shot('01_initial'));
  // --- 3D drag: press at a launch point, release toward the robot lateral axis
  const box = await js(`(()=>{const r=document.querySelector('#lab-3d').getBoundingClientRect();return [r.left,r.top,r.width,r.height]})()`);
  await js(`document.querySelector('#lab-3d').scrollIntoView({block:'center'})`); await sleep(300);
  const b2 = await js(`(()=>{const r=document.querySelector('#lab-3d').getBoundingClientRect();return [r.left,r.top,r.width,r.height]})()`);
  const before = await js(`['bearing_deg','distance_m','aim_dy_m'].map(k=>+document.querySelector('#'+k).value)`);
  // launch point (5, -2.5) m on the floor, drag toward (2, -1.3): the line crosses the lateral axis at y ≈ -0.5 m
  const p0 = await js(`document.querySelector('#lab-3d').labProject([5,-2.5,0])`), p1 = await js(`document.querySelector('#lab-3d').labProject([2,-1.3,0])`);
  await mouse('mousePressed', ...p0); for (let i = 1; i <= 8; i++) await mouse('mouseMoved', p0[0] + (p1[0] - p0[0]) * i / 8, p0[1] + (p1[1] - p0[1]) * i / 8); await mouse('mouseReleased', ...p1);
  const after = await js(`['bearing_deg','distance_m','aim_dy_m'].map(k=>+document.querySelector('#'+k).value)`);
  check('3D drag changes launch parameters', JSON.stringify(before) !== JSON.stringify(after), JSON.stringify({before, after, box}));
  report.drag = {before, after};
  report.shots.push(await shot('02_after_drag'));
  // orbit with shift-drag must not change parameters
  await mouse('mousePressed', ...p1, {modifiers: 8}); await mouse('mouseMoved', p1[0] + 80, p1[1] + 10, {modifiers: 8}); await mouse('mouseReleased', p1[0] + 80, p1[1] + 10, {modifiers: 8});
  const orbit = await js(`['bearing_deg','distance_m','aim_dy_m'].map(k=>+document.querySelector('#'+k).value)`);
  check('shift-drag orbits without changing the launch', JSON.stringify(orbit) === JSON.stringify(after));
  // example button restores a D450-like geometry and the envelope note says so
  await js(`document.querySelector('#lab-example').click()`); await sleep(200);
  check('example sets D450-envelope geometry', /Inside the D450 launch envelope/.test(await js(`document.querySelector('#lab-envelope').textContent`)));
  await js(`(()=>{const e=document.querySelector('#distance_m');e.value='8';e.dispatchEvent(new Event('input'))})()`);
  check('exploratory geometry is flagged', /Exploratory geometry/.test(await js(`document.querySelector('#lab-envelope').textContent`)));
  const OPEN = arg('--open', null);
  if (OPEN && !STATIC) {
    await waitFor(`!!document.querySelector('[data-open="${OPEN}"]')`, 20000, 'history row');
    await js(`document.querySelector('[data-open="${OPEN}"]').click()`);
    await waitFor(`!document.querySelector('#lab-results').hidden`, 60000, 'opened run');
    report.result_table = await js(`document.querySelector('#lab-table').innerText`);
    await js(`document.querySelector('#lab-results').scrollIntoView({block:'start'})`); await sleep(400);
    report.shots.push(await shot('10_opened_results'));
    const alarmStep = await js(`(()=>{const t=[...document.querySelectorAll('#lab-table tbody tr')][0].children[2].textContent;return Math.round(parseFloat(t)/0.02)-1})()`);
    await js(`(()=>{const s=document.querySelector('#lab-time');s.value=${alarmStep + 3};s.dispatchEvent(new Event('input'))})()`);
    await js(`document.querySelector('#lab-3d').scrollIntoView({block:'start'})`); await sleep(300);
    report.shots.push(await shot('11_opened_3d'));
    await js(`document.querySelector('.lab-timeline').scrollIntoView({block:'start'})`); await sleep(300);
    report.shots.push(await shot('12_opened_timeline'));
    if (process.argv.includes('--rerun')) {
      const first = await js(`[...document.querySelectorAll('#lab-table tbody tr')].map(r=>[...r.children].slice(0,9).map(c=>c.textContent))`);
      await js(`document.querySelector('#lab-rerun').click()`);
      await waitFor(`/Running|Queued/.test(document.querySelector('#lab-progress').textContent)`, 15000, 'rerun started');
      await waitFor(`document.querySelector('#lab-progress').textContent===''`, 900000, 'rerun finished');
      const second = await js(`[...document.querySelectorAll('#lab-table tbody tr')].map(r=>[...r.children].slice(0,9).map(c=>c.textContent))`);
      report.rerun = {first, second, run_id: await js(`document.querySelector('#lab-run-title').textContent`)};
      // [확실] physics and the neural seed repeat exactly, RTX frames do not: outcomes near the threshold can change
      // (README "Reproducibility"). Record agreement as data; check that the page reports repeats side by side.
      const pick = rows => rows.map(r => [r[0], r[1], r[4], r[5]]);
      report.rerun.alarm_shift_s = first.map((r, i) => Math.round((parseFloat(second[i][2]) - parseFloat(r[2])) * 100) / 100);
      report.rerun.same_outcome_side_dodge = JSON.stringify(pick(first)) === JSON.stringify(pick(second));
      await js(`document.querySelector('#tab-local').click()`); await sleep(1500);
      check('history groups the repeated configuration', /Same configuration, repeated/.test(await js(`document.querySelector('#lab-history').innerText`)));
      report.shots.push(await shot('13_rerun_results'));
    }
    check('opened run shows English failure cause', !/[가-힣]/.test(report.result_table), report.result_table);
  }
  if (LAUNCH && !STATIC) {
    // a D450-like right-side ball, three conditions, explicit seed
    await js(`(()=>{const set=(k,v)=>{const e=document.querySelector('#'+k);e.value=v;e.dispatchEvent(new Event('input'))};set('bearing_deg',-12.5);set('distance_m',6);set('aim_dy_m',-0.15);set('speed_m_s',10);set('launch_s',1.2);set('seed',20261130);
      for(const cb of document.querySelectorAll('input[name=arm]')){const want=['G0','G1sym','TTC_d321'].includes(cb.value);if(cb.checked!==want){cb.click()}}})()`);
    await sleep(200);
    report.shots.push(await shot('03_configured'));
    const lb = await js(`(()=>{const b=document.querySelector('#lab-launch');b.scrollIntoView({block:'center'});const r=b.getBoundingClientRect();return [r.left+r.width/2,r.top+r.height/2,b.disabled]})()`);
    check('launch enabled with engine ready', !lb[2]);
    await sleep(200);
    await mouse('mousePressed', lb[0], lb[1]); await mouse('mouseReleased', lb[0], lb[1]);
    await waitFor(`/Running|Queued/.test(document.querySelector('#lab-progress').textContent)`, 15000, 'progress shown');
    report.progress_sample = await js(`document.querySelector('#lab-progress').textContent`);
    await sleep(20000); report.shots.push(await shot('04_running'));
    await waitFor(`!document.querySelector('#lab-results').hidden`, 600000, 'results');
    report.result_table = await js(`document.querySelector('#lab-table').innerText`);
    check('three condition rows', (await js(`document.querySelectorAll('#lab-table tbody tr').length`)) === 3);
    check('labels real + exploratory', /real computation/i.test(report.result_table) && /not D450\/D452 evidence/i.test(report.result_table));
    check('replay agreement shown', /matches live|mismatch/.test(report.result_table), report.result_table);
    await js(`document.querySelector('#lab-results').scrollIntoView({block:'start'})`); await sleep(400);
    report.shots.push(await shot('05_results', true));
    // move playhead to the G0 alarm and capture the synchronised views
    const alarmStep = await js(`(()=>{const t=[...document.querySelectorAll('#lab-table tbody tr')][0].children[2].textContent;return Math.round(parseFloat(t)/0.02)-1})()`);
    report.alarm_step = alarmStep;
    if (Number.isFinite(alarmStep) && alarmStep > 0) await js(`(()=>{const s=document.querySelector('#lab-time');s.value=${alarmStep + 3};s.dispatchEvent(new Event('input'))})()`);
    await js(`document.querySelector('#lab-3d').scrollIntoView({block:'start'})`); await sleep(300);
    report.shots.push(await shot('06_alarm_3d'));
    await js(`document.querySelector('.lab-grid2').scrollIntoView({block:'start'})`); await sleep(300);
    report.shots.push(await shot('07_alarm_signals'));
    report.now_panel = await js(`document.querySelector('#lab-now').innerText`);
    check('GF L/R instantaneous counts visible', /GF spikes L \/ R[^\n]*\n\d+ \/ \d+/.test(report.now_panel), report.now_panel);
    const dls = await js(`Promise.all([...document.querySelectorAll('#lab-downloads a')].map(async a=>{const r=await fetch(a.href);return [a.textContent,r.status,(await r.blob()).size]}))`);
    report.downloads = dls;
    check('all downloads respond 200', dls.length >= 4 && dls.every(d => d[1] === 200 && d[2] > 100), JSON.stringify(dls));
    const conf = await js(`fetch([...document.querySelectorAll('#lab-downloads a')][0].href).then(r=>r.json())`);
    check('config carries rerun body and file hashes', conf.rerun && conf.rerun.body.seed === 20261130 && conf.arm_files.G0.timing.sha256.length === 64);
    report.run_id = conf.run_id;
  }
  // [확실] static mode on a loopback preview: the single 404 of the status probe is how 'no server' is detected
  const unexpected = logs.filter(l => !(STATIC && /404/.test(l.text) && /api\/lab\/status/.test(l.text)));
  report.console = logs;
  check('no console errors or exceptions', unexpected.length === 0 && (!STATIC || logs.length <= 1), JSON.stringify(logs));
} catch (e) {
  report.error = String(e.stack || e); report.console = logs;
  try { report.shots.push(await shot('99_error')); } catch {}
} finally {
  ws.close(); chrome.kill('SIGTERM'); await sleep(300); await fs.rm(profile, {recursive: true, force: true});
}
report.pass = !report.error && report.checks.every(c => c.ok);
await fs.writeFile(path.join(OUT, 'report.json'), JSON.stringify(report, null, 1));
console.log(JSON.stringify({pass: report.pass, error: report.error, checks: report.checks.map(c => (c.ok ? 'ok   ' : 'FAIL ') + c.name)}, null, 1));
process.exit(report.pass ? 0 : 1);
