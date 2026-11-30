// [확실] Collect every translatable unit that the site renders (all views, all lab modes), using the same unit
// rule as web/i18n.js. Output: JSON {units: {key: count}, attrs: {...}, canvas: {...}} for building web/i18n-ko.json.
//   node lab/tests/collect_strings.mjs --url http://127.0.0.1:8767/connectome-looming-alarm/ --out strings.json
import {spawn} from 'node:child_process'; import fs from 'node:fs/promises'; import os from 'node:os'; import path from 'node:path';
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const BASE = arg('--url', 'http://127.0.0.1:8767/connectome-looming-alarm/'), OUT = arg('--out', 'strings.json');
const profile = await fs.mkdtemp(path.join(os.tmpdir(), 'i18n-'));
const port = 9300 + Math.floor(Math.random() * 150);
const chrome = spawn('google-chrome', ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', '--window-size=1300,1000', 'about:blank'], {stdio: 'ignore'});
const sleep = ms => new Promise(r => setTimeout(r, ms)); let t;
for (let i = 0; i < 50; i++) { try { t = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); if (t.length) break; } catch {} await sleep(200); }
const ws = new WebSocket(t.find(x => x.type === 'page').webSocketDebuggerUrl); await new Promise(r => ws.addEventListener('open', r, {once: true}));
let id = 0; const pend = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
const cdp = (method, params = {}) => new Promise(r => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({id: i, method, params})); });
const js = async e => (await cdp('Runtime.evaluate', {expression: e, awaitPromise: true, returnByValue: true})).result?.result?.value;
await cdp('Runtime.enable'); await cdp('Page.enable');
await cdp('Page.addScriptToEvaluateOnNewDocument', {source: `try{localStorage.setItem('atlas-lang','en')}catch{};window.__canvas=new Set();const f=CanvasRenderingContext2D.prototype.fillText;CanvasRenderingContext2D.prototype.fillText=function(t,...a){window.__canvas.add(String(t));return f.call(this,t,...a)}`});
const harvest = `(()=>{const U=window.I18N_UNITS;const out={units:U.collect(document.body),canvas:[...window.__canvas]};return out})()`;
const all = {units: {}, canvas: {}};
const add = r => { for (const k of r.units) all.units[k] = (all.units[k] || 0) + 1; for (const k of r.canvas) all.canvas[k] = (all.canvas[k] || 0) + 1; };
const go = async (hash, wait = 2500) => { await cdp('Page.navigate', {url: BASE + '#' + hash}); await sleep(wait); };
for (const v of ['home', 'experiments', 'compare', 'results', 'reproduce', 'data', 'limitations']) {
  await go(v, 3000);
  if (v === 'compare') await js(`document.querySelector('#play')?.click()`), await sleep(800);
  await js(`document.querySelectorAll('details').forEach(d=>d.open=true)`); await sleep(300);
  add(await js(harvest));
}
// lab: gallery (each condition), replay with a ball, local (no server), remote
await go('lab/gallery', 5000);
for (const a of ['G0', 'G1sym', 'TTC_d321']) { await js(`document.querySelector('#gp-arm [data-arm="${a}"]')?.click()`); for (const st of [30, 62, 75, 90, 140, 299]) { await js(`(()=>{const t=document.querySelector('#lab-time');t.value=${st};t.dispatchEvent(new Event('input'))})()`); await sleep(150); add(await js(harvest)); } }
await go('lab/replay', 3000); await js(`document.querySelector('#lab-example').click()`); await sleep(300); await js(`document.querySelector('#lab-find').click()`); await sleep(2500);
for (const st of [10, 62, 75, 120, 299]) { await js(`(()=>{const t=document.querySelector('#lab-time');t.value=${st};t.dispatchEvent(new Event('input'))})()`); await sleep(150); add(await js(harvest)); }
await js(`(()=>{const e=document.querySelector('#distance_m');e.value=8;e.dispatchEvent(new Event('input'))})()`); await sleep(400); add(await js(harvest));
await js(`(()=>{const s=document.querySelector('#rp-run');s.value='d452';s.dispatchEvent(new Event('change'))})()`); await sleep(2500); add(await js(harvest));
await go('lab/local', 3000); add(await js(harvest));
await go('lab/remote', 2000); add(await js(harvest));
ws.close(); chrome.kill(); await sleep(300); await fs.rm(profile, {recursive: true, force: true});
await fs.writeFile(OUT, JSON.stringify(all, null, 1));
console.log('units', Object.keys(all.units).length, 'canvas', Object.keys(all.canvas).length);
