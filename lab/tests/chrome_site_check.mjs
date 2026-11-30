// [확실] Real-Chrome check of the whole static atlas (all eight views) as GitHub Pages would serve it.
// Per view: no console errors, no element wider than the viewport, every <img> decodes, every <video> loads
// metadata, every download/data link answers (byte range 0-0, no full download), and sampled files match SHA256SUMS
// (hashed in the browser with crypto.subtle).
//   node lab/tests/chrome_site_check.mjs --url http://127.0.0.1:8767/connectome-looming-alarm/ --out <dir> [--width 390 --height 844]
import {spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const BASE = arg('--url', 'http://127.0.0.1:8767/connectome-looming-alarm/');
const OUT = arg('--out', path.join(os.tmpdir(), 'site-chrome'));
const W = Number(arg('--width', 1440)), H = Number(arg('--height', 1000));
const ROOT = path.resolve(import.meta.dirname, '..', '..');
await fs.mkdir(OUT, {recursive: true});
const profile = await fs.mkdtemp(path.join(os.tmpdir(), 'site-chrome-profile-'));
const port = 9800 + Math.floor(Math.random() * 150);
const chrome = spawn('google-chrome', ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run',
  '--autoplay-policy=no-user-gesture-required', `--window-size=${W},${H}`, 'about:blank'], {stdio: 'ignore'});
const sleep = ms => new Promise(r => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); if (targets.length) break; } catch {} await sleep(200); }
const ws = new WebSocket(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r, {once: true}));
let id = 0; const pending = new Map(), logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === 'Runtime.exceptionThrown') logs.push({level: 'exception', text: m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text});
  if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) logs.push({level: m.params.type, text: m.params.args.map(a => a.value ?? a.description).join(' ')});
  if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') logs.push({level: 'log-error', text: m.params.entry.text + ' ' + (m.params.entry.url || '')}); });
const cdp = (method, params = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, m => m.error ? rej(Error(method + ': ' + m.error.message)) : res(m.result)); ws.send(JSON.stringify({id: i, method, params})); });
const js = async expr => { const r = await cdp('Runtime.evaluate', {expression: expr, awaitPromise: true, returnByValue: true}); if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || 'eval failed'); return r.result.value; };
const shot = async name => { const r = await cdp('Page.captureScreenshot', {format: 'png'}); const f = path.join(OUT, name + '.png'); await fs.writeFile(f, Buffer.from(r.data, 'base64')); return f; };
const report = {base: BASE, viewport: [W, H], chrome: (await cdp('Browser.getVersion')).product, views: {}, checks: [], shots: []};
const check = (name, ok, detail = '') => { report.checks.push({name, ok: !!ok, detail}); if (!ok) console.error('FAIL', name, String(detail).slice(0, 400)); };
const sums = Object.fromEntries((await fs.readFile(path.join(ROOT, 'SHA256SUMS'), 'utf8')).trim().split('\n').map(l => { const [h, ...f] = l.split(/\s+/); return [f.join(' '), h]; }));
try {
  await cdp('Runtime.enable'); await cdp('Log.enable'); await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride', {width: W, height: H, deviceScaleFactor: 1, mobile: W < 600});
  const views = ['home', 'experiments', 'compare', 'results', 'reproduce', 'data', 'limitations', 'lab'];
  for (const v of views) {
    logs.length = 0;
    await cdp('Page.navigate', {url: BASE + '#' + v});
    const t0 = Date.now();
    while (Date.now() - t0 < 20000 && !(await js(`(document.querySelector('main h1')?.textContent||'').length>5 && !/Loading/.test(document.querySelector('main').textContent.slice(0,40))`).catch(() => false))) await sleep(300);
    await sleep(v === 'compare' || v === 'lab' ? 2500 : 800);
    // force lazy images to load, then wait for decoding
    const imgs = await js(`Promise.all([...document.querySelectorAll('main img')].map(async i=>{i.loading='eager';try{await i.decode()}catch{}return [i.getAttribute('src'),i.naturalWidth]}))`);
    const vids = await js(`Promise.all([...document.querySelectorAll('main video')].map(v=>new Promise(r=>{v.preload='metadata';if(v.readyState>=1)return r([v.currentSrc||v.querySelector('source')?.src,v.readyState,v.duration]);const t=setTimeout(()=>r([v.currentSrc,v.readyState,v.duration,'timeout']),15000);v.addEventListener('loadedmetadata',()=>{clearTimeout(t);r([v.currentSrc,v.readyState,v.duration])},{once:true});v.addEventListener('error',()=>{clearTimeout(t);r([v.currentSrc,-1,0,'error'])},{once:true});v.load()})))`);
    const links = await js(`[...new Set([...document.querySelectorAll('main a[href]')].map(a=>a.getAttribute('href')).filter(h=>h&&!h.startsWith('#')&&!/^[a-z]+:/i.test(h)))]`);
    const statuses = await js(`Promise.all(${JSON.stringify(links)}.map(async h=>{try{const r=await fetch(h,{headers:{Range:'bytes=0-0'},cache:'no-store'});return [h,r.status]}catch(e){return [h,0]}}))`);
    const overflow = await js(`(()=>{const w=document.documentElement.clientWidth;const bad=[];for(const e of document.querySelectorAll('body *')){const r=e.getBoundingClientRect();const inScroll=(()=>{for(let p=e.parentElement;p&&p!==document.body;p=p.parentElement){const o=getComputedStyle(p).overflowX;if(o==='auto'||o==='scroll'||o==='hidden')return true}return false})();if(r.width>0&&r.right>w+1&&!inScroll&&getComputedStyle(e).position!=='fixed')bad.push((e.id?'#'+e.id:e.tagName.toLowerCase()+(e.className&&typeof e.className==='string'?'.'+e.className.split(' ')[0]:''))+' '+Math.round(r.right))}return {clientWidth:w,scrollWidth:document.documentElement.scrollWidth,elements:bad.slice(0,8)}})()`);
    report.views[v] = {images: imgs.length, broken_images: imgs.filter(x => !x[1]).map(x => x[0]), videos: vids.length,
      videos_not_loaded: vids.filter(x => !(x[1] >= 1 && x[2] > 0)), links: links.length,
      bad_links: statuses.filter(s => !(s[1] === 200 || s[1] === 206)), overflow, console: [...logs]};
    report.shots.push(await shot(`view_${v}`));
  }
  for (const [v, r] of Object.entries(report.views)) {
    check(`${v}: images decode`, r.broken_images.length === 0, r.broken_images.join(', '));
    check(`${v}: videos load metadata`, r.videos_not_loaded.length === 0, JSON.stringify(r.videos_not_loaded));
    check(`${v}: links and downloads answer`, r.bad_links.length === 0, JSON.stringify(r.bad_links));
    check(`${v}: no element wider than the viewport`, r.overflow.scrollWidth <= r.overflow.clientWidth + 1 && r.overflow.elements.length === 0, JSON.stringify(r.overflow));
    // the lab view's static-host status probe is a single expected 404 on a loopback preview
    const unexpected = r.console.filter(l => !(v === 'lab' && /404/.test(l.text) && /api\/lab\/status/.test(l.text)));
    check(`${v}: no console errors`, unexpected.length === 0, JSON.stringify(unexpected));
  }
  report.totals = {images: Object.values(report.views).reduce((a, r) => a + r.images, 0), videos: Object.values(report.views).reduce((a, r) => a + r.videos, 0),
    links: Object.values(report.views).reduce((a, r) => a + r.links, 0)};
  // all indexed recordings: each must load metadata in this browser (not just the ones the Compare view shows)
  const allVideos = await js(`(async()=>{const idx=await (await fetch('media/index.json')).json();const out=[];for(const m of idx){out.push(await new Promise(r=>{const v=document.createElement('video');v.preload='metadata';v.muted=true;const t=setTimeout(()=>r([m.file,v.readyState,'timeout']),15000);v.onloadedmetadata=()=>{clearTimeout(t);r([m.file,v.readyState,v.duration,v.videoWidth,v.videoHeight])};v.onerror=()=>{clearTimeout(t);r([m.file,-1,'error'])};v.src=m.file}))}const tl=await Promise.all(idx.map(async m=>[m.timeline,(await fetch(m.timeline)).status]));return {videos:out,timelines_bad:tl.filter(x=>x[1]!==200)}})()`);
  report.all_videos = {n: allVideos.videos.length, bad: allVideos.videos.filter(x => !(x[1] >= 1 && x[2] > 0)), timelines_bad: allVideos.timelines_bad};
  check('all 110 indexed recordings load metadata and have a timeline', allVideos.videos.length === 110 && report.all_videos.bad.length === 0 && allVideos.timelines_bad.length === 0, JSON.stringify(report.all_videos).slice(0, 500));
  // SHA-256 in the browser for a sample of served files against SHA256SUMS
  const sample = ['app.js', 'lab.js', 'lab.css', 'index.html', 'data/replay/d450/index.json', 'data/replay/d452/index.json', 'data/d450_episodes.csv',
    'data/recorded_npz/d450_main/gf_G0_b0_ep0.npz', 'data/recorded_npz/d452_main/gf_TTC_d321_b5_ep0.npz', 'media/featured.mp4', 'figures/index.json', 'SHA256SUMS'];
  const repoPath = p => (['app.js', 'lab.js', 'lab.css', 'index.html'].includes(p) ? 'web/' + p : p);
  const hashes = await js(`Promise.all(${JSON.stringify(sample)}.map(async p=>{const b=await (await fetch(p,{cache:'no-store'})).arrayBuffer();const h=await crypto.subtle.digest('SHA-256',b);return [p,[...new Uint8Array(h)].map(x=>x.toString(16).padStart(2,'0')).join(''),b.byteLength]}))`);
  report.sha256 = hashes.map(([p, h, n]) => ({file: p, bytes: n, served: h, listed: sums[repoPath(p)] ?? null}));
  for (const s of report.sha256) if (s.file !== 'SHA256SUMS') check(`sha256 ${s.file}`, s.listed && s.served === s.listed, JSON.stringify(s));
  const local = (await import('node:crypto')).createHash('sha256').update(await fs.readFile(path.join(ROOT, 'SHA256SUMS'))).digest('hex');
  check('served SHA256SUMS equals the repository file', report.sha256.find(s => s.file === 'SHA256SUMS').served === local);
} catch (e) { report.error = String(e.stack || e); }
finally { ws.close(); chrome.kill('SIGTERM'); await sleep(300); await fs.rm(profile, {recursive: true, force: true}); }
report.pass = !report.error && report.checks.every(c => c.ok);
await fs.writeFile(path.join(OUT, 'report.json'), JSON.stringify(report, null, 1));
console.log(JSON.stringify({pass: report.pass, error: report.error, totals: report.totals, failed: report.checks.filter(c => !c.ok).map(c => c.name)}, null, 1));
process.exit(report.pass ? 0 : 1);
