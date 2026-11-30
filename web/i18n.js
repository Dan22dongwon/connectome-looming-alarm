// [확실] English ⇄ Korean switch for the whole atlas, including the Interactive Lab and canvas labels.
// The pages are rendered in English by app.js / lab.js. When Korean is selected, every rendered "unit" (a block of
// running text, see unitOf) is looked up in i18n-ko.json and replaced; anything without a translation stays English.
// Numbers, file names, hashes and data values are never translated. The choice is kept in localStorage.
(function () {
  const INLINE = new Set(['A', 'B', 'I', 'EM', 'STRONG', 'CODE', 'SPAN', 'SMALL', 'SUP', 'SUB', 'ABBR', 'KBD', 'BR', 'MARK', 'U', 'S', 'Q', 'TIME']);
  const SAFE = new Set(['A', 'B', 'I', 'EM', 'STRONG', 'CODE', 'SPAN', 'SMALL', 'SUP', 'SUB', 'BR', 'MARK', 'U', 'S', 'Q', 'ABBR', 'KBD']);
  const SKIP = new Set(['SCRIPT', 'STYLE', 'CODE', 'PRE', 'TEXTAREA', 'INPUT', 'NOSCRIPT', 'svg', 'SVG', 'CANVAS', 'VIDEO']);
  const ATTRS = ['title', 'aria-label', 'alt', 'placeholder'];
  const norm = s => String(s).replace(/\s+/g, ' ').trim();
  const hasWords = s => /[A-Za-z]{2}/.test(s);
  const directText = el => { for (const n of el.childNodes) if (n.nodeType === 3 && /\S/.test(n.nodeValue)) return true; return false; };
  const skipped = el => { for (let e = el; e; e = e.parentElement) { if (SKIP.has(e.tagName) || (e.dataset && e.dataset.i18n === 'off')) return true; } return false; };
  function unitOf(textNode) {
    let e = textNode.parentElement;
    while (e && INLINE.has(e.tagName) && e.parentElement && directText(e.parentElement)) e = e.parentElement;
    return e;
  }
  function safe(el) { for (const d of el.querySelectorAll('*')) { if (!SAFE.has(d.tagName) || d.id) return false; } return true; }
  // a unit's key: normalised innerHTML for "safe" units (only formatting inside), else per text node
  function units(root) {
    const out = [], seen = new Set();
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) {
      if (!/\S/.test(n.nodeValue) || !n.parentElement || skipped(n.parentElement)) continue;
      const u = unitOf(n);
      if (!u || seen.has(u)) { if (u && seen.has(u) && !safe(u)) out.push({node: n}); continue; }
      seen.add(u);
      if (safe(u)) out.push({el: u}); else out.push({node: n});
    }
    return out;
  }
  function collect(root) {     // used by lab/tests/collect_strings.mjs
    const keys = new Set();
    for (const x of units(root)) { const k = x.el ? norm(x.el.innerHTML) : norm(x.node.nodeValue); if (hasWords(k.replace(/<[^>]+>/g, ''))) keys.add(k); }
    root.querySelectorAll('[title],[aria-label],[alt],[placeholder]').forEach(e => ATTRS.forEach(a => { const v = e.getAttribute(a); if (v && hasWords(v)) keys.add(norm(v)); }));
    keys.add(norm(document.title));
    return [...keys];
  }
  window.I18N_UNITS = {collect};

  let lang = 'en', dict = null, pats = [];
  try { lang = localStorage.getItem('atlas-lang') || ((navigator.language || '').toLowerCase().startsWith('ko') ? 'ko' : 'en'); } catch { }
  const q = new URLSearchParams(location.search).get('lang'); if (q === 'ko' || q === 'en') lang = q;
  const orig = new WeakMap(), applied = new WeakMap(), origAttr = new WeakMap();
  const touched = new Set();
  function tr(key) {
    if (!dict) return null;
    const k = norm(key);
    if (Object.prototype.hasOwnProperty.call(dict, k)) return dict[k];
    for (const [re, rep] of pats) { const m = k.match(re); if (m) return rep.replace(/\$(\d)/g, (_, i) => part(m[+i] ?? '', 0)); }
    return null;
  }
  // a captured piece: exact entry, a pattern, or a '; ' / ', ' separated list of such pieces; otherwise unchanged
  function part(v, depth) {
    if (!v || depth > 2) return v;
    if (Object.prototype.hasOwnProperty.call(dict, v)) return dict[v];
    for (const [re, rep] of pats) { if (re.source === '^([^:<>]{3,80}): (.+)$') continue; const m = v.match(re); if (m) return rep.replace(/\$(\d)/g, (_, i) => part(m[+i] ?? '', depth + 1)); }
    for (const sep of ['; ', ', ']) if (v.includes(sep)) return v.split(sep).map(x => part(x, depth + 1)).join(sep);
    return v;
  }
  function t(s) { if (lang !== 'ko' || !dict || s == null) return s; const r = tr(String(s)); return r == null ? s : r; }
  function applyEl(el) {
    if (applied.get(el) === el.innerHTML) return;
    const k = norm(el.innerHTML), r = tr(k);
    if (r == null) return;
    orig.set(el, el.innerHTML); el.innerHTML = r; applied.set(el, el.innerHTML); touched.add(el);
  }
  function applyNode(n) {
    if (applied.get(n) === n.nodeValue) return;
    const k = norm(n.nodeValue), r = tr(k);
    if (r == null) return;
    const lead = n.nodeValue.match(/^\s*/)[0], tail = n.nodeValue.match(/\s*$/)[0];
    orig.set(n, n.nodeValue); n.nodeValue = lead + r + tail; applied.set(n, n.nodeValue); touched.add(n);
  }
  function applyAttrs(root) {
    const list = root.querySelectorAll ? [root, ...root.querySelectorAll('[title],[aria-label],[alt],[placeholder]')] : [];
    for (const e of list) for (const a of ATTRS) { if (!e.getAttribute) continue; const v = e.getAttribute(a); if (!v) continue; const r = tr(v); if (r == null) continue; const o = origAttr.get(e) || {}; o[a] = v; origAttr.set(e, o); e.setAttribute(a, r); touched.add(e); }
  }
  function apply(root) {
    if (lang !== 'ko' || !dict) return;
    observer.disconnect();
    try { for (const x of units(root)) x.el ? applyEl(x.el) : applyNode(x.node); if (root.nodeType === 1) applyAttrs(root); }
    finally { observe(); }
  }
  function restore() {
    observer.disconnect();
    for (const x of touched) {
      if (x.nodeType === 3) { if (orig.has(x) && applied.get(x) === x.nodeValue) x.nodeValue = orig.get(x); }
      else { if (orig.has(x) && applied.get(x) === x.innerHTML) x.innerHTML = orig.get(x); const o = origAttr.get(x); if (o) for (const a in o) x.setAttribute(a, o[a]); }
    }
    touched.clear(); observe();
  }
  const observer = new MutationObserver(muts => {
    if (lang !== 'ko' || !dict) return;
    const roots = new Set();
    for (const m of muts) { if (m.type === 'characterData') roots.add(m.target.parentElement); else if (m.type === 'attributes') roots.add(m.target); else { roots.add(m.target); } }
    for (const r of roots) if (r && r.isConnected) apply(r);
  });
  const observe = () => observer.observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS});

  // canvas labels (3D view, timelines, maps) go through the same dictionary
  const P = CanvasRenderingContext2D.prototype, fill = P.fillText, measure = P.measureText, stroke = P.strokeText;
  P.fillText = function (s, ...a) { return fill.call(this, t(s), ...a); };
  P.strokeText = function (s, ...a) { return stroke.call(this, t(s), ...a); };
  P.measureText = function (s) { return measure.call(this, t(s)); };

  function setButton() {
    const b = document.getElementById('lang-toggle'); if (!b) return;
    b.textContent = lang === 'ko' ? 'English' : '한국어'; b.setAttribute('lang', lang === 'ko' ? 'en' : 'ko');
    b.setAttribute('aria-label', lang === 'ko' ? 'Switch to English' : '한국어로 보기');
  }
  async function load() {
    if (dict) return;
    const r = await fetch('i18n-ko.json'); const j = await r.json();
    dict = j.units; pats = (j.patterns || []).map(([s, rep]) => [new RegExp('^' + s + '$'), rep]);
  }
  function redraw() { window.dispatchEvent(new Event('resize')); if (window.LoomingLab && window.LoomingLab.redraw) window.LoomingLab.redraw(); }
  async function set(l) {
    lang = l; try { localStorage.setItem('atlas-lang', l); } catch { }
    document.documentElement.lang = l;
    if (l === 'ko') { await load(); apply(document.body); document.title = t(document.title); } else { restore(); document.title = document.title && orig.get(document) || document.title; }
    setButton(); redraw();
  }
  document.addEventListener('DOMContentLoaded', async () => {
    const nav = document.querySelector('header nav');
    if (nav) { const b = document.createElement('button'); b.id = 'lang-toggle'; b.className = 'lang-toggle'; b.type = 'button'; b.dataset.i18n = 'off'; nav.after(b); b.addEventListener('click', () => set(lang === 'ko' ? 'en' : 'ko')); }
    orig.set(document, document.title);
    setButton(); observe();
    if (lang === 'ko') { try { await set('ko'); } catch { lang = 'en'; setButton(); } }
  });
  window.I18N = {t, get lang() { return lang; }, set};
})();
