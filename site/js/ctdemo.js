// The home page's live look at the sample CT: 46 real slices with the open research model's
// outlines over them. Names appear only here, on the sample. The same sample opens full size in
// the open viewer (open.html?sample=1). Every slice change is announced on window as
// `raidiology:slice` so the 3D skeleton can move its scan plane.
import { prefersReducedMotion } from './motion.js';

const NS = 'http://www.w3.org/2000/svg';
const PLAY_MS = 6000;

function make(tag, cls, attrs) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  return e;
}

function svgEl(tag, attrs) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  return e;
}

// A 24 x 24 icon drawn in currentColor; `line` icons are strokes, the rest are fills.
function icon(cls, shapes) {
  const s = svgEl('svg', { class: `ctdemo__i ${cls}`, viewBox: '0 0 24 24', 'aria-hidden': 'true', focusable: 'false' });
  for (const [tag, attrs] of shapes) s.append(svgEl(tag, attrs));
  return s;
}

export function mountCtDemo(box, opts = {}) {
  const ac = new AbortController();
  const on = (t, type, fn, o) => t.addEventListener(type, fn, { signal: ac.signal, ...o });
  const src = new URL(box.dataset.src || opts.src || 'sample/demo/demo.json', document.baseURI);
  let demo = null;
  let index = 0;
  let activeId = null;       // the outline named in the caption
  let pinned = false;        // set by a tap or click, so leaving the picture keeps it
  let raf = 0;
  let playing = false;
  let auto = true;
  let started = false;
  let io = null;
  let dead = false;
  const loaded = new Set();

  box.classList.add('ctdemo', 'is-loading');
  box.setAttribute('aria-busy', 'true');
  const phSrc = box.querySelector('.demo-ph img');
  box.replaceChildren();

  // The picture, with two quiet pills over it: the slice count (top right) and the named part (bottom left).
  const lightbox = make('div', 'ctdemo__lightbox');
  const img = make('img', 'ctdemo__img', { alt: 'A slice from the sample CT', draggable: 'false' });
  const svg = svgEl('svg', { class: 'ctdemo__svg', 'aria-hidden': 'true' });
  const count = make('p', 'ctdemo__count', { role: 'img' });
  const chip = make('p', 'ctdemo__cap', { 'aria-live': 'polite' });
  // The placeholder frame from the HTML stays under the live picture until it paints, so nothing shifts and no text shows.
  const ph = phSrc ? phSrc.cloneNode() : null;
  if (ph) { ph.classList.add('ctdemo__ph'); ph.alt = ''; ph.setAttribute('aria-hidden', 'true'); }
  lightbox.append(...(ph ? [ph] : []), img, svg, count, chip);

  // One player row: play or pause, then the slider between its step arrows (the arrows hide on a narrow card).
  const bar = make('div', 'ctdemo__bar');
  const playBtn = make('button', 'ctdemo__play', { type: 'button', 'aria-pressed': 'false' });
  playBtn.append(
    icon('ctdemo__i--play', [['path', { d: 'M8 5.14v13.72a1 1 0 0 0 1.52.85l11.04-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14z' }]]),
    icon('ctdemo__i--pause', [['rect', { x: '6', y: '5', width: '4.5', height: '14', rx: '1.25' }], ['rect', { x: '13.5', y: '5', width: '4.5', height: '14', rx: '1.25' }]]),
  );
  const setPlayUi = () => {
    playBtn.setAttribute('aria-pressed', String(playing));
    playBtn.setAttribute('aria-label', playing ? 'Pause' : 'Play the slices');
  };
  const prev = make('button', 'ctdemo__step', { type: 'button', 'aria-label': 'Previous slice' });
  prev.append(icon('ctdemo__i--line', [['path', { d: 'M14.5 6.5 9 12l5.5 5.5' }]]));
  const next = make('button', 'ctdemo__step', { type: 'button', 'aria-label': 'Next slice' });
  next.append(icon('ctdemo__i--line', [['path', { d: 'M9.5 6.5 15 12l-5.5 5.5' }]]));
  const range = make('input', 'ctdemo__range', { type: 'range', min: '0', max: '0', step: '1', value: '0', 'aria-label': 'Slice' });
  bar.append(playBtn, prev, range, next);

  // The way into the viewer: a modest pill as wide as its words, with a shorter label on the narrow docked card.
  const link = make('a', 'ctdemo__link', { href: 'open.html?sample=1' });
  const linkLong = make('span', 'ctdemo__link-long');
  linkLong.textContent = 'Open in the viewer';
  const linkShort = make('span', 'ctdemo__link-short');
  linkShort.textContent = 'Open the viewer';
  link.append(linkLong, linkShort, icon('ctdemo__i--line ctdemo__i--go', [['path', { d: 'M5 12h13M13 7l5 5-5 5' }]]));
  // Two sentences that each wrap as a whole, so the licence never breaks across lines.
  const credit = make('p', 'ctdemo__credit');
  for (const t of ['Sample CT from TotalSegmentator (CC BY 4.0).', 'Outlines drawn by our CT organ outliner, a research model.']) {
    const s = make('span');
    s.textContent = t;
    credit.append(s, ' ');
  }
  const hint = make('p', 'ctdemo__hint');
  hint.textContent = 'Play the slices, step with the arrows, or drag the slider.';
  box.append(lightbox, bar, hint, link, credit);
  box.tabIndex = 0;
  box.setAttribute('role', 'group');
  box.setAttribute('aria-label', 'Sample CT scan. Use the arrow keys to move through the slices.');

  function failed() {
    box.classList.remove('is-loading');
    box.classList.add('is-failed');
    box.removeAttribute('aria-busy');
    credit.remove(); // the full viewer is still one tap away
  }
  on(img, 'load', () => {
    box.classList.remove('is-loading');
    box.removeAttribute('aria-busy');
    if (ph) ph.remove();
  }, { once: true });
  on(img, 'error', failed, { once: true });

  const frameUrl = (i) => new URL(demo.frames[i], src).href;
  const mid = () => Math.floor((demo.count - 1) / 2);

  function drawOutlines() {
    svg.replaceChildren();
    const sl = demo.slices[index];
    const byId = new Map();
    for (const p of sl.paths) byId.set(p.s, (byId.get(p.s) || '') + p.d);
    const items = [];
    for (const [id, d] of byId) {
      const meta = demo.byId.get(id);
      const path = svgEl('path', { d, 'fill-rule': 'evenodd', stroke: meta.color, 'data-id': id });
      path.setAttribute('class', 'ctdemo__outline');
      items.push(path);
      svg.append(path);
    }
    // Biggest first underneath, so the smallest outline wins where two overlap.
    const area = new Map();
    for (const p of items) { const b = p.getBBox(); area.set(p, b.width * b.height); }
    items.sort((a, b) => area.get(b) - area.get(a)).forEach((p) => svg.append(p));
    for (const p of items) {
      on(p, 'pointerenter', (e) => { if (e.pointerType === 'mouse' && !pinned) setActive(Number(p.dataset.id)); });
      on(p, 'click', (e) => { e.stopPropagation(); if (moved) return; pinned = true; setActive(Number(p.dataset.id)); });
    }
    if (activeId !== null && !byId.has(activeId)) { activeId = null; pinned = false; }
    paintActive();
  }

  function paintActive() {
    for (const p of svg.children) p.classList.toggle('is-active', Number(p.dataset.id) === activeId);
    const el = [...svg.children].find((p) => Number(p.dataset.id) === activeId);
    if (!el) { chip.textContent = ''; return; }
    const meta = demo.byId.get(activeId);
    chip.style.setProperty('--dot', meta.color);
    chip.textContent = meta.name.charAt(0).toUpperCase() + meta.name.slice(1);
  }

  function setActive(id) {
    activeId = id;
    paintActive();
  }

  function clear() {
    pinned = false;
    activeId = null;
    paintActive();
  }

  function show(i, fromUser) {
    i = Math.max(0, Math.min(demo.count - 1, i));
    if (fromUser) stopPlay();
    if (i === index && img.getAttribute('src')) return;
    index = i;
    img.src = frameUrl(i);
    range.value = String(i);
    range.style.setProperty('--p', String(demo.count > 1 ? i / (demo.count - 1) : 0));
    const said = `Slice ${i + 1} of ${demo.count}`;
    count.textContent = `${i + 1} / ${demo.count}`;
    count.setAttribute('aria-label', said);
    range.setAttribute('aria-valuetext', said);
    drawOutlines();
    window.dispatchEvent(new CustomEvent('raidiology:slice', {
      detail: { index: i, count: demo.count, level: demo.slices[i].level || null },
    }));
  }

  function restingOutline() {
    // One outline named on the middle slice: the liver if it is there, else the largest.
    const ps = [...svg.children];
    const liver = ps.find((p) => demo.byId.get(Number(p.dataset.id)).name === 'liver');
    let pick = liver;
    if (!pick) {
      let best = 0;
      for (const p of ps) { const b = p.getBBox(); if (b.width * b.height > best) { best = b.width * b.height; pick = p; } }
    }
    if (pick) setActive(Number(pick.dataset.id));
  }

  function stopPlay() {
    if (!playing) return;
    playing = false;
    cancelAnimationFrame(raf);
    setPlayUi();
  }

  function play() {
    // Middle, up to the first slice, down to the last, back to the middle: about 6 s once.
    const m = mid();
    const n = demo.count - 1;
    const legs = [[m, 0], [0, n], [n, m]];
    const total = legs.reduce((s, [a, b]) => s + Math.abs(b - a), 0);
    playing = true;
    setPlayUi();
    const t0 = performance.now();
    const tick = (now) => {
      if (!playing) return;
      const t = Math.min(1, (now - t0) / PLAY_MS);
      let at = t * total;
      let pos = m;
      for (const [a, b] of legs) {
        const len = Math.abs(b - a);
        if (at <= len) { pos = a + Math.sign(b - a) * at; break; }
        at -= len;
        pos = b;
      }
      const i = Math.round(pos);
      if (loaded.has(i) || i === index) show(i, false);
      if (t < 1) { raf = requestAnimationFrame(tick); return; }
      stopPlay();
      show(m, false);
      restingOutline();
    };
    raf = requestAnimationFrame(tick);
  }

  function loadAll() {
    const order = [...Array(demo.count).keys()].sort((a, b) => Math.abs(a - mid()) - Math.abs(b - mid()));
    let pending = order.length;
    let go = prefersReducedMotion() ? () => {} : play;
    const done = () => { if (--pending === 0 && !dead) { const f = go; go = () => {}; if (auto) f(); } };
    for (const i of order) {
      const im = new Image();
      im.onload = im.onerror = () => { loaded.add(i); done(); };
      im.src = frameUrl(i);
    }
  }

  // Scrubbing by dragging sideways on the picture; vertical swipes belong to the page.
  let drag = null;
  let moved = false;
  on(lightbox, 'pointerdown', (e) => {
    if (e.button > 0) return;
    stopPlay();
    drag = { x: e.clientX, i: index, id: e.pointerId };
    moved = false;
  });
  on(lightbox, 'pointermove', (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.x;
    if (!moved && Math.abs(dx) < 6) return;
    if (!moved) { moved = true; try { lightbox.setPointerCapture(e.pointerId); } catch { /* gone */ } }
    const w = lightbox.clientWidth || 1;
    show(drag.i + Math.round((dx / w) * demo.count), true);
  });
  const endDrag = () => { drag = null; setTimeout(() => { moved = false; }, 0); };
  on(lightbox, 'pointerup', endDrag);
  on(lightbox, 'pointercancel', endDrag);
  on(lightbox, 'click', () => { if (!moved) clear(); });
  on(lightbox, 'pointerleave', (e) => { if (e.pointerType === 'mouse' && !pinned && !drag) clear(); });
  // Any touch, drag, key or click on the card ends autoplay for good; the play button starts it again on request.
  const stopAuto = (e) => { if (!playBtn.contains(e.target)) { auto = false; stopPlay(); } };
  on(box, 'touchstart', stopAuto, { passive: true });
  on(box, 'pointerdown', stopAuto);
  on(box, 'click', stopAuto);
  on(box, 'keydown', stopAuto);
  on(playBtn, 'click', () => {
    if (playing) { auto = false; stopPlay(); } else if (demo && loaded.size) play();
  });
  setPlayUi();

  on(range, 'input', () => show(Number(range.value), true));
  on(prev, 'click', () => show(index - 1, true));
  on(next, 'click', () => show(index + 1, true));
  on(box, 'keydown', (e) => {
    if (e.target === range) return;
    const k = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
    if (k) { e.preventDefault(); show(index + k, true); }
    else if (e.key === 'Home') { e.preventDefault(); show(0, true); }
    else if (e.key === 'End') { e.preventDefault(); show(demo.count - 1, true); }
  });

  function begin() {
    if (started || dead) return;
    started = true;
    loadAll();
  }

  fetch(src).then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status))))).then((d) => {
    if (dead) return;
    demo = d;
    demo.byId = new Map(d.structures.map((s) => [s.id, s]));
    lightbox.style.aspectRatio = '1 / 1';
    img.width = d.size[0];
    img.height = d.size[1];
    svg.setAttribute('viewBox', `0 0 ${d.size[0]} ${d.size[1]}`);
    range.max = String(d.count - 1);
    index = -1;
    show(mid(), false);
    if (prefersReducedMotion()) restingOutline();
    if ('IntersectionObserver' in window) {
      // The sweep starts only after the card has been in view for 3 s, so it never moves while the visitor is still reading.
      let wait = 0;
      io = new IntersectionObserver((entries) => {
        const seen = entries.some((en) => en.isIntersecting);
        clearTimeout(wait);
        if (seen) wait = setTimeout(() => { io.disconnect(); if (auto && !dead) begin(); }, 3000);
      }, { threshold: 0.4 });
      io.observe(box);
    } else {
      begin();
    }
  }).catch(failed);

  return {
    dispose() {
      dead = true;
      stopPlay();
      if (io) io.disconnect();
      ac.abort();
      box.replaceChildren();
    },
  };
}
