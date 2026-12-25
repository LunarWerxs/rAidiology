// Drives site/js/open/viewer.js on made-up scans with a stand-in page: side labels and shape in the three
// planes, unreadable slices, unmatched findings, stopped openings, unreadable folders, many-frame files
// and the picker buttons. Run: node tools/viewer_check.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';

// The 3D view needs a graphics library and the donation offer talks to a server: neither is checked here.
const STUBS = {
  './viewer3d.js': 'export const createLocal3DViewer = () => ({ start() {}, stop() {}, resize() {} });',
  './donate.js': 'export const scanOpened = () => {};',
};
import { zipStore } from '../site/js/open/zipwrite.js';
registerHooks({
  resolve(spec, context, next) {
    if (STUBS[spec]) return { url: `data:text/javascript,${encodeURIComponent(STUBS[spec])}`, shortCircuit: true };
    return next(spec, context);
  },
});

// ---- A stand-in page -------------------------------------------------------------------------
const html = fs.readFileSync(new URL('../site/open.html', import.meta.url), 'utf8');
function ctx2d(canvas) {
  const log = canvas.log;
  return {
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: (img) => { canvas.image = img; },
    drawImage: (src, x, y, w, h) => log.push({ op: 'image', src, x, y, w, h }),
    fillRect: () => log.push({ op: 'fill' }),
    stroke: () => log.push({ op: 'stroke' }),
    measureText: () => ({ width: 1 }),
    save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {}, arc() {}, fillText() {},
  };
}
function element(tag = 'div') {
  const e = {
    tagName: tag.toUpperCase(), hidden: false, textContent: '', className: '', value: '', children: [], dataset: {}, listeners: {}, log: [], attrs: {},
    style: { setProperty() {} },
    classList: {
      names: new Set(),
      add(n) { this.names.add(n); }, remove(n) { this.names.delete(n); }, contains(n) { return this.names.has(n); },
      toggle(n, on) { this.names[on ? 'add' : 'delete'](n); },
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    removeAttribute(k) { delete this.attrs[k]; },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    removeEventListener() {},
    append(...kids) { this.children.push(...kids); },
    replaceChildren(...kids) { this.children = kids; this.textContent = ''; },
    remove() {},
    querySelector() { return this.sub || null; },
    querySelectorAll() { return []; },
    closest() { return { querySelector: () => element() }; },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 400 }),
    getContext() { return ctx2d(this); },
    scrollIntoView() {}, click() {}, setPointerCapture() {},
  };
  return e;
}
const byId = new Map();
for (const m of html.matchAll(/<([a-z0-9]+)\b[^>]*?\bid="([^"]+)"[^>]*>/g)) {
  const e = element(m[1]);
  e.hidden = /\shidden[\s>]/.test(m[0]);
  byId.set(m[2], e);
}
globalThis.document = {
  title: 'check',
  getElementById: (id) => byId.get(id) || null,
  createElement: element,
  createTextNode: (t) => ({ textContent: t }),
  querySelector: () => element('span'),
  querySelectorAll: () => [],
  addEventListener() {}, removeEventListener() {},
  documentElement: element('html'),
};
const onWindow = {};
globalThis.window = {
  location: { search: '', origin: 'http://localhost', pathname: '/open.html', hash: '', href: 'http://localhost/open.html' },
  scrollTo() {},
  matchMedia: () => ({ matches: false }),
  history: { replaceState() {} },
  devicePixelRatio: 1,
  DecompressionStream: globalThis.DecompressionStream,
  addEventListener(type, fn) { (onWindow[type] ||= []).push(fn); }, removeEventListener() {},
};
globalThis.HTMLInputElement = class {};
globalThis.OffscreenCanvas = class { constructor(w, h) { this.width = w; this.height = h; this.log = []; } getContext() { return ctx2d(this); } };
globalThis.fetch = async () => { throw new Error('this check uses no network'); };

const $ = (id) => byId.get(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fire = (id, type, ev = {}) => { for (const fn of $(id).listeners[type] || []) fn({ target: $(id), stopPropagation() {}, preventDefault() {}, ...ev }); };

// ---- Made-up scans ---------------------------------------------------------------------------
const LONG = new Set(['OB', 'OW', 'SQ', 'UN']);
const text = (s) => new TextEncoder().encode(s.length % 2 ? `${s} ` : s);
const words = (list) => new Uint8Array(Uint16Array.from(list).buffer);
function el(group, elem, vr, value) {
  const head = LONG.has(vr) ? 12 : 8;
  const out = new Uint8Array(head + value.length);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, group, true); dv.setUint16(2, elem, true);
  out.set([vr.charCodeAt(0), vr.charCodeAt(1)], 4);
  if (LONG.has(vr)) dv.setUint32(8, value.length, true); else dv.setUint16(6, value.length, true);
  out.set(value, head);
  return out;
}
function dicom({ series = '1.2.3', n, cols = 12, rows = 10, spacing = [2, 1], orientation, position, pixels, frames, cut = false }) {
  const parts = [new Uint8Array(128), text('DICM'), el(0x0002, 0x0010, 'UI', text('1.2.840.10008.1.2.1')),
    el(0x0008, 0x0018, 'UI', text(`${series}.${n}`)), el(0x0008, 0x0060, 'CS', text('MR')), el(0x0020, 0x000e, 'UI', text(series)),
    el(0x0020, 0x0013, 'IS', text(String(n)))];
  if (position) parts.push(el(0x0020, 0x0032, 'DS', text(position.join('\\'))));
  if (orientation) parts.push(el(0x0020, 0x0037, 'DS', text(orientation.join('\\'))));
  if (frames) parts.push(el(0x0028, 0x0008, 'IS', text(String(frames))));
  parts.push(el(0x0028, 0x0010, 'US', words([rows])), el(0x0028, 0x0011, 'US', words([cols])),
    el(0x0028, 0x0030, 'DS', text(spacing.join('\\'))), el(0x0028, 0x0100, 'US', words([16])),
    el(0x0028, 0x1050, 'DS', text('500')), el(0x0028, 0x1051, 'DS', text('1000')),
    el(0x7fe0, 0x0010, 'OW', words(pixels || new Array(cols * rows * (frames || 1)).fill(100))));
  const bytes = new Uint8Array(Buffer.concat(parts.map((p) => Buffer.from(p))));
  return cut ? bytes.subarray(0, bytes.length - cols * rows) : bytes;
}
const entry = (name, bytes) => ({ path: name, file: new File([bytes], name) });

// A block with one bright voxel at the patient's left, front and head, cut three ways. `R` and `C` are the
// scan's own tags, `step` where each next slice sits once sorted, and `at` the marked column, row and slice.
const W = 12;
const H = 10;
const D = 9;
const SOURCES = {
  'axial, feet to head': { R: [1, 0, 0], C: [0, 1, 0], step: [0, 0, 4], at: [W - 1, 0, D - 1], mm: [12, 20, 36], name: 'axial' },
  'axial, head to feet': { R: [-1, 0, 0], C: [0, 1, 0], step: [0, 0, -4], at: [0, 0, 0], mm: [12, 20, 36], name: 'axial' },
  sagittal: { R: [0, 1, 0], C: [0, 0, -1], step: [-4, 0, 0], at: [0, 0, 0], mm: [36, 12, 20], name: 'sagittal' },
  coronal: { R: [1, 0, 0], C: [0, 0, -1], step: [0, 4, 0], at: [W - 1, 0, 0], mm: [12, 36, 20], name: 'coronal' },
};
function block({ R, C, step, at }, series, { positions = true, orientation = true } = {}) {
  return Array.from({ length: D }, (_, k) => {
    const pixels = new Array(W * H).fill(100);
    if (k === at[2]) pixels[at[1] * W + at[0]] = 1000;
    const n = positions ? D - k : k + 1;                     // file order says nothing when positions do
    return entry(`s${k}`, dicom({ series, n, pixels, orientation: orientation ? [...R, ...C] : null, position: positions ? step.map((v) => v * k) : null }));
  });
}

const viewer = await import('../site/js/open/viewer.js');
const { attach, fingerprint } = await import('../site/js/open/findings.js');
const collect = await import('../site/js/open/collect.js');

async function open(entries, reading = null) {
  await viewer.openFiles(entries, null, reading);
  await sleep(30);
}
async function showSlice(i) { $('slice').value = String(i); fire('slice', 'input'); await sleep(30); }
async function plane(name) { fire(`plane-${name}`, 'click'); await sleep(60); }
const label = (side) => ($(`edge-${side}`).hidden ? '' : $(`edge-${side}`).textContent);
const labels = () => ['top', 'bottom', 'left', 'right'].map(label);
const drawn = () => $('canvas').log.filter((c) => c.op === 'image').at(-1);
/** Where the bright voxel landed, as fractions across and down the drawn picture, and the picture's shape. */
function marker() {
  const d = drawn();
  const { width, height, data } = d.src.image;
  let at = -1;
  for (let i = 0; i < width * height; i++) if (data[i * 4] === 255) at = i;
  return { at: at < 0 ? null : [(at % width) < width / 2 ? 'left' : 'right', Math.floor(at / width) < height / 2 ? 'top' : 'bottom'], shape: d.w / d.h };
}
const close = (a, b) => assert.ok(Math.abs(a - b) < 0.01, `shape ${a.toFixed(3)}, want ${b.toFixed(3)}`);

let failed = 0;
async function check(name, fn) {
  try { await fn(); console.log(`ok   ${name}`); }
  catch (e) { failed++; console.log(`FAIL ${name} - ${String(e.message).split('\n').join(' ').slice(0, 200)}`); }
}

const pressed = () => ['axial', 'sagittal', 'coronal'].filter((p) => $(`plane-${p}`).attrs['aria-pressed'] === 'true');
/** Step to the slice of this view that holds the bright voxel, and say where it is on screen. */
async function find() {
  for (let i = 0; i <= Number($('slice').max); i++) {
    await showSlice(i);
    if (marker().at) return marker();
  }
  return marker();
}

// Spacing is 2 mm between rows and 1 mm between columns, 4 mm between slices. `mm` is the block's size
// left to right, front to back and head to feet.
let number = 0;
for (const [kind, source] of Object.entries(SOURCES)) {
  const [across, deep, tall] = source.mm;
  const views = {
    axial: { labels: ['Front', 'Back', 'Right', 'Left'], at: ['right', 'top'], shape: across / deep },
    sagittal: { labels: ['Head', 'Feet', 'Front', 'Back'], at: ['left', 'top'], shape: deep / tall },
    coronal: { labels: ['Head', 'Feet', 'Right', 'Left'], at: ['right', 'top'], shape: across / tall },
  };
  // The scan's own pictures are shown as they are stored, mirrored or not.
  if (kind === 'axial, head to feet') views.axial = { labels: ['Front', 'Back', 'Left', 'Right'], at: ['left', 'top'] };
  views[source.name].shape = W / H;
  await check(`${kind}: opens named for what it is`, async () => {
    await open(block(source, `1.${++number}`));
    assert.deepEqual(pressed(), [source.name]);
  });
  for (const [name, want] of Object.entries(views)) {
    await check(`${kind}: the ${name} view is labelled, upright and in shape`, async () => {
      await plane(name);
      assert.deepEqual(pressed(), [name]);
      const got = await find();
      assert.deepEqual(labels(), want.labels);
      assert.deepEqual(got.at, want.at);
      if (want.shape) close(got.shape, want.shape);
    });
  }
}

const unnamed = (why) => {
  assert.equal($('plane-axial').textContent, 'Slices');
  assert.deepEqual([$('plane-sagittal').hidden, $('plane-coronal').hidden, $('plane-3d').hidden], [true, true, false]);
  assert.match($('pic-note').textContent, why);
};
await check('a slanted scan is not given a name', async () => {
  await open(block({ ...SOURCES['axial, feet to head'], C: [0, 0.707, -0.707] }, '2.0'));
  unnamed(/slant/);
});
await check('no orientation tags: no name and no side labels', async () => {
  await open(block(SOURCES['axial, feet to head'], '2.2', { orientation: false }));
  unnamed(/which way/);
  assert.deepEqual(labels(), ['', '', '', '']);
});
await check('a named scan has all its buttons back', async () => {
  await open(block(SOURCES['axial, feet to head'], '2.4'));
  assert.equal($('plane-axial').textContent, 'Axial');
  assert.deepEqual([$('plane-sagittal').hidden, $('plane-coronal').hidden], [false, false]);
});
await check('no position tags: a side view is refused, not guessed', async () => {
  await open(block(SOURCES['axial, feet to head'], '2.1', { positions: false }));
  await plane('sagittal');
  assert.match($('pic-note').textContent, /where each slice sits/);
  assert.deepEqual(pressed(), ['axial']);
});
await check('the 3D view carries no side labels', async () => {
  await open(block(SOURCES['axial, feet to head'], '2.3'));
  await plane('3d');
  assert.deepEqual(labels(), ['', '', '', '']);
  assert.match($('pic-note').textContent, /none is open/);
});

const cutScan = () => Array.from({ length: 24 }, (_, k) => entry(`c${k}`, dicom({ series: '3.1', n: k + 1, position: [0, 0, k], orientation: [1, 0, 0, 0, 1, 0], cut: k === 11 })));
await check('a side view that cannot be built says why', async () => {
  await open(cutScan());
  await plane('sagittal');
  assert.match($('pic-note').textContent, /slice 12/i);
  assert.equal($('plane-axial').attrs['aria-pressed'], 'true');
});

await check('a cut slice shows no other slice and no outlines', async () => {
  const path = Buffer.from([4, 4, 8, 0, 0, 8]).toString('base64');
  const reading = { raidiology_findings: 1, scan: { series_fingerprint: await fingerprint('3.1') },
    outlines: { structures: ['liver'], slices: [{ image_index: 11, paths: [[0, path]] }] } };
  await open(cutScan(), Promise.resolve(new File([JSON.stringify(reading)], 'x.raidiology.json')));
  $('canvas').log.length = 0;
  await showSlice(11);
  assert.equal($('hud').textContent, '12 of 24');
  assert.equal($('canvas').log.filter((c) => c.op === 'image' || c.op === 'stroke').length, 0, 'something was painted');
  assert.equal($('no-picture').hidden, false);
  assert.ok($('problems-list').children.some((li) => li.children[0].textContent === 'c11'), 'not listed under what didn\'t open');
  await showSlice(10);
  assert.equal($('no-picture').hidden, true);
});

await check('a finding about a picture that is not open is left out and counted', async () => {
  const series = [{ info: { seriesUid: '9' }, slices: [{ info: { sopUid: '9.1' } }, { info: { sopUid: '9.2' } }] }];
  const got = await attach({ scan: { series_fingerprint: await fingerprint('9') }, findings: [{ image_fingerprint: 'nothere' }, { image_index: 5 }, { image_index: 1 }] }, series);
  assert.deepEqual([...got.heatmaps.keys()], [1]);
  assert.equal(got.unmatched, 2);
});
await check('the person is told how many findings were left out', async () => {
  await open([entry('a', dicom({ series: '3.2', n: 1 }))]);
  await viewer.openReading(new File([JSON.stringify({ raidiology_findings: 1, scan: { series_fingerprint: await fingerprint('3.2') }, findings: [{ image_fingerprint: 'nothere', label: 'x' }] })], 'x.raidiology.json'));
  assert.ok($('problems-list').children.some((li) => /1 finding/.test(li.children[1].textContent)));
});

await check('a stopped scan does not replace the one opened after it', async () => {
  const slow = entry('slow', dicom({ series: '4.1', n: 1, cols: 30 }));
  const slice = slow.file.slice.bind(slow.file);
  slow.file.slice = (...a) => ({ arrayBuffer: async () => { await sleep(200); return slice(...a).arrayBuffer(); } });
  const first = viewer.openFiles([slow], null);
  await sleep(20);
  fire('cancel', 'click');
  await open([entry('b', dicom({ series: '4.2', n: 1, cols: 12 }))]);
  await first;
  await sleep(30);
  assert.equal($('series-cards').children.length, 1);
  assert.match($('series-cards').children[0].children[2].textContent, /12 by 10/);
});

await check('a file of many pictures can be stepped through, each with its own pixels', async () => {
  const pixels = Array.from({ length: 24 }, (_, k) => new Array(120).fill(k * 40)).flat();
  let reads = 0;
  const clip = entry('m', dicom({ series: '5.1', n: 1, frames: 24, pixels }));
  for (const how of ['slice', 'arrayBuffer']) {
    const real = clip.file[how].bind(clip.file);
    clip.file[how] = (...a) => { reads += 1; return real(...a); };
  }
  await open([clip]);
  assert.match($('series-summary').textContent, /24 pictures/);
  assert.equal($('pic-note').hidden, true);
  assert.equal($('hud').textContent, '12 of 24');
  const seen = [];
  for (const k of [0, 5, 23]) {
    await showSlice(k);
    assert.equal($('hud').textContent, `${k + 1} of 24`);
    seen.push(drawn().src.image.data[0]);
  }
  // The window runs from 0 to 1000, so frame 5 (stored as 200) is a fifth of the way from black to white.
  assert.deepEqual(seen, [0, 51, 235]);
  assert.ok(reads <= 4, `the file was read ${reads} times`);
});
await check('a file cut short says which of its pictures will not open', async () => {
  // Two pictures' worth of pixels where the header promises three.
  const short = dicom({ series: '5.2', n: 1, frames: 3, pixels: new Array(240).fill(9) });
  await open([entry('s', short)]);
  await showSlice(2);
  assert.equal($('no-picture').hidden, false);
});

// Folders the browser will not list, and files it will not hand over.
const okFile = new File(['x'], 'good');
const refuse = () => Promise.reject(new Error('refused'));
await check('a chosen folder keeps what it can read and names the rest', async () => {
  const fileHandle = (getFile) => ({ kind: 'file', getFile });
  const dir = (name, entries) => ({ kind: 'directory', name, entries });
  const bad = dir('bad', () => ({ [Symbol.asyncIterator]: () => ({ next: refuse }) }));
  const root = dir('cd', async function* () { yield ['good', fileHandle(async () => okFile)]; yield ['bad', bad]; yield ['locked', fileHandle(refuse)]; });
  const got = await collect.fromDirectoryHandle(root);
  assert.deepEqual(got.map((f) => f.path), ['cd/good']);
  const out = await collect.expand(got);
  assert.deepEqual(out.skipped.map((s) => s.path), ['cd/bad', 'cd/locked']);
});
await check('a dropped folder names the file the browser kept back', async () => {
  const leaf = (name, file) => ({ isFile: true, name, file });
  let read = false;
  const root = { isDirectory: true, name: 'cd', createReader: () => ({ readEntries: (ok) => { ok(read ? [] : [leaf('good', (ok2) => ok2(okFile)), leaf('locked', (_, no) => no(new Error('refused')))]); read = true; } }) };
  const got = await collect.fromDataTransfer({ items: [{ kind: 'file', webkitGetAsEntry: () => root }], files: [] });
  const out = await collect.expand(got);
  assert.deepEqual(out.skipped.map((s) => s.path), ['cd/locked']);
});

await check('the picker boxes are not buttons around buttons', async () => {
  for (const id of ['drop', 'reading-drop']) {
    const tag = html.match(new RegExp(`<div[^>]*id="${id}"[^>]*>`))[0];
    assert.doesNotMatch(tag, /role="button"|tabindex/);
    assert.equal(($(id).listeners.keydown || []).length, 0, `${id} still takes keys meant for its buttons`);
  }
});

// The browser empties a drop as soon as its handler gives up control, so a folder has to be taken first.
await check('a dropped folder opens although the browser empties the drop', async () => {
  const bytes = await dicom({ series: '6.1', n: 1, cols: 14 });
  let read = false;
  const leaf = { isFile: true, name: 'one', file: (ok) => ok(new File([bytes], 'one')) };
  const root = { isDirectory: true, name: 'disc', createReader: () => ({ readEntries: (ok) => { ok(read ? [] : [leaf]); read = true; } }) };
  let alive = true;
  const dataTransfer = {
    get items() { return alive ? [{ kind: 'file', webkitGetAsEntry: () => root }] : []; },
    get files() { return alive ? [new File([], 'disc')] : []; },
  };
  for (const fn of onWindow.drop) fn({ dataTransfer, preventDefault() {} });
  alive = false;
  await sleep(100);
  assert.match($('series-cards').children[0]?.children[2].textContent || '', /14 by 10/);
});

// The sample's download is slower than the visitor.
await check('a scan opened while the sample downloads is not replaced by it', async () => {
  const sample = zipStore([{ name: 'x', bytes: dicom({ series: '7.1', n: 1, cols: 16 }) }]);
  globalThis.fetch = async (url) => {
    if (!String(url).endsWith('.zip')) return new Response('', { status: 404 });
    await sleep(150);
    return new Response(sample);
  };
  await import('../site/js/open/sample.js');
  fire('pick-sample', 'click');
  await sleep(20);
  const bytes = dicom({ series: '7.2', n: 1, cols: 18 });
  for (const fn of onWindow.drop) fn({ dataTransfer: { items: [], files: [new File([bytes], 'mine')] }, preventDefault() {} });
  await sleep(400);
  assert.match($('series-cards').children[0].children[2].textContent, /18 by 10/);
  assert.equal($('viewer-credit').textContent, '');
  assert.equal($('sample-next').hidden, true);
  assert.equal(document.documentElement.classList.contains('is-sample') && !document.documentElement.classList.contains('sample-done'), false);
});

console.log(`viewer check: ${failed} FAILED`);
process.exit(failed ? 1 : 0);
