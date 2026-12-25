// Checks site/js/open/dicom.js on made-up files: stored bits, pixels too wide to show, colour tables,
// split JPEG pictures and colour RLE. Run: node tools/dicom_check.mjs
import assert from 'node:assert/strict';
import { readDataset, decodeFrame, describeFrames } from '../site/js/open/dicom.js';
import { judgeFiles, deidentifySeries, newUidMap } from '../site/js/open/deid.js';

let failed = 0;
async function check(name, fn) {
  try { await fn(); console.log(`ok   ${name}`); }
  catch (e) { failed++; console.log(`FAIL ${name} - ${String(e.message).split('\n').join(' ').slice(0, 160)}`); }
}

const LONG = new Set(['OB', 'OW', 'SQ', 'UN']);
const text = (s) => new TextEncoder().encode(s.length % 2 ? `${s}\0` : s);
const words = (list) => new Uint8Array(Uint16Array.from(list).buffer);
function el(group, element, vr, value) {
  const head = LONG.has(vr) ? 12 : 8;
  const out = new Uint8Array(head + value.length);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, group, true); dv.setUint16(2, element, true);
  out.set([vr.charCodeAt(0), vr.charCodeAt(1)], 4);
  if (LONG.has(vr)) dv.setUint32(8, value.length, true); else dv.setUint16(6, value.length, true);
  out.set(value, head);
  return out;
}
const join = (parts) => new Uint8Array(Buffer.concat(parts.map((p) => Buffer.from(p))));
function item(bytes) {
  const out = new Uint8Array(8 + bytes.length);
  const dv = new DataView(out.buffer);
  dv.setUint16(0, 0xfffe, true); dv.setUint16(2, 0xe000, true); dv.setUint32(4, bytes.length, true);
  out.set(bytes, 8);
  return out;
}
function encapsulated(fragments) {
  const head = el(0x7fe0, 0x0010, 'OB', new Uint8Array(0));
  new DataView(head.buffer).setUint32(8, 0xffffffff, true);
  return join([head, item(new Uint8Array(0)), ...fragments.map(item), Uint8Array.from([0xfe, 0xff, 0xdd, 0xe0, 0, 0, 0, 0])]);
}

function file({ ts = '1.2.840.10008.1.2.1', cols, rows = 1, bits = 16, stored = bits, high = stored - 1, signed = false,
  samples = 1, photometric = 'MONOCHROME2', planar, extra = [], pixels, fragments }) {
  const meta = el(0x0002, 0x0010, 'UI', text(ts));
  return join([new Uint8Array(128), new TextEncoder().encode('DICM'), meta,
    el(0x0028, 0x0002, 'US', words([samples])), el(0x0028, 0x0004, 'CS', text(photometric)),
    ...(planar === undefined ? [] : [el(0x0028, 0x0006, 'US', words([planar]))]),
    el(0x0028, 0x0010, 'US', words([rows])), el(0x0028, 0x0011, 'US', words([cols])),
    el(0x0028, 0x0100, 'US', words([bits])), el(0x0028, 0x0101, 'US', words([stored])),
    el(0x0028, 0x0102, 'US', words([high])), el(0x0028, 0x0103, 'US', words([signed ? 1 : 0])),
    ...extra,
    fragments ? encapsulated(fragments) : el(0x7fe0, 0x0010, 'OW', pixels)]);
}
const decode = (spec) => decodeFrame(readDataset(file(spec)), 0);
const grey = (f) => Array.from(f.raw || f.values);

await check('signed 12-bit with the spare bits not filled reads -1000', async () => {
  const f = await decode({ cols: 2, stored: 12, signed: true, pixels: words([-1000 & 0x0fff, 1000]) });
  assert.deepEqual(grey(f), [-1000, 1000]);
  assert.deepEqual([f.min, f.max], [-1000, 1000]);
});
await check('an overlay kept in a spare bit is left out', async () => {
  assert.deepEqual(grey(await decode({ cols: 2, stored: 12, pixels: words([1000 | 0x1000, 7]) })), [1000, 7]);
});
await check('stored bits at the top of the word are moved down', async () => {
  assert.deepEqual(grey(await decode({ cols: 2, stored: 12, high: 15, signed: true, pixels: words([(-1000 << 4) & 0xffff, 5 << 4]) })), [-1000, 5]);
});
await check('16 stored bits are the file\'s own numbers', async () => {
  assert.deepEqual(grey(await decode({ cols: 2, signed: true, pixels: words([-1000 & 0xffff, 3000]) })), [-1000, 3000]);
});
await check('32-bit pixels are refused by name', async () => {
  const f = await decode({ cols: 1, bits: 32, pixels: words([70000 & 0xffff, 70000 >> 16]) });
  assert.match(String(f.unsupported), /32-bit/);
});
await check('a colour table that starts at 100 is read from 100', async () => {
  const ramp = words([10, 20, 30]);
  const extra = [el(0x0028, 0x1101, 'US', words([3, 100, 16])), el(0x0028, 0x1201, 'OW', ramp), el(0x0028, 0x1202, 'OW', ramp), el(0x0028, 0x1203, 'OW', ramp)];
  const f = await decode({ cols: 4, photometric: 'PALETTE COLOR', extra, pixels: words([99, 100, 101, 102]) });
  assert.deepEqual([0, 1, 2, 3].map((i) => f.values[i * 3]), [10, 10, 20, 30]);
});
await check('a JPEG picture split into pieces is joined', async () => {
  let given = 0;
  globalThis.createImageBitmap = async (blob) => { given = blob.size; return { width: 1, height: 1, close() {} }; };
  globalThis.OffscreenCanvas = class { getContext() { return { drawImage() {}, getImageData: () => ({ data: Uint8ClampedArray.from([5, 5, 5, 255]) }) }; } };
  await decode({ ts: '1.2.840.10008.1.2.4.50', cols: 1, bits: 8, fragments: [new Uint8Array(6), new Uint8Array(4)] });
  assert.equal(given, 10);
});

// One run of a single value per segment: segments are the sample's bytes, most significant first.
function rle(segments, pixels) {
  const head = new Uint8Array(64);
  const dv = new DataView(head.buffer);
  dv.setUint32(0, segments.length, true);
  segments.forEach((_, i) => dv.setUint32(4 + i * 4, 64 + i * 2, true));
  return join([head, ...segments.map((v) => Uint8Array.from([257 - pixels, v]))]);
}
for (const planar of [0, 1]) {
  await check(`colour RLE reads 10/20/30 (planar configuration ${planar})`, async () => {
    const f = await decode({ ts: '1.2.840.10008.1.2.5', cols: 4, bits: 8, samples: 3, planar, photometric: 'RGB', fragments: [rle([10, 20, 30], 4)] });
    assert.deepEqual(Array.from(f.values), [10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30]);
  });
}
await check('16-bit greyscale RLE keeps the byte order', async () => {
  const f = await decode({ ts: '1.2.840.10008.1.2.5', cols: 2, fragments: [rle([0x01, 0x02], 2)] });
  assert.deepEqual(grey(f), [0x0102, 0x0102]);
});

// The donation copy is written from the decoded numbers, so it has to say where they now sit.
for (const [label, signed, stored, want] of [['unsigned', false, 12, [1000, 5]], ['signed', true, 12, [-1000, 5]], ['unsigned, low bits', false, 12, [1000, 5]]]) {
  await check(`the donation copy of a ${label} 12-bit picture keeps its numbers`, async () => {
    const high = label.endsWith('low bits') ? 11 : 15;
    const pixels = words(want.map((v) => ((v & 0x0fff) << (high - 11)) & 0xffff));
    const extra = [el(0x0008, 0x0016, 'UI', text('1.2.840.10008.5.1.4.1.1.2')), el(0x0020, 0x000e, 'UI', text('1.2.3'))];
    const source = file({ cols: 2, stored, high, signed, pixels, extra });
    const { series } = await judgeFiles([{ name: 'f', bytes: source }], { now: new Date(2026, 0, 1) });
    const out = (await deidentifySeries(series[0], { uidMap: newUidMap(), force: true })).images[0].bytes;
    assert.deepEqual(grey(await decodeFrame(readDataset(out), 0)), want);
  });
}

// Y 100, Cb 90, Cr 200 is R 201, G 62, B 33 by the DICOM formula.
const RGB = [201, 62, 33, 201, 62, 33];
const colour = (photometric, spec) => decode({ cols: 2, bits: 8, samples: 3, photometric, ...spec });
for (const [label, photometric, spec] of [
  ['YBR_FULL by pixel', 'YBR_FULL', { planar: 0, pixels: Uint8Array.from([100, 90, 200, 100, 90, 200]) }],
  ['YBR_FULL by plane', 'YBR_FULL', { planar: 1, pixels: Uint8Array.from([100, 100, 90, 90, 200, 200]) }],
  ['YBR_FULL in RLE', 'YBR_FULL', { ts: '1.2.840.10008.1.2.5', planar: 0, fragments: [rle([100, 90, 200], 2)] }],
  ['YBR_FULL_422', 'YBR_FULL_422', { planar: 0, pixels: Uint8Array.from([100, 100, 90, 200]) }],
]) {
  await check(`${label} is turned into RGB`, async () => assert.deepEqual(Array.from((await colour(photometric, spec)).values), RGB));
}
await check('a colour space the viewer cannot convert is refused by name', async () => {
  const f = await colour('YBR_PARTIAL_420', { pixels: new Uint8Array(6) });
  assert.match(String(f.unsupported), /YBR_PARTIAL_420/);
});
await check('a palette picture with no colour table is refused, not shown grey', async () => {
  const f = await decode({ cols: 2, photometric: 'PALETTE COLOR', pixels: words([1, 2]) });
  assert.match(String(f.unsupported), /PALETTE COLOR/);
});

// Files of many frames: what differs from frame to frame sits in two sequences, written with or without lengths.
const decimal = (list) => text(list.join('\\'));
const open = (group, element, parts) => {       // a sequence with no length of its own, its items the same
  const head = el(group, element, 'SQ', new Uint8Array(0));
  new DataView(head.buffer).setUint32(8, 0xffffffff, true);
  const items = parts.map((p) => {
    const it = item(p);
    new DataView(it.buffer).setUint32(4, 0xffffffff, true);
    return join([it, Uint8Array.from([0xfe, 0xff, 0x0d, 0xe0, 0, 0, 0, 0])]);
  });
  return join([head, ...items, Uint8Array.from([0xfe, 0xff, 0xdd, 0xe0, 0, 0, 0, 0])]);
};
const closed = (group, element, parts) => el(group, element, 'SQ', join(parts.map(item)));
for (const [how, seq] of [['with lengths', closed], ['without lengths', open]]) {
  await check(`frames read their own place, size and rescale, sequences ${how}`, async () => {
    const shared = seq(0x5200, 0x9229, [join([
      seq(0x0020, 0x9116, [el(0x0020, 0x0037, 'DS', decimal([1, 0, 0, 0, 1, 0]))]),
      seq(0x0028, 0x9110, [join([el(0x0018, 0x0050, 'DS', decimal([3])), el(0x0028, 0x0030, 'DS', decimal([0.5, 0.7]))])])])]);
    const own = seq(0x5200, 0x9230, [0, 1, 2].map((k) => join([
      seq(0x0020, 0x9113, [el(0x0020, 0x0032, 'DS', decimal([1, 2, 30 - 3 * k]))]),
      seq(0x0028, 0x9145, [join([el(0x0028, 0x1052, 'DS', decimal([-1000 * k])), el(0x0028, 0x1053, 'DS', decimal([k + 1]))])])])));
    const frames = el(0x0028, 0x0008, 'IS', text('3'));
    const ds = readDataset(file({ cols: 2, extra: [frames, shared, own], pixels: words([1, 2, 3, 4, 5, 6]) }));
    const infos = describeFrames(ds);
    assert.deepEqual(infos.map((i) => i.imagePosition), [[1, 2, 30], [1, 2, 27], [1, 2, 24]]);
    assert.deepEqual(infos[2].imageOrientation, [1, 0, 0, 0, 1, 0]);
    assert.deepEqual([infos[1].pixelSpacing, infos[1].sliceThickness], [[0.5, 0.7], 3]);
    const f = await decodeFrame(ds, 2);
    assert.deepEqual([grey(f), f.slope, f.intercept], [[5, 6], 3, -2000]);
  });
}
await check('an ordinary picture has one frame, described as before', async () => {
  const ds = readDataset(file({ cols: 2, pixels: words([1, 2]) }));
  assert.equal(describeFrames(ds).length, 1);
});
await check('frames past the end of the pixels are refused, not read from what follows', async () => {
  const frames = el(0x0028, 0x0008, 'IS', text('2'));
  const ds = readDataset(join([file({ cols: 2, extra: [frames], pixels: words([1, 2]) }), new Uint8Array(64)]));
  assert.match(String((await decodeFrame(ds, 1)).unsupported), /truncated/);
});
await check('compressed frames in several pieces are put together by the offset table', async () => {
  const seg = (v) => rle([v], 2);
  const table = (offsets) => new Uint8Array(Uint32Array.from(offsets).buffer);
  const parts = [seg(7), seg(8), seg(9)];
  const size = parts[0].length + 8;
  const frames = el(0x0028, 0x0008, 'IS', text('2'));
  const build = (bot) => {
    const bytes = file({ ts: '1.2.840.10008.1.2.5', bits: 8, cols: 2, extra: [frames], fragments: parts });
    if (!bot) return bytes;
    const at = bytes.length - 8 - parts.reduce((n, p) => n + p.length + 8, 0) - 8;    // the empty first item
    return join([bytes.subarray(0, at), item(table(bot)), bytes.subarray(at + 8)]);
  };
  // Three pieces, two frames: the second frame starts at the third piece.
  assert.deepEqual(grey(await decodeFrame(readDataset(build([0, 2 * size])), 1)), [9, 9]);
  assert.match(String((await decodeFrame(readDataset(build(null)), 1)).unsupported), /truncated/);
});

console.log(`dicom check: ${failed} FAILED`);
process.exit(failed ? 1 : 0);
