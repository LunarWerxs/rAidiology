// Client-side Multi-Planar Reconstruction (MPR) reslicer for open.html.
// Pure in-browser, zero network fetch. Builds a contiguous slab from decoded
// slices and extracts axial, sagittal, or coronal synthetic frames compatible
// with viewer.js paint()/tableFor()/autoWindow().
import { rescale } from './dicom.js';

// Why the other views cannot be built, as the viewer says it.
const CANNOT = 'The other views can\'t be built: ';
const WHY = {
  big: `${CANNOT}this set is too large for them.`,
  size: `${CANNOT}the slices aren't all the same size.`,
  color: `${CANNOT}these are color pictures.`,
  facing: `${CANNOT}the slices don't all face the same way.`,
  positions: `${CANNOT}the files don't say where each slice sits.`,
  slant: `${CANNOT}the slices are cut at a slant.`,
};

// The body's axes are numbered as the file format numbers them: 0 runs to the patient's left, 1 to the
// back, 2 to the head. Each view holds one axis still and draws the other two the usual way round: the
// patient's right (or front, seen from the side) on the left of the screen, the head (or front, seen from
// the feet) at the top.
const VIEWS = {
  sagittal: { still: 0, across: [1, 1], down: [2, -1] },
  coronal: { still: 1, across: [0, 1], down: [2, -1] },
  axial: { still: 2, across: [0, 1], down: [1, 1] },
};

// The body axis a direction runs along and which way, or null when it is too slanted to name.
function along(v) {
  const size = v.map(Math.abs);
  const axis = size.indexOf(Math.max(...size));
  return size[axis] >= 0.85 ? { axis, sign: v[axis] > 0 ? 1 : -1 } : null;
}

/** Which view a picture with these directions is: 'axial', 'sagittal' or 'coronal'; '' when the file
 * does not say or the picture is too slanted to name. */
export function planeName(orientation) {
  if (!orientation) return '';
  const a = along(orientation.slice(0, 3));
  const b = along(orientation.slice(3, 6));
  return a && b && a.axis !== b.axis ? ['sagittal', 'coronal', 'axial'][3 - a.axis - b.axis] : '';
}

// For each body axis, which of the volume's own (columns, rows, slices) runs along it and which way.
// Null unless the three are one each.
function layoutOf(axes) {
  if (!axes || !axes.slices) return null;
  const out = [];
  for (const [own, v] of [axes.columns, axes.rows, axes.slices].entries()) {
    const found = along(v);
    if (!found || out[found.axis]) return null;
    out[found.axis] = { own, sign: found.sign, v };
  }
  return out;
}

/** Why these slices cannot be stacked before any of them is decoded, or ''. */
export function stackProblem(slices) {
  const first = slices[0].info.imageOrientation;
  const turned = (s) => first && (!s.info.imageOrientation || s.info.imageOrientation.some((v, i) => Math.abs(v - first[i]) > 0.02));
  if (slices.some(turned)) return WHY.facing;
  // Without positions nothing says which end is the head, and a guess could show the body upside down.
  const axes = axesOf(slices);
  if (!axes || !axes.slices) return WHY.positions;
  return layoutOf(axes) ? '' : WHY.slant;
}

// Which way the volume's columns, rows and slices run in the body, from the scan's own tags. `slices`
// is null when the files hold no positions: the order then says nothing about which end is which.
function axesOf(slices) {
  const o = slices[0].info && slices[0].info.imageOrientation;
  if (!o) return null;
  const a = slices[0].info.imagePosition;
  const b = slices[slices.length - 1].info.imagePosition;
  const step = a && b && slices.every((s) => s.info.imagePosition) ? [b[0] - a[0], b[1] - a[1], b[2] - a[2]] : [0, 0, 0];
  const length = Math.hypot(...step);
  return { columns: o.slice(0, 3), rows: o.slice(3, 6), slices: length > 0 ? step.map((v) => v / length) : null };
}

// Millimetres between columns, rows and slices. `known` is false when one had to be taken as 1.
function spacingOf(slices) {
  const info = slices[0].info || {};
  const [row, col] = info.pixelSpacing || [];       // DICOM gives the step between rows first
  const first = slices[0].along;
  const last = slices[slices.length - 1].along;
  const dz = Math.abs((last - first) / (slices.length - 1)) || Math.abs(info.spacingBetweenSlices || info.sliceThickness || 0);
  return { dx: col > 0 ? col : 1, dy: row > 0 ? row : 1, dz: dz || 1, known: col > 0 && row > 0 && dz > 0 };
}

// The volume is filled one slice at a time, so a decoded slice (and the file bytes its pixels are a
// view into) can be let go as soon as it has been copied. Slices are kept as their own stored numbers,
// 1 or 2 bytes each. Only a set that mixes rescale values or number types, or whose frames are already
// floating point, is kept as 32-bit floats.
export function volumeBuilder(slices) {
  if (!slices || slices.length < 2) return null;
  const d = slices.length;
  let w = 0;
  let h = 0;
  let head = null;
  let data = null;
  let stored = false;               // true while `data` holds the files' own numbers
  let min = Infinity;
  let max = -Infinity;
  let rawMin = Infinity;
  let rawMax = -Infinity;
  let why = '';

  function refuse(reason) {
    why = WHY[reason];
    return false;
  }

  function start(f) {
    w = f.width;
    h = f.height;
    // Cap at ~192M voxels (~384 MB Int16) to keep browser tabs responsive
    if (!w || !h || w * h * d > 192 * 1024 * 1024) return refuse('big');
    stored = Boolean(f.raw);
    head = { slope: f.slope ?? 1, intercept: f.intercept ?? 0, invert: !!f.invert };
    data = new (stored ? f.raw.constructor : Float32Array)(w * h * d);
    return true;
  }

  // A slice that does not share the others' rescale or number type: what is held so far is turned
  // into rescaled values, which every slice can share.
  function widen() {
    const out = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) out[i] = rescale(data[i], head.slope, head.intercept);
    data = out;
    stored = false;
    head = { slope: 1, intercept: 0, invert: head.invert };
    rawMin = min;
    rawMax = max;
  }

  function add(z, f) {
    if (!f) return false;
    if (f.samples === 3) return refuse('color');
    if (!head && !start(f)) return false;
    if (f.width !== w || f.height !== h) return refuse('size');
    const src = f.raw || f.values;
    if (!src) return false;
    const n = w * h;
    const base = z * n;
    if (stored && !(f.raw && f.raw.constructor === data.constructor
      && f.slope === head.slope && f.intercept === head.intercept)) widen();
    if (stored) {
      data.set(src.length === n ? src : src.subarray(0, n), base);
      rawMin = Math.min(rawMin, f.rawMin);
      rawMax = Math.max(rawMax, f.rawMax);
      min = Math.min(min, f.min);
      max = Math.max(max, f.max);
      return true;
    }
    for (let i = 0; i < n; i++) {
      const v = f.raw ? rescale(src[i], f.slope, f.intercept) : src[i];
      data[base + i] = v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    rawMin = min;
    rawMax = max;
    return true;
  }

  function finish() {
    if (!head) return null;
    return {
      w, h, d, data, stored,
      ...spacingOf(slices), axes: axesOf(slices),
      ...head,
      min, max, rawMin, rawMax,
    };
  }

  return { add, finish, why: () => why };
}

// One resliced plane in the shape viewer.js paints: stored numbers as `raw`, which go through the
// grey table and are rescaled there, exactly as an axial slice is; floats as `values`.
// `spacing` is [between rows, between columns] in millimetres, and `orientation` the two directions the
// file format gives a picture (where its right edge points, then its bottom edge), or null when unknown.
function planeFrame(vol, width, height, pixels, spacing, orientation) {
  return {
    width, height, spacing, orientation, samples: 1, [vol.stored ? 'raw' : 'values']: pixels,
    slope: vol.slope, intercept: vol.intercept, invert: vol.invert,
    min: vol.min, max: vol.max, rawMin: vol.rawMin, rawMax: vol.rawMax,
  };
}

/** How many pictures the volume holds as seen in this view. */
export function planeCount(vol, plane) {
  const at = vol && layoutOf(vol.axes);
  return at ? [vol.w, vol.h, vol.d][at[VIEWS[plane].still].own] : 0;
}

export function sliceVolume(vol, plane, index) {
  const at = vol && layoutOf(vol.axes);
  if (!at) return null;
  const { w, h, d, data, dx, dy, dz } = vol;
  const size = [w, h, d];
  const stride = [1, w, w * h];
  const mm = [dx, dy, dz];
  const view = VIEWS[plane];
  const [across, down] = [view.across, view.down].map(([axis, sign]) => {
    const from = at[axis];
    const flip = from.sign !== sign;
    return { own: from.own, flip, v: from.v.map((x) => (flip ? -x : x)) };
  });
  const still = at[view.still].own;
  const width = size[across.own];
  const height = size[down.own];
  const base = Math.max(0, Math.min(size[still] - 1, index)) * stride[still];
  const out = new data.constructor(width * height);
  for (let y = 0; y < height; y++) {
    const from = base + (down.flip ? height - 1 - y : y) * stride[down.own];
    for (let x = 0; x < width; x++) out[y * width + x] = data[from + (across.flip ? width - 1 - x : x) * stride[across.own]];
  }
  return planeFrame(vol, width, height, out, [mm[down.own], mm[across.own]], [...across.v, ...down.v]);
}
