"""A CT series' slices as evenly spaced stacks, so no volume is squashed or stretched.

One rule for the training copies (tools/train_copy.py) and for the MCP server's reading of a person's
disc (mcp/server.py): a volume is built from one evenly spaced stack, never from whatever files share a
series id."""
import numpy as np

MIN_CT_SLICES = 20             # fewer is a scout or a single reformatted slab
GAP_TOLERANCE = 0.25           # of the slice step: how far a position may stray and still be the same stack


def _passes(by_acquisition):
    """Acquisitions that cover different places are one pass over the body (an axial scanner numbers every
    rotation); one that overlaps a pass belongs to another. Each goes to the nearest pass it does not overlap."""
    def number(a):
        try:
            return (0, float(a), "")
        except ValueError:
            return (1, 0.0, a)

    passes = []                                             # [slices, lowest position, highest]
    for a in sorted(by_acquisition, key=number):
        part = by_acquisition[a]
        low, high = min(s[0] for s in part), max(s[0] for s in part)
        free = [p for p in passes if high < p[1] or low > p[2]]
        if free:
            p = min(free, key=lambda p: max(p[1] - high, low - p[2]))
            p[:] = p[0] + part, min(low, p[1]), max(high, p[2])
        else:
            passes.append([list(part), low, high])
    return [p[0] for p in passes]


def split(slices, join_acquisitions=False):
    """`slices` of (orientation, acquisition number, position, instance number, file) -> lists of files, the
    longest first: sorted along the slice normal, split where the orientation changes or the step jumps (two
    passes in one series, a missing slice). Runs shorter than MIN_CT_SLICES are left out.

    The training copies keep acquisitions apart. With `join_acquisitions` (the reader) those that do not
    overlap are one stack, if they line up; a slice may then carry a sixth value, whatever else must match
    for slices to be one volume (image size, pixel spacing)."""
    groups = {}
    for orientation, acquisition, position, instance, f, *same in slices:
        o = tuple(round(float(x), 3) for x in orientation)
        n = np.cross(o[:3], o[3:])
        z = round(float(np.dot(n, [float(x) for x in position])), 3)
        key = (o, tuple(same), None if join_acquisitions else acquisition)
        groups.setdefault(key, {}).setdefault(acquisition, []).append((z, instance, f))
    out = []
    for group in (p for by_acquisition in groups.values() for p in _passes(by_acquisition)):
        # the same position twice (two passes under one acquisition number): the k-th slice at each position,
        # in instance order, goes to the k-th stack
        group.sort()
        seen = {}
        layers = {}
        for z, _, f in group:
            k = seen.get(z, 0)
            seen[z] = k + 1
            layers.setdefault(k, []).append((z, f))
        for layer in layers.values():
            if len(layer) < 2:
                continue
            step = float(np.median(np.diff([z for z, _ in layer])))
            run = [layer[0][1]]
            for (a, _), (b, f) in zip(layer, layer[1:]):
                if step <= 0 or abs((b - a) - step) > GAP_TOLERANCE * step:
                    out.append(run)
                    run = []
                run.append(f)
            out.append(run)
    return sorted((r for r in out if len(r) >= MIN_CT_SLICES), key=len, reverse=True)


def stacks(files):
    """`split` of DICOM files, reading only where each slice is. A file that does not say is left out."""
    import pydicom  # noqa: PLC0415
    slices = []
    for f in files:
        d = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=[
            "ImagePositionPatient", "ImageOrientationPatient", "AcquisitionNumber", "InstanceNumber"])
        if "ImagePositionPatient" not in d or "ImageOrientationPatient" not in d:
            continue
        slices.append((d.ImageOrientationPatient, str(d.get("AcquisitionNumber", "")), d.ImagePositionPatient,
                       int(d.get("InstanceNumber") or 0), f))
    return split(slices)


def tilted(orientation, positions):
    """Whether a stack's slices slide sideways as it goes, as a tilted scanner's do. A volume built from them
    would stand them straight up, so every shape and size in it would be wrong."""
    o = [float(x) for x in orientation]
    n = np.cross(o[:3], o[3:])
    n = n / np.linalg.norm(n)
    d = np.asarray(positions, dtype=float) - np.asarray(positions[0], dtype=float)
    along = d @ n
    step = float(np.median(np.abs(np.diff(along))))
    return bool(np.linalg.norm(d - np.outer(along, n), axis=1).max() > GAP_TOLERANCE * step)
