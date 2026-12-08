"""Lumbar spine X-ray measurements from the corner reader's points, and the drawing that shows them.

Phase 1a of the radiograph measurement line (docs/research/mensuration-proposal-2026-11-05.md in the CrAInium).
Every measurement is a plain function of the corners, fixed here before any score was seen; nothing is tuned.

Points (buu.py's order). A side view (LA) has 11 lines, a front view (AP) 10, two points a line: point 2r is the
end with the smaller x and 2r + 1 the other end. Line 2i is the upper edge of L(i+1) and line 2i + 1 its lower
edge (i = 0..4); on the side view line 10 is S1's upper edge. Every side film faces left, so on LA point 2r is
the FRONT (anterior) end of line r and 2r + 1 the BACK end.

Angles. A line's tilt is measured on the image, y pointing down: tilt = atan2(front_y - back_y, back_x - front_x)
in degrees, 0 for a level line and positive when its front end sits lower on the film. Image-horizontal is only
true horizontal on a film taken and scanned upright, so a tilt against the film (sacral slope) is flagged as such.

Side view (LA), per patient:
- lordosis: L1-S1 lordosis, the angle between L1's upper endplate (line 0) and S1's upper endplate (line 10),
  tilt(S1) - tilt(L1). Positive is lordotic (the endplates open towards the front).
- disc_angle[i], level i = L(i+1)/L(i+2), L5/S1 last: tilt(lower vertebra's upper edge, line 2i + 2) minus
  tilt(upper vertebra's lower edge, line 2i + 1). Positive opens towards the front.
- sacral_slope: tilt(line 10), against the film's horizontal.
- slip[i]: slip.py's signed Meyerding slip, the upper vertebra's back-lower corner forward of the lower vertebra's
  back-upper corner along that endplate, as a share of the endplate's length; positive forward (anterolisthesis).
- disc_index[i]: Farfan's disc height index, (front disc height + back disc height) / the mean length of the two
  endplates that bound the disc. Front height: the distance between the two front points; back height the same.
- wedge[j], vertebra j = L1..L5: front height / back height of the vertebral body (lines 2j and 2j + 1). Its
  height loss, 1 - wedge, read against Genant's published cut-offs (20, 25, 40%), is a PROVISIONAL grade only: no
  reader's Genant grades exist to check it against, and middle height (crush) needs mid-endplate points the
  corners do not give.

Front view (AP):
- cobb_partial: the largest angle between any two of the ten endplates of L1 to L5 (the Cobb method on lumbar
  endplates only; a curve reaching above L1 is cut off, so the value is a floor and is flagged partial).
- lateral_slip[i]: how far the upper vertebra's lower-edge midpoint sits from the lower vertebra's upper-edge
  midpoint, along that edge, as a share of its length; positive towards the image's right.

Units: every measurement here is an angle or a ratio, so no pixel spacing is needed. BUU-LSPINE carries none.

Usage: python measure.py selftest       hand-worked shapes, exits 1 on any miss
"""
import sys

import numpy as np

LEVELS = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]
VERTEBRAE = ["L1", "L2", "L3", "L4", "L5"]
GENANT_CUTS = (0.20, 0.25, 0.40)        # Genant 1993 semi-quantitative grades 1, 2, 3 (height loss); provisional here


def _p(pts):
    pts = np.asarray(pts, np.float64)
    return pts[None] if pts.ndim == 2 else pts


def tilt(pts, line):
    """(N, P, 2) points -> (N,) tilt of `line` in degrees, front end = point 2*line (see the module docstring)."""
    pts = _p(pts)
    f, b = pts[:, 2 * line], pts[:, 2 * line + 1]
    return np.degrees(np.arctan2(f[:, 1] - b[:, 1], b[:, 0] - f[:, 0]))


def _dist(a, b):
    return np.sqrt(((a - b) ** 2).sum(-1))


def side(pts):
    """(N, 22, 2) side-view corners -> dict of measurements, each (N,) or (N, 5)."""
    pts = _p(pts)
    if pts.shape[1] != 22:
        raise ValueError("a side view has 22 points, got %d" % pts.shape[1])
    t = np.stack([tilt(pts, r) for r in range(11)], axis=1)               # (N, 11)
    disc_angle = np.stack([t[:, 2 * i + 2] - t[:, 2 * i + 1] for i in range(5)], axis=1)
    slip = np.zeros((len(pts), 5))
    disc_index = np.zeros((len(pts), 5))
    for i in range(5):
        up, lo = 2 * i + 1, 2 * i + 2                                       # upper vertebra's lower edge, lower's upper edge
        a, p = pts[:, 2 * lo], pts[:, 2 * lo + 1]
        q = pts[:, 2 * up + 1]
        ap = a - p
        slip[:, i] = ((q - p) * ap).sum(-1) / np.maximum((ap * ap).sum(-1), 1e-9)
        front = _dist(pts[:, 2 * up], pts[:, 2 * lo])
        back = _dist(pts[:, 2 * up + 1], pts[:, 2 * lo + 1])
        depth = 0.5 * (_dist(pts[:, 2 * up], pts[:, 2 * up + 1]) + _dist(pts[:, 2 * lo], pts[:, 2 * lo + 1]))
        disc_index[:, i] = (front + back) / np.maximum(depth, 1e-9)
    wedge = np.zeros((len(pts), 5))
    for j in range(5):
        u, l = 2 * j, 2 * j + 1
        front = _dist(pts[:, 2 * u], pts[:, 2 * l])
        back = _dist(pts[:, 2 * u + 1], pts[:, 2 * l + 1])
        wedge[:, j] = front / np.maximum(back, 1e-9)
    return {"lordosis": t[:, 10] - t[:, 0], "disc_angle": disc_angle, "sacral_slope": t[:, 10],
            "slip": slip, "disc_index": disc_index, "wedge": wedge}


def front(pts):
    """(N, 20, 2) front-view corners -> dict with cobb_partial (N,) and lateral_slip (N, 4), levels L1/L2 to L4/L5."""
    pts = _p(pts)
    if pts.shape[1] != 20:
        raise ValueError("a front view has 20 points, got %d" % pts.shape[1])
    # On AP point 2r is the image's left end; a level line has tilt 0, so tilt() reads the line from right to left.
    t = np.stack([tilt(pts, r) for r in range(10)], axis=1)
    cobb = t.max(axis=1) - t.min(axis=1)
    lat = np.zeros((len(pts), 4))
    for i in range(4):
        up, lo = 2 * i + 1, 2 * i + 2
        mu = 0.5 * (pts[:, 2 * up] + pts[:, 2 * up + 1])
        ml = 0.5 * (pts[:, 2 * lo] + pts[:, 2 * lo + 1])
        e = pts[:, 2 * lo + 1] - pts[:, 2 * lo]
        lat[:, i] = ((mu - ml) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-9)
    return {"cobb_partial": cobb, "lateral_slip": lat}


def genant_provisional(wedge):
    """Wedge ratio -> provisional Genant grade 0..3 from front height loss alone (see the module docstring)."""
    loss = 1.0 - np.asarray(wedge, np.float64)
    g = np.zeros(loss.shape, int)
    for k, cut in enumerate(GENANT_CUTS, start=1):
        g[loss >= cut] = k
    return g


def drawing(pts):
    """One patient's side-view corners (22, 2) -> the `measure` block the viewer draws: points, lines and labels,
    in the film's own pixels. Labels carry the value; the viewer adds "Not a medical device"."""
    pts = np.asarray(pts, np.float64)
    m = {k: v[0] for k, v in side(pts).items()}
    lines = [{"from": pts[2 * r].tolist(), "to": pts[2 * r + 1].tolist(), "role": "endplate"} for r in range(11)]
    labels = [{"at": (0.5 * (pts[0] + pts[20])).tolist(), "text": "L1-S1 lordosis %.0f°" % m["lordosis"],
               "key": "lordosis", "value": float(m["lordosis"])}]
    for i, name in enumerate(LEVELS):
        at = 0.5 * (pts[2 * (2 * i + 1) + 1] + pts[2 * (2 * i + 2) + 1])
        labels.append({"at": at.tolist(), "key": "slip_%d" % i, "value": float(m["slip"][i]),
                       "text": "%s slip %+.0f%%, disc angle %.0f°, Farfan %.2f" % (
                           name, 100 * m["slip"][i], m["disc_angle"][i], m["disc_index"][i])})
    labels.append({"at": pts[20].tolist(), "key": "sacral_slope", "value": float(m["sacral_slope"]),
                   "text": "sacral slope %.0f° (against the film)" % m["sacral_slope"]})
    for j, name in enumerate(VERTEBRAE):         # wedge ratio is measured; the Genant grade from it stays unshown
        labels.append({"at": (0.5 * (pts[4 * j] + pts[4 * j + 3])).tolist(), "key": "wedge_%d" % j, "side": "left",
                       "value": float(m["wedge"][j]), "text": "%s wedge %.2f" % (name, m["wedge"][j])})
    return {"view": "LA", "points": pts.tolist(), "lines": lines, "labels": labels,
            "provisional": ["wedge", "genant"], "units": "degrees and shares; no pixel spacing used"}


def _box(x0, y0, w, h, front_drop=0.0, back_drop=0.0):
    """A vertebra drawn as two lines (upper edge, lower edge), front end first (smaller x)."""
    return [[x0, y0 + front_drop], [x0 + w, y0 + back_drop]], [[x0, y0 + h], [x0 + w, y0 + h]]


def selftest():
    bad = []

    def near(name, got, want, tol=1e-6):
        if not np.allclose(got, want, atol=tol):
            bad.append("%s: got %s, want %s" % (name, np.round(got, 4), want))

    # A straight spine of level boxes, 30 wide, 20 tall, 10 between them: every angle 0, no slip, wedge 1,
    # disc index (10 + 10) / 30.
    lines = []
    for j in range(5):
        u, l = _box(100, 50 + 30 * j, 30, 20)
        lines += [u, l]
    lines.append([[100, 50 + 30 * 5], [130, 50 + 30 * 5]])
    pts = np.array(lines, float).reshape(22, 2)
    m = side(pts)
    near("straight lordosis", m["lordosis"], 0)
    near("straight disc angles", m["disc_angle"], np.zeros((1, 5)))
    near("straight slips", m["slip"], np.zeros((1, 5)))
    near("straight wedge", m["wedge"], np.ones((1, 5)))
    near("straight disc index", m["disc_index"], np.full((1, 5), 20 / 30))
    # S1's upper edge with its front end 30 px lower over a 30 px endplate: 45 degrees of tilt and lordosis.
    s1 = pts.copy()
    s1[20, 1] += 30
    near("S1 tilt 45", side(s1)["sacral_slope"], 45)
    near("lordosis 45", side(s1)["lordosis"], 45)
    # L5 shifted 6 px forward (towards smaller x) over S1's 30 px endplate: a 20% slip at L5/S1 only.
    sl = pts.copy()
    sl[16:20, 0] -= 6
    got = side(sl)["slip"][0]
    near("L5/S1 slip 0.2", got[4], 0.2)
    near("L4/L5 slip -0.2 (L5 moved, so L4 sits behind it)", got[3], -0.2)
    # L1's front height halved: wedge 0.5, height loss 50%, provisional Genant grade 3.
    w = pts.copy()
    w[0, 1] += 10
    wedge = side(w)["wedge"][0]
    near("L1 wedge 0.5", wedge[0], 0.5)
    if genant_provisional(wedge)[0] != 3:
        bad.append("L1 provisional Genant grade: got %d, want 3" % genant_provisional(wedge)[0])
    # Front view: one endplate tilted 10 degrees, the rest level: partial Cobb 10.
    ap = np.array(lines[:10], float).reshape(20, 2)
    ang = np.radians(10.0)
    ap[9] = ap[8] + [30 * np.cos(ang), -30 * np.sin(ang)]
    near("partial Cobb 10", front(ap)["cobb_partial"], 10, tol=1e-6)
    d = drawing(s1)
    if len(d["lines"]) != 11 or not d["labels"][0]["text"].startswith("L1-S1 lordosis 45"):
        bad.append("drawing: %d lines, first label %r" % (len(d["lines"]), d["labels"][0]["text"]))
    for b in bad:
        print("MISS", b)
    print("measure selftest: %d checks missed" % len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        raise SystemExit(selftest())
    raise SystemExit(__doc__.split("Usage:")[1])
