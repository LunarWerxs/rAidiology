"""Idea 196: a lung nodule detector taught by ONE LIDC reader's marks, read on the doctors' line against the other three.

The label rule. Every LIDC scan's XML holds up to four reading sessions; session position 0 (the first in the file) is
present in every scan, so using it keeps every LUNA16 scan that has any session (the most scans any single-reader rule
can keep). Reader 0's nodule marks of 3 mm or more are the training nodules (centre = the mark's centroid, diameter =
its largest in-plane extent, as lidc.py measures it); its other marks (non-nodules, "small" marks, nodules under 3 mm)
are the excluded findings, weight 0 in the heatmap loss, as LUNA16's excluded list is for det-v1/v2. The other three
readers' marks never reach training.

The read. reader_line.py's pairs are (scan, left-out reader): the answer key is the other three readers. The detector
learned reader 0, so the clean test is the pairs whose left-out reader is position 0 ("position0"): one reader
(here a net) against the key of the three others, the doctors' own number for those same pairs beside it. The pooled
read over all four positions ("pooled", the 57.6 line's frame) is reported too, but for positions 1 to 3 the key holds
reader 0's marks, which the net was taught, so it flatters the net and is not the verdict's basis.
A paired patient bootstrap resamples patients and recomputes the doctors' false alarms k, the net's caught count and,
with --baseline, a second system's (det-v2's fpr-soft-det list) in each resample.

    python modalities/ct/eval/single_reader.py build --out DIR [--reader 0]
    python modalities/ct/eval/single_reader.py score --candidates CSV [CSV ...] --cache DIR [--baseline CSV] [--out JSON]
    python modalities/ct/eval/single_reader.py selftest
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
import lidc_readers as lr  # noqa: E402
import reader_line as rl  # noqa: E402

MIN_MM = 3.0                      # the smallest nodule the keys and LUNA16 count (lidc_readers: "marks of 3 mm or more")
NEW_PASS = 0.03                   # the row's pass: BETTER (interval above 0) and at least this many points


def labels_from(marks, scans, luna, reader=0):
    """(ann, exc, scans_df) of reader `reader`'s marks on the LUNA16 scans among `scans` that have that session.
    ann/exc: seriesuid, coordX/Y/Z (world mm), diameter_mm; scans_df: seriesuid, n_readers."""
    have = scans[scans.series_uid.isin(luna) & (scans.n_readers > reader)]
    m = marks[marks.series_uid.isin(set(have.series_uid)) & (marks.reader == reader)]
    nod = (m.kind == "nodule") & (m.diameter_mm >= MIN_MM)
    cols = {"series_uid": "seriesuid", "x_mm": "coordX", "y_mm": "coordY", "z_mm": "coordZ"}
    ann = m[nod].rename(columns=cols)[["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"]]
    exc = m[~nod].rename(columns=cols)[["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"]]
    exc = exc.assign(diameter_mm=exc.diameter_mm.fillna(0.0))
    return (ann.reset_index(drop=True), exc.reset_index(drop=True),
            have.rename(columns={"series_uid": "seriesuid"})[["seriesuid", "n_readers"]].reset_index(drop=True))


def build(out, reader=0):
    import lidc
    mk, sc = lr.load_marks()
    luna = set(pd.read_csv(lr.LUNA_SUBSETS).seriesuid)
    ann, exc, scans = labels_from(mk, sc, luna, reader)
    os.makedirs(out, exist_ok=True)
    for name, frame in (("ann.csv", ann), ("exc.csv", exc), ("scans.csv", scans)):
        frame.to_csv(os.path.join(out, name), index=False)
    print("reader position %d: %d LUNA16 scans labelled of %d, %d nodules of %g mm or more on %d scans, %d excluded marks"
          % (reader, len(scans), len(luna), len(ann), MIN_MM, ann.seriesuid.nunique(), len(exc)))
    return ann, exc, scans


def _sets(cand, column, base, base_column):
    s = {"ours": (cand, column)}
    if base is not None:
        s["base"] = (base, base_column)
    return s


def score(cand, cache, boot=1000, seed=0, column="probability", base=None, base_column="p2", luna=None, only=None):
    """The 2-of-3-key read of the candidates on position 0's pairs and on all pairs, as a JSON-ready dict.
    only: a set of scan ids to read (one fold's scans); None reads every scan."""
    keys, scores = rl.keys_scores(cache)
    if luna is None:
        luna = set(pd.read_csv(lr.LUNA_SUBSETS).seriesuid)
    pairs_all, pat_code = rl.scope(scores, luna)
    if only is not None:
        pairs_all = [p for p in pairs_all if p[0] in only]
    n_pat = len(set(pat_code.values()))
    ix = np.random.default_rng(seed).integers(0, n_pat, (boot, n_pat))
    out = {"boot": boot, "patients": n_pat}
    for name, pos in (("position0", 0), ("pooled", None)):
        pairs = [p for p in pairs_all if pos is None or p[1] == pos]
        uids = {u for u, _ in pairs}
        gates = {}
        for tag, (c, col) in _sets(cand, column, base, base_column).items():
            c = c[c.seriesuid.isin(uids)]
            gates[tag] = rl.make_gate(rl.collect(c, col, pairs, keys, pat_code)["2of3"])
        ds, per = rl.doctor_pairs(scores, "2of3", pairs, pat_code)
        n_ref, doc_hits, doc_fa = int(ds.ref.sum()), int(ds.hits.sum()), int(ds.fa.sum())
        ones = np.ones(n_pat, dtype=int)
        point = {t: 100 * g.caught(ones, doc_fa)[0] / n_ref for t, g in gates.items()}
        point["doctors"] = 100 * doc_hits / n_ref
        draws = {t: [] for t in point}
        for i in range(boot):
            w = np.bincount(ix[i], minlength=n_pat)
            ref = w @ per["ref"]
            if ref <= 0:
                continue
            k = int(w @ per["fa"])
            for t, g in gates.items():
                draws[t].append(100 * g.caught(w, k)[0] / ref)
            draws["doctors"].append(100 * (w @ per["hits"]) / ref)
        d = {t: np.array(v) for t, v in draws.items()}

        def ci(x):
            lo, hi = np.percentile(x, [2.5, 97.5]) if len(x) else (float("nan"),) * 2
            return float(lo), float(hi)
        r = {"pairs": len(pairs), "reference_lesions": n_ref, "doctors_false_alarms": doc_fa}
        for t in point:
            r[t] = {"value": float(point[t]), "lo": ci(d[t])[0], "hi": ci(d[t])[1]}
        r["ours_minus_doctors"] = {"value": float(point["ours"] - point["doctors"]), "lo": ci(d["ours"] - d["doctors"])[0],
                                   "hi": ci(d["ours"] - d["doctors"])[1]}
        if base is not None:
            diff = d["ours"] - d["base"]
            r["ours_minus_base"] = {"value": float(point["ours"] - point["base"]), "lo": ci(diff)[0], "hi": ci(diff)[1]}
        out[name] = r
    if base is not None:
        v = out["position0"]["ours_minus_base"]
        out["verdict"] = ("BETTER" if v["lo"] > 0 and v["value"] >= NEW_PASS else
                          "WORSE" if v["hi"] < 0 else "LEVEL")
    return out


def show(res):
    for name in ("position0", "pooled"):
        r = res[name]
        print("%s: %d pairs, %d reference lesions, doctors' %d false alarms" % (
            name, r["pairs"], r["reference_lesions"], r["doctors_false_alarms"]))
        for t in ("ours", "base", "doctors", "ours_minus_doctors", "ours_minus_base"):
            if t in r:
                print("  %-19s %7.2f  (95%% interval %.2f to %.2f)" % (t, r[t]["value"], r[t]["lo"], r[t]["hi"]))
    if "verdict" in res:
        print("verdict (position 0, ours minus det-v2 baseline, pass: interval above 0 and >= %.2f): %s"
              % (NEW_PASS, res["verdict"]))


# ---- the selftest ---------------------------------------------------------------------------------------------

def selftest():
    # (a) the label rule on a synthetic marks frame
    def mk(uid, reader, kind, x, d):
        return dict(series_uid=uid, reader=reader, kind=kind, x_mm=x, y_mm=0.0, z_mm=0.0, diameter_mm=d)
    marks = pd.DataFrame([mk("a", 0, "nodule", 10.0, 8.0), mk("a", 0, "nodule", 50.0, 2.0), mk("a", 0, "small", 70.0, np.nan),
                          mk("a", 0, "non_nodule", 90.0, np.nan), mk("a", 1, "nodule", 10.0, 9.0),
                          mk("b", 1, "nodule", 5.0, 6.0), mk("c", 0, "nodule", 5.0, 6.0)])
    scans = pd.DataFrame(dict(series_uid=["a", "b", "c", "d"], n_readers=[4, 1, 2, 0]))
    ann, exc, sc = labels_from(marks, scans, {"a", "b", "d"}, 0)
    assert ann.seriesuid.tolist() == ["a"] and ann.coordX.tolist() == [10.0], ann
    assert exc.coordX.tolist() == [50.0, 70.0, 90.0] and exc.diameter_mm.tolist() == [2.0, 0.0, 0.0], exc
    assert sc.seriesuid.tolist() == ["a", "b"], sc          # d has no session, c is not LUNA16
    print("labels: reader 0's >=3 mm nodules are the targets, its other marks excluded, other readers dropped; "
          "scans without a session 0 are left out")
    # (b) the read: the net's candidates through the doctors' frame, position 0 only vs pooled
    uids = ["s1", "s2"]
    rows, srows = [], []
    for u, pat in zip(uids, ("p1", "p2")):
        for r in range(4):
            rows.append((u, r, 0, 100.0 * r, 0.0, 0.0, 10.0, 3, "reference_2of3"))
            for key in lr.KEYS:
                srows.append((u, pat, r, key, "luna16", 1, 1 if u == "s1" else 0, 0, 0))
    keys = pd.DataFrame(rows, columns=["series_uid", "left_out_reader", "lesion", "x_mm", "y_mm", "z_mm",
                                       "diameter_mm", "n_marking", "role"])
    scores = pd.DataFrame(srows, columns=["series_uid", "patient", "reader", "key", "rule", "ref", "hits", "fa", "ignored"])
    cand = pd.DataFrame([("s1", 0.0, 0.0, 0.0, 0.9), ("s1", 900.0, 0, 0, 0.5), ("s2", 900.0, 0, 0, 0.4)],
                        columns=["seriesuid", "coordX", "coordY", "coordZ", "probability"])
    with tempfile.TemporaryDirectory(prefix="single-reader-") as t:
        keys.to_csv(os.path.join(t, "keys.csv"), index=False)
        scores.to_csv(os.path.join(t, "scores.csv"), index=False)
        res = score(cand, t, boot=50, luna=set(uids), base=cand.assign(probability=0.1), base_column="probability")
    p0 = res["position0"]
    assert p0["pairs"] == 2 and p0["reference_lesions"] == 2, p0
    assert p0["ours"]["value"] == 50.0 and p0["doctors"]["value"] == 50.0, p0       # s1's lesion caught at the doctors' 0 false alarms
    assert res["pooled"]["pairs"] == 8, res["pooled"]
    assert p0["ours_minus_base"]["value"] == 0.0 or p0["ours_minus_base"]["value"] > 0, p0
    json.dumps(res)
    print("score: position 0's pairs (2 of 8) read on their own, the pooled read beside it, JSON-ready: ours %.1f, "
          "doctors %.1f" % (p0["ours"]["value"], p0["doctors"]["value"]))
    # (c) the training mode: reader labels through nodule_det's flag, one forward and backward pass on a fake scan
    import nodule
    import nodule_det as nd
    with tempfile.TemporaryDirectory(prefix="single-reader-") as t:
        for n, f in (("ann.csv", ann), ("exc.csv", exc), ("scans.csv", sc)):
            f.to_csv(os.path.join(t, n), index=False)
        a = argparse.Namespace(labels=t)
        l_ann, l_exc = nd.reference_of(a)
        assert l_ann.seriesuid.tolist() == ["a"] and nd.labelled_scans(a) == {"a", "b"}
        assert nd.reference_of(argparse.Namespace(labels=None))[0].equals(nodule.reference()[0]) if os.path.exists(
            os.path.join(nodule.LUNA_DIR, "annotations.csv")) else True
        fp0 = nd.fingerprint_of(1, nd.CFG, {"a": 0}, None) if os.path.exists(
            os.path.join(nodule.LUNA_DIR, "annotations.csv")) else None
        if fp0 is not None:
            assert "labels" not in fp0 and "labels" in nd.fingerprint_of(1, nd.CFG, {"a": 0}, t)
        keep = nodule.CUBE
        nodule.CUBE = 32
        try:
            vol = np.clip(np.random.default_rng(0).normal(40, 6, (48, 48, 48)), 0, 255).astype(np.uint8)
            nodule.paint(vol, np.array([24.0, 24, 24]), 4.0, 180)
            path = os.path.join(t, "box.npy")
            np.save(path, vol)
            box = nd.Box("a", path, (48, 48, 48), [[24, 24, 24, 4.0]])
            cfg = dict(nd.CFG, widths=[8, 16, 16, 32], fpn=16, steps=2, batch=2, warmup=1, workers=0, prefetch=2,
                       log_every=1, save_every=100, shift_mm=4.0, nodule_share=1.0)
            net, secs, _, _ = nd.train_net([box], cfg, 0, "selftest 196")
            assert all(np.isfinite(p.detach().cpu().numpy()).all() for p in net.parameters())
        finally:
            nodule.CUBE = keep
    print("train: two steps (a forward and a backward pass each) on a fake scan with reader labels, finite weights, %.1f s" % secs)
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--reader", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--candidates", nargs="+", required=True, help="nodule_det's candidates CSVs (fold files or the pooled one)")
    s.add_argument("--column", default="probability")
    s.add_argument("--cache", required=True, help="reader_line's keys.csv / scores.csv folder")
    s.add_argument("--baseline", help="a candidates CSV of the system to compare with (det-v2's fpr-soft-det list)")
    s.add_argument("--baseline-column", default="p2")
    s.add_argument("--boot", type=int, default=1000)
    s.add_argument("--out")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "build":
        build(a.out, a.reader)
        return 0
    cand = pd.concat([pd.read_csv(p, dtype={"seriesuid": str}, usecols=["seriesuid", "coordX", "coordY", "coordZ", a.column])
                      for p in a.candidates], ignore_index=True)
    base = None if not a.baseline else pd.read_csv(a.baseline, dtype={"seriesuid": str},
                                                    usecols=["seriesuid", "coordX", "coordY", "coordZ", a.baseline_column])
    res = score(cand, a.cache, a.boot, 0, a.column, base, a.baseline_column)
    show(res)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
