"""Worst-site table for the three spine-MRI readers, from development (out-of-fold) rows on disk.

Every number comes from out-of-fold DEVELOPMENT rows that already exist; no test split is touched
(the axial reader's 100 locked test patients and the foramen grader's 94 are never read), nothing
is trained, no GPU is used.

Source files read (each is named in every row's `source` too):

- ``../Models/disc-grader-v133/oof_logits.npz``, ``-v134/``, ``-v140/``: the disc grader's
  out-of-fold logits on every development disc it graded (SPIDER's 1,004 development discs of 168
  patients, LSMA-PQR's 1,236 of 412). The standing read of docs/VS_DOCTORS.md in the CrAInium: the three seeds read
  together, the mean of the three versions' probabilities per output back to a logit
  (``work/disc_three.py``'s rule), the shipped ``nested`` ensembles' field; the result is checked
  against the saved standing read ``work/eval/disc3/oof_logits.npz``.
- ``../Datasets/public/spider/overview.csv``: SPIDER's DICOM metadata, for the scanner vendor
  (the Philips/Siemans rule of ``modalities/spine_mri/eval/spider.py``) and the magnetic field
  strength of each patient's scored T2 series.
- ``work/eval/spine_mri/foramen/v{3,13,4,14,5,15,6,16,7,17,23,33,43,53,63,73,83,93,103,113}/oof.csv``:
  the foramen grader's twenty out-of-fold files (idea 49, none picked), read together by averaging
  the three cumulative probabilities (sigmoid of z0..z2); a grade is the count of means above one
  half. 2,399 foramina of Phadke's 375 development patients.
- ``work/eval/spine_mri/axial_stenosis/v2/oof.csv``: the axial stenosis reader (idea 35's v2, read
  mirrored, five fold nets) out of fold on Firat's 400 development patients, 9,947 structures.

How a site is defined, per reader:

- disc grader: the source dataset of a disc's row (SPIDER, LSMA-PQR - "lsma_all_text" is LSMA-PQR
  graded from its radiologists' free-text notes); within SPIDER, the scanner vendor and field
  strength of the scored T2 series (the dataset carries no hospital name, so vendor x field is the
  closest thing to a site the data holds); and the disc level (L1-L2 to L5-S1, plus T12-L1, which
  SPIDER also grades), within each source (the two sources' grades come from different readers, so
  they are never pooled in one row).
- foramen grader: the disc level L1-L2 to L5-S1 (left and right foramina pooled).
- axial stenosis reader: the disc level L1-L2 to L5-S1 - the line's own measure, the mean of the
  five structures' quadratic kappa, within the level - and each structure on its own (canal CCS,
  lateral recesses LLS and RLS, foramina LFS and RFS).

Measures are the lines' own in docs/VS_DOCTORS.md in the CrAInium: exact grade, within one grade and quadratic
weighted kappa on the Pfirrmann grades (grades 1-2 merged is the paper comparison, not used here);
herniation AUROC per disc; per patient the highest disc score, its AUROC and how many herniated
patients it catches with the threshold slid to clear 74 of 100 patients without one (the Gemini
line); the foramen grader's QWK on four grades; the axial reader's mean of five structures' kappa
on the diameter-derived three-grade scale.

Intervals: 95%, 1,000 bootstrap resamples at seed 0 over the unit each line is scored on - the
patient (a resampled patient contributes all its discs, foramina or structures); for the
caught-at-74 line the clearing threshold is re-chosen inside every resample (DISTRUST row 68's
rule). ``n`` is the number of scored items of the subgroup (discs, foramina, structures; patients
for the per-patient lines) and ``overall_n`` the line's. A subgroup with fewer than 30 patients
(the scored unit) is reported but marked ``small`` in its site name. A kappa row whose answer-key grades spread
less than half as much as the line's (variance under NARROW of the overall's) is marked ``narrow``: kappa there
measures the narrow range, not the reader (2026-10-13: the foramen grader's L1-L2 read kappa 0.44, its lowest,
while it was exactly right on 94 of 100 foramina there, its best level, because 431 of 457 are grade 0), so
run.py never names it the worst site. ``overall`` is the line's
standing development read on SPIDER (what docs/VS_DOCTORS.md in the CrAInium quotes); the SPIDER source row repeats
it as a site, and LSMA-PQR sits beside it.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository
BESIDE = os.path.dirname(ROOT)
B = 1000
SEED = 0
CLEAR = 0.74          # patients without a herniation the per-patient threshold must clear
SMALL = 30            # a subgroup with fewer scored units (patients) than this is marked small
NARROW = 0.5          # a kappa subgroup whose grade variance is under this share of the line's is marked narrow

DISC_VERSIONS = (133, 134, 140)           # the kept three seeds of the text-label recipe
DISC3 = os.path.join(ROOT, "work", "eval", "disc3", "oof_logits.npz")
SPIDER_OVERVIEW = os.path.join(BESIDE, "Datasets", "public", "spider", "overview.csv")
FORAMEN_DIR = os.path.join(ROOT, "work", "eval", "spine_mri", "foramen")
FORAMEN_VERSIONS = (3, 13, 4, 14, 5, 15, 6, 16, 7, 17) + tuple(3 + 10 * s for s in range(2, 12))
AXIAL_OOF = os.path.join(ROOT, "work", "eval", "spine_mri", "axial_stenosis", "v2", "oof.csv")

LEVEL = {1: "L5-S1", 2: "L4-L5", 3: "L3-L4", 4: "L2-L3", 5: "L1-L2", 6: "T12-L1", 7: "T11-T12"}
LEVEL_ORDER = ["L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1", "T12-L1"]
COLLECTIONS = {"spider": "SPIDER", "lsma_all_text": "LSMA-PQR"}
AXIAL_STRUCTS = ["CCS", "LLS", "RLS", "LFS", "RFS"]


def qwk(t, p, k):
    """Quadratic weighted kappa of integer grades 0..k-1 (sklearn's formula, hand-rolled for speed)."""
    n = len(t)
    if n == 0:
        return np.nan
    O = np.bincount(t.astype(np.int64) * k + p.astype(np.int64), minlength=k * k).astype(float).reshape(k, k)
    E = np.outer(O.sum(1), O.sum(0)) / n
    i = np.arange(k)
    W = (i[:, None] - i[None, :]) ** 2 / ((k - 1) ** 2 if k > 1 else 1.0)
    den = (W * E).sum()
    if den <= 0:
        return np.nan
    return float(1.0 - (W * O).sum() / den)


def auroc(t, s):
    t = np.asarray(t)
    if (t == 1).sum() == 0 or (t == 0).sum() == 0:
        return np.nan
    return float(roc_auc_score(t.astype(int), s))


def caught(t, s):
    """How many herniated patients are caught with the threshold clearing CLEAR of the others."""
    t = np.asarray(t)
    neg = np.sort(np.asarray(s)[t == 0])
    if len(neg) == 0 or (t == 1).sum() == 0:
        return np.nan
    thr = neg[int(np.ceil(CLEAR * len(neg))) - 1]
    return float((np.asarray(s)[t == 1] > thr).mean())


def _boot_items(cols, units, fn, b=B, seed=SEED):
    """95% percentile interval of fn(cols) resampling the units (patients) with replacement."""
    order = np.argsort(units, kind="stable")
    su = np.asarray(units)[order]
    uniq = np.unique(su)
    starts = np.searchsorted(su, uniq, "left")
    counts = np.searchsorted(su, uniq, "right") - starts
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        d = rng.integers(0, len(starts), len(starts))
        lens = counts[d]
        tot = int(lens.sum())
        cs = np.cumsum(lens)
        st = np.repeat(starts[d], lens)
        off = np.repeat(cs - lens, lens)
        r = order[st + np.arange(tot) - off]
        v = fn(*[np.asarray(c)[r] for c in cols])
        if v == v:
            vals.append(v)
    if not vals:
        return np.nan, np.nan
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _boot_units(s, t, fn, b=B, seed=SEED):
    """The same, one row per unit (per-patient lines)."""
    s, t = np.asarray(s), np.asarray(t)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        d = rng.integers(0, len(s), len(s))
        v = fn(t[d], s[d])
        if v == v:
            vals.append(v)
    if not vals:
        return np.nan, np.nan
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _row(reader, line, metric, site, key, n, value, lo, hi, overall, overall_n, source, narrow=False):
    return {"reader": reader, "line": line, "metric": metric, "higher_is_better": True,
            "overall": overall, "overall_n": overall_n, "site": site + (" (narrow)" if narrow else ""),
            "site_key": key, "n": n, "value": value, "lo": lo, "hi": hi, "source": source, "narrow": narrow}


def _narrow(t_site, t_all):
    """Whether a kappa subgroup's answer-key grades spread too little for its kappa to say how good the reader is."""
    return bool(np.var(t_site) < NARROW * np.var(t_all))


def disc_data():
    """The standing three-seed read: one row per development disc, with level and scanner."""
    ds = [np.load(os.path.join(BESIDE, "Models", f"disc-grader-v{v}", "oof_logits.npz"), allow_pickle=False)
          for v in DISC_VERSIONS]
    for d in ds[1:]:
        for k in ("y", "patient", "ivd", "fold", "collection"):
            assert np.array_equal(d[k], ds[0][k], equal_nan=(k == "y")), f"{k} differs across versions"
    p = np.mean([1.0 / (1.0 + np.exp(-d["nested"].astype(np.float64))) for d in ds], 0)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p)).astype(np.float32)
    if os.path.exists(DISC3):                     # the saved standing read, work/disc_three.py
        saved = np.load(DISC3, allow_pickle=False)
        assert np.allclose(saved["nested"], z, atol=1e-4), "the saved three-seed read has changed"
    d0 = ds[0]
    y, coll, pat, ivd = d0["y"], d0["collection"], d0["patient"].astype(int), d0["ivd"].astype(int)
    df = pd.DataFrame({"collection": coll.astype(str), "patient": pat, "ivd": ivd,
                       "truth": 1 + (y[:, :4] > 0.5).sum(1), "grade": 1 + (z[:, :4] > 0).sum(1),
                       "hern_t": y[:, 4], "hern_s": z[:, 4]})
    df["level"] = df.ivd.map(LEVEL)
    assert df.level.notna().all(), "an out-of-fold disc sits outside the level map"

    o = pd.read_csv(SPIDER_OVERVIEW)
    o["patient"] = o.new_file_name.str.split("_").str[0].astype(int)
    o["seq"] = o.new_file_name.str.split("_", n=1).str[1].str.split(".").str[0]
    scan = {}
    for _, dd in o.groupby("patient"):
        seqs = set(dd.seq)
        t2 = "t2" if "t2" in seqs else ("t2_SPACE" if "t2_SPACE" in seqs else None)
        r = dd[dd.seq == t2].iloc[0] if t2 else dd.iloc[0]
        m = str(r.Manufacturer).lower()
        v = "Philips" if "philips" in m else "Siemens" if "siemens" in m else str(r.Manufacturer)
        f = float(r.MagneticFieldStrength)
        scan[int(r.patient)] = (v, f"{f:g}T")
    df["vendor"] = [scan.get(p, (np.nan, ""))[0] if c == "spider" else np.nan
                    for p, c in zip(df.patient, df.collection)]
    df["field"] = [scan.get(p, (np.nan, ""))[1] if c == "spider" else ""
                   for p, c in zip(df.patient, df.collection)]
    return df


def disc_rows(df):
    """Every line of the disc grader, on every site its out-of-fold rows carry."""
    src = "../Models/disc-grader-v{" + ",".join(str(v) for v in DISC_VERSIONS) + "}/oof_logits.npz"
    scan_src = src + " + ../Datasets/public/spider/overview.csv"
    sp = df[df.collection == "spider"]
    reader = "disc grader (spine MRI)"
    out, skipped = [], []

    # the three Pfirrmann lines: overall on SPIDER (what docs/VS_DOCTORS.md in the CrAInium quotes)
    fns = {"exact": lambda t, g: float((t == g).mean()),
           "within_one": lambda t, g: float((np.abs(t - g) <= 1).mean()),
           "qwk": lambda t, g: qwk(t - 1, g - 1, 5)}
    # the cross-check that the hand-rolled kappa is sklearn's
    assert abs(qwk(sp.truth.to_numpy() - 1, sp.grade.to_numpy() - 1, 5)
               - cohen_kappa_score(sp.truth, sp.grade, labels=[1, 2, 3, 4, 5], weights="quadratic")) < 1e-9
    sites = _disc_sites(df, "disc")
    for metric, fn in fns.items():
        ov = fn(sp.truth.to_numpy(), sp.grade.to_numpy())
        for site, key, m, extra_src in sites:
            sub = df[m]
            if len(sub) == 0:
                continue
            t, g, u = sub.truth.to_numpy(), sub.grade.to_numpy(), sub.patient.to_numpy()
            lo, hi = _boot_items((t, g), u, fn)
            out.append(_row(reader, f"pfirrmann {metric.replace('_', ' ')}", metric,
                            site, key, len(sub), fn(t, g), lo, hi, ov, len(sp), (scan_src if extra_src == "overview" else src),
                            narrow=metric == "qwk" and _narrow(t, sp.truth.to_numpy())))

    # herniation per disc (SPIDER discs all carry the label; LSMA's text labels leave 20 discs unknown)
    df = df.assign(known=~df.hern_t.isna())
    ov = auroc(df[(df.collection == "spider") & df.known].hern_t.to_numpy(),
               df[(df.collection == "spider") & df.known].hern_s.to_numpy())
    for site, key, m, extra_src in sites:
        sel = m & df.known.to_numpy()
        sub = df[sel]
        t, s, u = sub.hern_t.to_numpy(), sub.hern_s.to_numpy(), sub.patient.to_numpy()
        v = auroc(t, s)
        if v != v:
            skipped.append(("herniation per disc AUROC", site))
            continue
        lo, hi = _boot_items((t, s), u, auroc)
        out.append(_row(reader, "herniation per disc AUROC", "auroc", site, key, len(sub), v, lo, hi,
                        ov, int((df.collection == "spider").sum()), (scan_src if extra_src == "overview" else src)))

    # herniation per patient: the highest disc score, its AUROC, and caught at 74 of 100 cleared
    known = df[df.known]
    pt = known.groupby(["collection", "patient"]).agg(s=("hern_s", "max"), t=("hern_t", "max")).reset_index()
    pt = pt.merge(df[df.collection == "spider"][["patient", "vendor", "field"]].drop_duplicates("patient"),
                  on="patient", how="left")
    sp_pt = pt[pt.collection == "spider"]
    for line, fn, metric in (("herniation per patient AUROC", auroc, "auroc"),
                             ("herniation per patient caught at 74 of 100 cleared",
                              caught, "caught_at_cleared_0.74")):
        ov = fn(sp_pt.t.to_numpy(), sp_pt.s.to_numpy())
        for site, key, m, extra_src in _disc_sites(pt, "patient"):
            sub = pt[m]
            t, s = sub.t.to_numpy(), sub.s.to_numpy()
            v = fn(t, s)
            if v != v:
                skipped.append((line, site))
                continue
            lo, hi = _boot_units(s, t, fn)
            out.append(_row(reader, line, metric, site, key, len(sub), v, lo, hi, ov, len(sp_pt),
                            (scan_src if extra_src == "overview" else src)))
    return out, skipped


def _disc_sites(df, kind):
    """(site, key, row mask, extra source) for every site the out-of-fold rows carry."""
    out = []
    for c, name in COLLECTIONS.items():
        out.append((f"{name} (source dataset)", f"source={c}", (df.collection == c).to_numpy(), None))
    for c, name in COLLECTIONS.items():
        for lv in LEVEL_ORDER:
            m = ((df.collection == c) & (df.level == lv)).to_numpy() if "level" in df else np.zeros(len(df), bool)
            if m.any():
                site = f"{lv} ({name})" + (" (small)" if df[m].patient.nunique() < SMALL else "")
                out.append((site, f"level={lv}|source={c}", m, None))
    for (v, f), g in df[df.collection == "spider"].groupby(["vendor", "field"]):
        m = ((df.collection == "spider") & (df.vendor == v) & (df.field == f)).to_numpy()
        site = f"{v} {f} (SPIDER scanner)" + (" (small)" if g.patient.nunique() < SMALL else "")
        out.append((site, f"scanner={v}|field={f}|source=spider", m, "overview"))
    return out


def foramen_rows():
    """The foramen grader: twenty versions' out-of-fold files read together, QWK by level."""
    frames = [pd.read_csv(os.path.join(FORAMEN_DIR, f"v{v}", "oof.csv")) for v in FORAMEN_VERSIONS]
    base = frames[0][["row", "patient", "level", "grade"]].copy()
    acc = np.zeros((len(base), 3))
    for f in frames:
        assert (f["row"].values == base["row"].values).all(), "the versions do not carry the same rows"
        assert (f["patient"].values == base["patient"].values).all()
        assert (f["grade"].values == base["grade"].values).all()
        for j in range(3):
            acc[:, j] += 1.0 / (1.0 + np.exp(-f[f"z{j}"].to_numpy()))
    acc /= len(frames)
    base["pred"] = (acc > 0.5).sum(1)
    assert abs(qwk(base.grade.to_numpy(), base.pred.to_numpy(), 4)
               - cohen_kappa_score(base.grade, base.pred, labels=[0, 1, 2, 3], weights="quadratic")) < 1e-9
    src = ("work/eval/spine_mri/foramen/v{" + ",".join(str(v) for v in FORAMEN_VERSIONS) + "}/oof.csv")
    reader = "foramen grader (spine MRI)"
    t_all, p_all = base.grade.to_numpy(), base.pred.to_numpy()
    ov = qwk(t_all, p_all, 4)
    out = []
    for lv in LEVEL_ORDER[:5]:
        m = (base.level == LEVEL_ORDER.index(lv)).to_numpy()
        sub = base[m]
        t, p, u = sub.grade.to_numpy(), sub.pred.to_numpy(), sub.patient.to_numpy()
        site, key = lv, f"level={lv}"
        if np.unique(u).size < SMALL:
            site += " (small)"
        lo, hi = _boot_items((t, p), u, lambda t, p: qwk(t, p, 4))
        out.append(_row(reader, "foraminal stenosis QWK", "qwk", site, key, len(sub), qwk(t, p, 4),
                        lo, hi, ov, len(base), src, narrow=_narrow(t, t_all)))
    return out


def axial_rows():
    """The axial stenosis reader: out of fold, the mean of five structures' kappa, by level/structure."""
    a = pd.read_csv(AXIAL_OOF)
    assert a.structure.isin(AXIAL_STRUCTS).all() and a.level.between(0, 4).all()
    st = a.structure.map({s: i for i, s in enumerate(AXIAL_STRUCTS)}).to_numpy()
    y, p, lv, u = a.y_grade.to_numpy(), a.p_grade.to_numpy(), a.level.to_numpy(), a.patient.to_numpy()

    def mean_qwk(st_, y_, p_):
        ks = [k for k in (qwk(y_[st_ == i], p_[st_ == i], 3) for i in range(5)) if k == k]
        return float(np.mean(ks)) if ks else np.nan

    assert abs(mean_qwk(st, y, p) - np.mean([cohen_kappa_score(y[st == i], p[st == i], labels=[0, 1, 2],
                                                               weights="quadratic")
                                             for i in range(5)])) < 1e-9
    src = "work/eval/spine_mri/axial_stenosis/v2/oof.csv"
    reader = "axial stenosis reader (spine MRI)"
    line = "axial stenosis QWK (mean of five structures)"
    ov = mean_qwk(st, y, p)
    out = []
    for i, lvn in enumerate(LEVEL_ORDER[:5]):
        m = lv == i
        site, key = lvn, f"level={lvn}"
        if np.unique(u[m]).size < SMALL:
            site += " (small)"
        lo, hi = _boot_items((st[m], y[m], p[m]), u[m], lambda s_, y_, p_: mean_qwk(s_, y_, p_))
        out.append(_row(reader, line, "qwk", site, key, int(m.sum()), mean_qwk(st[m], y[m], p[m]),
                        lo, hi, ov, len(a), src, narrow=_narrow(y[m], y)))
    for i, sname in enumerate(AXIAL_STRUCTS):
        m = st == i
        site, key = f"{sname} (structure)", f"structure={sname}"
        if np.unique(u[m]).size < SMALL:
            site += " (small)"
        lo, hi = _boot_items((y[m], p[m]), u[m], lambda y_, p_: qwk(y_, p_, 3))
        out.append(_row(reader, line, "qwk", site, key, int(m.sum()), qwk(y[m], p[m], 3),
                        lo, hi, ov, len(a), src, narrow=_narrow(y[m], y)))
    return out


def rows():
    """One dict per site or subgroup of every spine-MRI reader's lines, as the module docstring says."""
    df = disc_data()
    disc, skipped = disc_rows(df)
    allrows = disc + foramen_rows() + axial_rows()
    for line, site in skipped:
        print(f"skipped (no positives to score): {line} on {site}")
    return allrows


def main():
    rs = rows()
    print(f"{len(rs)} rows; lo/hi are 95% over {B} resamples of patients at seed {SEED}")
    print(f"{'reader':<28} {'line':<44} {'site':<26} {'n':>5} {'value':>7} {'95% CI':>21} {'overall':>8}")
    for r in rs:
        print(f"{r['reader']:<28} {r['line']:<44} {r['site']:<26} {r['n']:>5} {r['value']:>7.3f}"
              f" {r['lo']:>10.3f} to {r['hi']:<10.3f} {r['overall']:>8.3f}")
    print("\nworst site of each line:")
    for line in dict.fromkeys(r["line"] for r in rs):
        sub = [r for r in rs if r["line"] == line and not r["narrow"]]
        w = min(sub, key=lambda r: r["value"])
        print(f"  {line:<50} {w['site']:<26} {w['value']:.3f} (overall {w['overall']:.3f})")


if __name__ == "__main__":
    main()