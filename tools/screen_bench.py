"""Feature bench: the practice ground for ideas that change only a model's last layers. One tool, one core, a plug-in per
scan type (mammo, lung, ...). Thousands of tiny tests, seconds each, on CPU; only an idea that survives goes on to a full run.

How it works
  1. ONE extraction pass (a screen job on the AWS fleet, or the build box's CPU) runs the current model over every
     DEVELOPMENT picture once and saves a feature cache (a folder, never in git):
        meta.csv     one row per picture (the plug-in names the columns: label, patient, unit, view, fold)
        emb.npy      (N, C) float32, the pooled embedding
        cells.npy    (N, K, C) float16, the last feature map's cells (optional)
        extraction.json  {pictures, seconds, where, gpu_usd}
     Each picture's features come from the net of the fold that held it out, so no net saw its own picture.
  2. A test = one head config trained on the cached features, five folds by patient (the fold column the full runs used),
     out-of-fold scores, scored per unit (a breast, a scan) by the full runs' own bar: a paired patient bootstrap against the
     bench's own default head, 95% range, low end above 0.
  3. A candidate must clear the bar on the SEARCH half and then again on the LOCKED half (data/screen/split.json, the same
     patient half screen_engine uses). Nothing is tuned on the locked half.

Scan-type plug-in: a module tools/bench_scan_<name>.py with
     NAME          "mammo"
     LINE          the full runs' reference number (shown, never used to rank)
     def load(cache_dir) -> dict with arrays emb, cells (or None), y, patient, unit, view, fold  (all length N)
     def calibration() -> list of {idea, title, full_verdict, full_delta, control: cfg, candidate: cfg, level: "unit"|"picture"}
                          (optional; configs are dicts of the keys in DEFAULT)
     def synthetic(seed) -> same dict as load() (optional, selftest only)
  The core holds nothing specific to a scan type. Scorers (auroc, paired_bootstrap) are imported from
  modalities/mammo/eval/mammo.py, the one owner of the full runs' bar; they are generic.

CALIBRATION RULE (written before any scoring, 2026-11-08): a bench config is a "kept" verdict when the paired patient
bootstrap (2000 resamples, the full runs' bar) 95% range of candidate-minus-control AUROC over ALL development patients has
its low end above 0; otherwise "not_kept". Agreement is counted against the registry's bar: 80% of winners kept, 80% of
losers cut, rank agreement (Spearman of bench delta against full delta) >= 0.6. Calibration is recorded with ok false unless
all three clear on the ideas the bench can express. No slice is chosen after scoring.

Heavy runs go on the build box:  python ~/.claude/tools/hnode.py run -- "python tools/screen_bench.py round --scan mammo ..."
  python tools/screen_bench.py --selftest                       (synthetic data, numeric; the data never ranks anything)
  python tools/screen_bench.py calibrate --scan S --cache DIR --out FILE
  python tools/screen_bench.py round --scan S --cache DIR --n 1000 --workers 16 --out FILE
"""
import argparse
import hashlib
import importlib
import itertools
import json
import multiprocessing as mp
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import numpy as np

SEED = 20261108
BOOT = 2000
DEFAULT = {
    "pool": "mean",        # mean | max | meanmax | top8 | attn      (cells -> picture vector)
    "view": "score",       # score: the unit's pictures' scores are averaged | feat: the unit's pictures' vectors are averaged first
    "loss": "bce",         # bce | focal
    "pos_weight": 1.0,
    "smooth": 0.0,         # label smoothing
    "width": 0,            # 0: linear head; else one hidden layer
    "mixup": 0.0,          # feature-space mixup alpha (0 off)
    "temp": 1.0,           # logits are divided by this inside the loss
    "wd": 1e-3,
    "lr": 1e-2,
    "epochs": 200,
    "dropout": 0.0,
}
FIELDS = ("emb", "y", "patient", "unit", "view", "fold")


# ------------------------------------------------------------------ owner imports and the locked half
def scorers():
    """(auroc, paired_bootstrap) from the owner, modalities/mammo/eval/mammo.py; imported, never copied."""
    from modalities.mammo.eval import mammo
    return mammo.auroc, mammo.paired_bootstrap


def locked(patient):
    """True when the patient is in the LOCKED half: screen_engine's rule and seed, data/screen/split.json."""
    import screen_engine
    return screen_engine.locked(patient, json.load(open(os.path.join(ROOT, "data", "screen", "split.json")))["seed"])


def plugin(name):
    return importlib.import_module("bench_scan_%s" % name)


# ------------------------------------------------------------------ cache
class Dequant:
    """cells[idx] -> float32 (len(idx), K, C) from uint8 codes and a per-channel scale."""

    def __init__(self, q, scale):
        self.q, self.scale = q, scale.astype(np.float32)

    def __len__(self):
        return len(self.q)

    def __getitem__(self, idx):
        return np.asarray(self.q[idx], np.float32) * self.scale


def load_cache_arrays(cache_dir, meta_cols):
    """Reads emb.npy, cells.npy (if there) and meta.csv; meta_cols maps FIELDS to the csv column names."""
    import csv
    for part in os.path.normpath(cache_dir).split(os.sep):
        if any(w in part.lower() for w in ("test", "holdout", "final")):
            raise SystemExit("refused: %s names a test set; the bench reads development pictures only" % cache_dir)
    with open(os.path.join(cache_dir, "meta.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep = os.path.join(cache_dir, "emb.npy")
    ds = {"emb": np.load(ep).astype(np.float32) if os.path.exists(ep) else None}
    cp = os.path.join(cache_dir, "cells.npy")
    if os.path.exists(os.path.join(cache_dir, "emb-0.npy")):
        # per-net cache: net k (the net of fold k) read every picture; a head for fold k is trained on net k's features
        ks = sorted(int(f[4:-4]) for f in os.listdir(cache_dir) if f.startswith("emb-") and f.endswith(".npy"))
        ds["emb_f"] = {k: np.load(os.path.join(cache_dir, "emb-%d.npy" % k)).astype(np.float32) for k in ks}
        ds["cells_f"] = {k: Dequant(np.load(os.path.join(cache_dir, "cells-%d.npy" % k), mmap_mode="r"),
                                    np.load(os.path.join(cache_dir, "scale-%d.npy" % k))) for k in ks}
        ds["emb"], ds["cells"] = ds["emb_f"][ks[0]], ds["cells_f"][ks[0]]
        cp = None
    q8 = os.path.join(cache_dir, "cells_u8.npy")
    if cp is None:
        pass
    elif os.path.exists(q8):       # cells stored as uint8 with one scale per channel (the box carries at most 256 MB)
        ds["cells"] = Dequant(np.load(q8, mmap_mode="r"), np.load(os.path.join(cache_dir, "cells_scale.npy")))
    else:
        ds["cells"] = np.load(cp, mmap_mode="r") if os.path.exists(cp) else None
    for k in ("y", "patient", "unit", "view", "fold"):
        col = [r[meta_cols[k]] for r in rows]
        ds[k] = np.array(col, dtype=int) if k in ("y", "fold") else np.array(col)
    return ds


def check(ds):
    n = len(ds["emb"])
    for k in FIELDS:
        assert len(ds[k]) == n, "field %s has %d rows, emb has %d" % (k, len(ds[k]), n)
    return ds


# ------------------------------------------------------------------ the head trainer
def vectors(ds, cfg, idx, att=None):
    """(len(idx), D) picture vectors for cfg['pool'] (not attn)."""
    p = cfg["pool"]
    if p == "mean":
        return ds["emb"][idx]
    cells = np.asarray(ds["cells"][idx], dtype=np.float32)
    if p == "max":
        return cells.max(axis=1)
    if p == "meanmax":
        return np.concatenate([ds["emb"][idx], cells.max(axis=1)], axis=1)
    if p == "top8":
        k = min(8, cells.shape[1])
        return np.sort(cells, axis=1)[:, -k:, :].mean(axis=1)
    raise ValueError("pool " + p)


_VEC = {}


def for_fold(ds, f):
    """ds as net f sees it: the shared features, or net f's own when the cache holds one per net."""
    if "emb_f" in ds:
        return dict(ds, emb=ds["emb_f"][f], cells=ds["cells_f"][f])
    return ds


def pooled(ds, cfg, f=None):
    """All pictures' vectors for cfg (cached per fold and pool, per process)."""
    key = (id(ds), f, cfg["pool"])
    if key not in _VEC:
        sub = for_fold(ds, f)
        _VEC[key] = vectors(sub, cfg, np.arange(len(sub["emb"])))
    return _VEC[key]


def unit_mean(ds, X):
    """Each picture's row replaced by the mean over its unit's pictures."""
    u = ds["unit"]
    names, inv = np.unique(u, return_inverse=True)
    s = np.zeros((len(names),) + X.shape[1:], np.float64)
    np.add.at(s, inv, X)
    c = np.bincount(inv).astype(np.float64)
    return (s / c.reshape((-1,) + (1,) * (X.ndim - 1)))[inv].astype(np.float32)


def fit_predict(Xtr, ytr, Xte, cfg, seed, cells_tr=None, cells_te=None):
    """Trains one head (full batch Adam) and returns logits for Xte."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(1)   # one thread per test: tests run side by side, one per core
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    if cfg["pool"] == "attn":
        return fit_predict_attn(cells_tr, ytr, cells_te, cfg, seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32))
    B = torch.from_numpy(((Xte - mu) / sd).astype(np.float32))
    y = torch.from_numpy(ytr.astype(np.float32))
    d = A.shape[1]
    w = int(cfg["width"])
    net = nn.Linear(d, 1) if w == 0 else nn.Sequential(nn.Linear(d, w), nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(w, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    pw = torch.tensor(float(cfg["pos_weight"]))
    for _ in range(int(cfg["epochs"])):
        net.train()
        xb, yb = A, y
        if cfg["mixup"] > 0:
            lam = float(gen.beta(cfg["mixup"], cfg["mixup"]))
            perm = torch.from_numpy(gen.permutation(len(A)))
            xb, yb = lam * A + (1 - lam) * A[perm], lam * y + (1 - lam) * y[perm]
        if cfg["smooth"] > 0:
            yb = yb * (1 - cfg["smooth"]) + cfg["smooth"] / 2
        z = net(xb).squeeze(1) / cfg["temp"]
        per = F.binary_cross_entropy_with_logits(z, yb, reduction="none")
        if cfg["loss"] == "focal":
            p = torch.sigmoid(z)
            pt = p * yb + (1 - p) * (1 - yb)
            per = per * (1 - pt) ** 2
        wt = 1 + (pw - 1) * yb
        loss = (per * wt).sum() / wt.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(B).squeeze(1).numpy()


def fit_predict_attn(Ctr, ytr, Cte, cfg, seed):
    """Gated attention pooling over the cells (idea 56's pooling) trained on the frozen cells: minibatch, few epochs."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed)
    C = Ctr.shape[2]
    mu = Ctr.reshape(-1, C).mean(0)
    sd = Ctr.reshape(-1, C).std(0) + 1e-6
    A = torch.from_numpy(((Ctr - mu) / sd).astype(np.float32))
    B = torch.from_numpy(((Cte - mu) / sd).astype(np.float32))
    y = torch.from_numpy(ytr.astype(np.float32))

    class Att(nn.Module):
        def __init__(self):
            super().__init__()
            self.v, self.u, self.w = nn.Linear(C, 64), nn.Linear(C, 64), nn.Linear(64, 1)
            nn.init.zeros_(self.w.weight)
            nn.init.zeros_(self.w.bias)
            self.head = nn.Linear(C, 1)

        def forward(self, x):
            a = torch.softmax(self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x))).squeeze(-1), dim=1)
            return self.head((x * a.unsqueeze(-1)).sum(1)).squeeze(1)
    net = Att()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"] / 5, weight_decay=cfg["wd"])
    n, bs = len(A), 256
    g = torch.Generator().manual_seed(seed)
    for _ in range(max(3, int(cfg["epochs"]) // 10)):
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs]
            loss = F.binary_cross_entropy_with_logits(net(A[b]) / cfg["temp"], y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(B[a:a + 512]) for a in range(0, len(B), 512)]).numpy()


def run_config(ds, cfg, seed=SEED):
    """Out-of-fold picture logits for one config: for each fold, a head trained on that fold's net's features of the other folds'
    pictures (by the plug-in's fold column), scored on the fold's own held-out pictures."""
    cfg = dict(DEFAULT, **cfg)
    out = np.zeros(len(ds["y"]), np.float32)
    for f in sorted(set(ds["fold"].tolist())):
        te, tr = np.nonzero(ds["fold"] == f)[0], np.nonzero(ds["fold"] != f)[0]
        if cfg["pool"] == "attn":
            C = for_fold(ds, f)["cells"]
            out[te] = fit_predict(None, ds["y"][tr], None, cfg, seed + f, np.asarray(C[tr], np.float32), np.asarray(C[te], np.float32))
            continue
        X = pooled(ds, cfg, f)
        if cfg["view"] == "feat":
            X = unit_mean(ds, X)
        out[te] = fit_predict(X[tr], ds["y"][tr], X[te], cfg, seed + f)
    return out


# ------------------------------------------------------------------ scoring
def at_level(ds, s, level, rows=None):
    """(y, patient, score) at 'unit' (the mean of a unit's picture scores) or 'picture' level; rows: a boolean mask of pictures."""
    if level == "picture":
        m = np.ones(len(s), bool) if rows is None else rows
        return ds["y"][m], ds["patient"][m], s[m]
    m = np.ones(len(s), bool) if rows is None else rows
    u = ds["unit"][m]
    names, first, inv = np.unique(u, return_index=True, return_inverse=True)
    tot = np.zeros(len(names))
    np.add.at(tot, inv, s[m])
    return ds["y"][m][first], ds["patient"][m][first], tot / np.bincount(inv)


def broadcast(ds, s):
    """Each picture's score replaced by its unit's mean score."""
    return unit_mean(ds, s.astype(np.float64)).astype(np.float32)


def compare(ds, control, cand, level="unit", rows=None, boot=BOOT):
    """(delta, lo, hi) of cand minus control AUROC, paired patient bootstrap (the full runs' bar)."""
    auroc, pb = scorers()
    y, p, a = at_level(ds, cand, level, rows)
    _, _, b = at_level(ds, control, level, rows)
    return pb(p, y, a, b, n=boot)


def halves(ds):
    lk = np.array([locked(p) for p in ds["patient"]])
    return ~lk, lk


def judge(ds, control, cand, search_rows, locked_rows):
    """One variant against the control: search delta and range; the locked half only when the search half cleared the bar."""
    d, lo, hi = compare(ds, control, cand, "unit", search_rows, boot=BOOT) if _quick(ds, control, cand, search_rows) else \
        (_delta(ds, control, cand, search_rows), None, None)
    r = {"search_delta": round(float(d), 5), "search_lo": None if lo is None else round(float(lo), 5),
         "search_hi": None if hi is None else round(float(hi), 5), "beats": bool(d > 0)}
    r["pass_search"] = bool(lo is not None and lo > 0)
    r["locked_delta"] = r["locked_lo"] = r["locked_hi"] = None
    r["survives"] = False
    if r["pass_search"]:
        d2, l2, h2 = compare(ds, control, cand, "unit", locked_rows)
        r.update(locked_delta=round(float(d2), 5), locked_lo=round(float(l2), 5), locked_hi=round(float(h2), 5),
                 survives=bool(l2 > 0))
    return r


def _delta(ds, control, cand, rows):
    auroc, _ = scorers()
    y, _, a = at_level(ds, cand, "unit", rows)
    _, _, b = at_level(ds, control, "unit", rows)
    return auroc(y, a) - auroc(y, b)


def _quick(ds, control, cand, rows):
    """The bootstrap only runs for a variant whose point delta is above 0 (a negative point delta cannot have a low end above 0)."""
    return _delta(ds, control, cand, rows) > 0


# ------------------------------------------------------------------ grid
GRID = {
    "pool": ["mean", "max", "meanmax", "top8"],
    "view": ["score", "feat"],
    "loss": ["bce", "focal"],
    "pos_weight": [1.0, 1.5, 3.0],
    "smooth": [0.0, 0.1],
    "width": [0, 32, 128],
    "mixup": [0.0, 0.4],
    "temp": [1.0, 2.0],
}


def grid_configs(n, seed=SEED, grid=None):
    grid = grid or GRID
    keys = sorted(grid)
    allc = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]
    allc = [c for c in allc if c != {k: DEFAULT[k] for k in keys}]
    random.Random(seed).shuffle(allc)
    return allc[:n]


_DS = None


def _init(plug, cache):
    global _DS
    import torch
    torch.set_num_threads(1)
    _DS = check(plugin(plug).load(cache))


def _one(cfg):
    t = time.time()
    s = run_config(_DS, cfg)
    return cfg, s, time.time() - t


def run_many(plug, cache, cfgs, workers):
    """[(cfg, oof, seconds)] over a process pool (fork); one worker runs inline."""
    if workers <= 1:
        _init(plug, cache)
        return [_one(c) for c in cfgs]
    with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(plug, cache)) as p:
        return list(p.imap(_one, cfgs, chunksize=2))


def do_round(plug, cache, n, workers):
    ds = check(plugin(plug).load(cache))
    s_rows, l_rows = halves(ds)
    t0 = time.time()
    base_s = run_config(ds, {})
    res = run_many(plug, cache, grid_configs(n), workers)
    judged = []
    for cfg, s, sec in res:
        j = judge(ds, base_s, s, s_rows, l_rows)
        j.update(cfg=cfg, test_seconds=round(sec, 3))
        judged.append(j)
    wall = time.time() - t0
    secs = sorted(j["test_seconds"] for j in judged)
    top = sorted([j for j in judged if j["search_lo"] is not None], key=lambda j: -j["search_lo"])[:5]
    return {
        "tests_run": len(judged), "wall_seconds": round(wall, 1), "workers": workers,
        "tests_per_hour": round(len(judged) / wall * 3600, 1),
        "median_test_seconds": secs[len(secs) // 2],
        "beat_line_search": sum(j["beats"] for j in judged),
        "pass_search": sum(j["pass_search"] for j in judged),
        "survivors_locked": sum(j["survives"] for j in judged),
        "baseline_unit_auroc": round(float(scorers()[0](*[at_level(ds, base_s, "unit")[i] for i in (0, 2)])), 4),
        "candidates_top": top,
        "survivor_list": [j for j in judged if j["survives"]],
        "note": "variants were drawn from one grid and every one counted; with this many tests some passes are luck, which is "
                "why the locked half and a full run decide, not this list",
    }, judged


# ------------------------------------------------------------------ calibration
def do_baseline(plug, cache):
    """The control head is chosen on ITS OWN out-of-fold unit AUROC (never on a candidate's delta): a small grid over the
    default head's lr, weight decay and epochs. A control tuned up makes the bar stricter, not looser."""
    ds = check(plugin(plug).load(cache))
    auroc, _ = scorers()
    out = []
    for lr, wd, ep in itertools.product([1e-3, 3e-3, 1e-2], [1e-3, 1e-1, 1.0], [30, 60, 200]):
        s = run_config(ds, {"lr": lr, "wd": wd, "epochs": ep})
        y, _, u = at_level(ds, s, "unit")
        out.append({"lr": lr, "wd": wd, "epochs": ep, "unit_auroc": round(float(auroc(y, u)), 4)})
    return sorted(out, key=lambda r: -r["unit_auroc"])


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def do_calibrate(plug, cache):
    P = plugin(plug)
    ds = check(P.load(cache))
    rows = []
    for c in P.calibration():
        t = time.time()
        lvl = c.get("level", "unit")
        a = run_config(ds, c["control"])
        b = run_config(ds, c["candidate"])
        if c.get("broadcast_candidate"):
            b = broadcast(ds, b)
        d, lo, hi = compare(ds, a, b, lvl)
        rows.append({"idea": c["idea"], "full_verdict": c["full_verdict"], "full_delta": c["full_delta"],
                     "bench_verdict": "kept" if lo > 0 else "not_kept", "bench_delta": round(float(d), 5),
                     "bench_lo": round(float(lo), 5), "bench_hi": round(float(hi), 5), "level": lvl,
                     "how": c.get("how"), "seconds": round(time.time() - t, 1)})
    w = [r for r in rows if r["full_verdict"] == "kept"]
    l = [r for r in rows if r["full_verdict"] != "kept"]
    kept = sum(r["bench_verdict"] == "kept" for r in w)
    cut = sum(r["bench_verdict"] == "not_kept" for r in l)
    rho = spearman([r["full_delta"] for r in rows], [r["bench_delta"] for r in rows])
    summ = {"winners": len(w), "winners_kept": kept, "losers": len(l), "losers_cut": cut, "rank_agreement": round(rho, 3)}
    summ["ok"] = bool(w and l and kept / len(w) >= 0.8 and cut / len(l) >= 0.8 and rho >= 0.6)
    return rows, summ


# ------------------------------------------------------------------ selftest
def synthetic_ds(seed=1):
    r = np.random.default_rng(seed)
    n_pat, C, K = 300, 16, 12
    pat = np.repeat(np.arange(n_pat), 4)
    side = np.tile([0, 0, 1, 1], n_pat)
    view = np.tile([0, 1, 0, 1], n_pat)
    lab = (r.random(n_pat * 2) < 0.4).astype(int)
    y = lab[pat * 2 + side]
    cells = r.normal(size=(len(pat), K, C)).astype(np.float32)
    cells[:, 0, 0] += 3.5 * y                      # the signal sits in ONE cell: max pooling should beat mean pooling
    return {"emb": cells.mean(1), "cells": cells.astype(np.float16), "y": y, "patient": np.array(["P%d" % p for p in pat]),
            "unit": np.array(["P%d_%d" % (p, s) for p, s in zip(pat, side)]), "view": view,
            "fold": (pat % 5)}


def selftest():
    ds = check(synthetic_ds())
    auroc, pb = scorers()
    base = run_config(ds, {})
    mx = run_config(ds, {"pool": "max"})
    d, lo, hi = compare(ds, base, mx)
    assert d > 0 and lo > 0, ("max pooling should win on a one-cell signal", d, lo, hi)
    # per-net features: each fold's net has its own feature space (a random rotation here); a head must be trained within one net
    rg = np.random.default_rng(5)
    rots = {f: np.linalg.qr(rg.normal(size=(16, 16)))[0].astype(np.float32) for f in range(5)}
    ds2 = dict(ds, emb_f={f: ds["emb"] @ rots[f] for f in rots}, cells_f={f: (ds["cells"].astype(np.float32) @ rots[f]) for f in rots})
    a1 = scorers()[0](*[at_level(ds, base, "unit")[i] for i in (0, 2)])
    b2 = run_config(ds2, {})
    a2 = scorers()[0](*[at_level(ds2, b2, "unit")[i] for i in (0, 2)])
    assert abs(a1 - a2) < 0.03, ("per-net features must score as the shared ones do", a1, a2)
    nop = run_config(ds, {"dropout": 0.3})   # dropout is unused by a linear head: a no-op must not pass
    d2, lo2, _ = compare(ds, base, nop)
    assert not (lo2 > 0), "a no-op config must not clear the bar"
    assert abs(run_config(ds, {}) - base).max() == 0, "a config must be repeatable"
    cfgs = grid_configs(20)
    assert len(cfgs) == 20 and all(c != {} for c in cfgs)
    assert abs(float(auroc(np.array([1, 0, 1, 0]), np.array([.9, .1, .8, .2]))) - 1) < 1e-12
    b, c = unit_mean(ds, base), None
    assert np.allclose(b[:2], b[:2].mean())  # first two pictures share a breast
    t = time.time()
    for _ in range(3):
        run_config(ds, {"width": 32})
    print("selftest ok: max-pool delta %.3f [%.3f, %.3f]; %.2fs per test" % (d, lo, hi, (time.time() - t) / 3))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("baseline")
    b.add_argument("--scan", required=True)
    b.add_argument("--cache", required=True)
    for nm in ("calibrate", "round"):
        s = sub.add_parser(nm)
        s.add_argument("--scan", required=True)
        s.add_argument("--cache", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--n", type=int, default=1000)
        s.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == "baseline":
        for r in do_baseline(a.scan, a.cache)[:27]:
            print(json.dumps(r))
        return 0
    if a.cmd == "calibrate":
        rows, summ = do_calibrate(a.scan, a.cache)
        json.dump({"calibration": rows, "summary": summ}, open(a.out, "w"), indent=1)
        print(json.dumps(summ))
        return 0
    if a.cmd == "round":
        res, judged = do_round(a.scan, a.cache, a.n, a.workers)
        json.dump(res, open(a.out, "w"), indent=1)
        json.dump(judged, open(a.out + ".all.json", "w"))
        print(json.dumps({k: v for k, v in res.items() if k not in ("candidates_top", "survivor_list")}))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
