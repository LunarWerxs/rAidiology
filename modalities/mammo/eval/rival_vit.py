"""Idea 202: Takahashi et al. 2025's recipe on CMMD (J Imaging Inform Med, doi 10.1007/s10278-025-01773-3), a ViT whose attention
is masked to the breast outline at its shallow and deep layers, trained from scratch on whole pictures at 2048 x 2048.

    python rival_vit.py prepare                  box only: the 2048 x 2048 pictures (padded square, Lanczos) + the picture table
    python rival_vit.py speed                    box only: a short timing run (smoke): fold 0, 1 epoch, 256 pictures; writes the speed file
    python rival_vit.py train --version 191      box only: five folds (ours: patient, seeded), writes mammo-v191/oof.csv for
                                                 `mammo.py read --versions 191 --against 29,30`, plus oof_all.csv and a report
    python rival_vit.py selftest                 CPU, seconds, synthetic: the mask, the net's shapes, the loss weights

The paper (read at source, PMC13694632): 2,436 CMMD pictures (1,167 cancer, 215 benign, 1,054 normal breasts), three folds split
70/30 by patient, ViT (12 layers, 12 heads, width 768, patch 128, GELU) from scratch, shape-guided attention at layers 1-4 and
9-12, weighted cross-entropy (class weights from the train fold), AdamW, batch 4, lr 1e-5 cosine to 1e-6, 30 epochs, the epoch with
the lowest validation loss kept, padded square and resized to 2048 x 2048 (Lanczos). The task is cancer against NON-cancer, normal
breasts included, so it is not our cancer-against-benign line. Here: the same net and settings; the negatives are the benign
pictures and the 1,458 pictures of the unbiopsied other breasts; five folds by patient (ours, so the labelled pictures pair with
v29/v30); the lowest-validation-loss epoch is picked on 10% of the training patients (the paper picked it on the scored fold).
Not run on this PC: the box script sets JOB; without it this file refuses to train.
"""
import argparse
import json
import math
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

S = 2048
PATCH = 128
GRID = S // PATCH           # 16 x 16 = 256 tokens
FOLDS = 5
EPOCHS = 30
BATCH = 4
LR, LR_END = 1e-5, 1e-6
SHAPE_LAYERS = (0, 1, 2, 3, 8, 9, 10, 11)     # "Shallow and Deep": L1-L4 and L9-L12
FG = 8                                        # a pixel above this (of 255) is breast
VAL_SHARE = 0.10
SEED = 20261108
BUDGET_S = 3 * 3600                           # the longest the five folds may take; epochs are cut to fit it (read from the speed file)


def out_root():
    import mammo
    return mammo.OUT


def pix_path():
    return os.path.join(out_root(), "rival_%d.u8" % S)


def table_path():
    return os.path.join(out_root(), "rival_index.csv")


def speed_path():
    return os.path.join(out_root(), "rival_speed.json")


def pad_square_resize(a):
    """The paper's preprocessing: pad the shorter side with zeros to a square (centred), then Lanczos to S x S."""
    import cv2
    h, w = a.shape
    n = max(h, w)
    out = np.zeros((n, n), np.uint8)
    y0, x0 = (n - h) // 2, (n - w) // 2
    out[y0:y0 + h, x0:x0 + w] = a
    return cv2.resize(out, (S, S), interpolation=cv2.INTER_LANCZOS4)


def prep_one(job):
    import pydicom
    import mammo
    i, path = job
    return i, pad_square_resize(mammo.window_to_u8(pydicom.dcmread(os.path.join(mammo.CMMD, path))))


def build_table():
    """Every picture of a patient in the clinical table: the labelled ones (the index's label and fold) and the unbiopsied other
    breasts (label 0 = normal, fold from the patient's fold). Column 'kind': labelled or normal."""
    import pandas as pd
    import mammo
    ix = mammo.load_index()
    labels = mammo.breast_labels(mammo.read_xlsx(mammo.XLSX))
    pics = pd.DataFrame(mammo.scan_dicoms())
    lab, why = mammo.join_labels(pics.to_dict("records"), labels)
    pics["label"], pics["why"] = lab, why
    fold_of = ix.drop_duplicates("patient").set_index("patient").fold.to_dict()
    lab_df = pics[pics.label >= 0].merge(ix[["path", "fold"]], on="path", how="left")
    if lab_df.fold.isna().any():
        sys.exit("rival_vit: %d labelled pictures are missing from the index" % int(lab_df.fold.isna().sum()))
    lab_df["kind"] = "labelled"
    nor = pics[pics.why == "that side has no row in the clinical table"].copy()
    nor["label"] = 0
    nor["fold"] = [fold_of.get(p, zlib.crc32(p.encode()) % FOLDS) for p in nor.patient]
    nor["kind"] = "normal"
    t = pd.concat([lab_df, nor], ignore_index=True)[["path", "patient", "side", "view", "label", "fold", "kind"]]
    t["fold"] = t.fold.astype(int)
    return t.reset_index(drop=True)


def prepare():
    import multiprocessing as mp
    import mammo
    t = build_table()
    os.makedirs(out_root(), exist_ok=True)
    t.to_csv(table_path(), index=False)
    n = len(t)
    print("rival table: %d pictures, %d labelled, %d normal, cancer %d, benign %d"
          % (n, (t.kind == "labelled").sum(), (t.kind == "normal").sum(), ((t.kind == "labelled") & (t.label == 1)).sum(),
             ((t.kind == "labelled") & (t.label == 0)).sum()), flush=True)
    done_f = pix_path() + ".done"
    fresh = not (os.path.exists(pix_path()) and os.path.getsize(pix_path()) == n * S * S and os.path.exists(done_f))
    pix = np.memmap(pix_path(), dtype=np.uint8, mode="w+" if fresh else "r+", shape=(n, S, S))
    done = np.memmap(done_f, dtype=np.uint8, mode="w+" if fresh else "r+", shape=(n,))
    todo = [(i, p) for i, p in enumerate(t.path) if not done[i]]
    t0 = time.time()
    procs = max(2, (os.cpu_count() or 8) // 2)    # fleet box only (guard() refuses without JOB); pool-guard-ok
    with mp.Pool(procs) as pool:
        for c, (i, a) in enumerate(pool.imap_unordered(prep_one, todo, chunksize=4), 1):
            pix[i] = a
            done[i] = 1
            if c % 200 == 0:
                pix.flush(), done.flush()
                print("  %d / %d, %.0f s" % (c, len(todo), time.time() - t0), flush=True)
    pix.flush(), done.flush()
    print("rival prepare: %d of %d pictures" % (int(done.sum()), n))
    return 0 if int(done.sum()) == n else 1


# ---------------------------------------------------------------- the net

def token_mask(x):
    """x: (B, S, S) uint8 tensor. Returns (B, 1 + GRID*GRID, 1 + GRID*GRID) bool: True = may attend. A patch is breast when any of its
    pixels is above FG. Breast patches attend to breast patches; every token attends to itself; the class token (first) attends to,
    and is attended by, every token."""
    import torch
    b = (x > FG).reshape(x.shape[0], GRID, PATCH, GRID, PATCH).amax(dim=(2, 4)).reshape(x.shape[0], -1)    # (B, 256)
    t = b.shape[1]
    m = b[:, :, None] & b[:, None, :]
    eye = torch.eye(t, dtype=torch.bool, device=x.device)[None]
    m = m | eye
    full = torch.ones(x.shape[0], t + 1, t + 1, dtype=torch.bool, device=x.device)
    full[:, 1:, 1:] = m
    return full


def make_net():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, d=768, heads=12):
            super().__init__()
            self.h = heads
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x, mask):
            b, t, d = x.shape
            q, k, v = self.qkv(self.n1(x)).reshape(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else mask[:, None])
            x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
            return x + self.mlp(self.n2(x))

    class Net(nn.Module):
        def __init__(self, d=768, depth=12):
            super().__init__()
            self.embed = nn.Conv2d(1, d, PATCH, PATCH)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.pos = nn.Parameter(torch.zeros(1, GRID * GRID + 1, d))
            nn.init.trunc_normal_(self.pos, std=0.02), nn.init.trunc_normal_(self.cls, std=0.02)
            self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, 2)

        def forward(self, x):          # x: (B, S, S) uint8
            m = token_mask(x)
            z = (x[:, None].float() / 255.0 - 0.5) / 0.25
            z = self.embed(z).flatten(2).transpose(1, 2)
            z = torch.cat([self.cls.expand(z.shape[0], -1, -1), z], 1) + self.pos
            for i, blk in enumerate(self.blocks):
                z = blk(z, m if i in SHAPE_LAYERS else None)
            z = self.norm(z)[:, 0]
            return self.head(z)        # two class scores; the logit is [1] - [0]

    return Net()


def class_weights(y):
    """The paper's weights: w_negative = N_positive / N, w_positive = N_negative / N."""
    y = np.asarray(y)
    p, n = int((y == 1).sum()), int((y == 0).sum())
    return n / (n + p), p / (n + p)         # (w_pos, w_neg) ordered as classes (1, 0) -> returned as (w for class 1, w for class 0)


# ---------------------------------------------------------------- train

def predict(net, pix, rows, dev, batch=8):
    import torch
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(rows), batch):
            x = torch.from_numpy(np.stack([pix[i] for i in rows[s:s + batch]])).to(dev)
            z = net(x).float()
            out.append((z[:, 1] - z[:, 0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def val_loss(net, pix, rows, y, w, dev, batch=8):
    import torch
    import torch.nn.functional as F
    net.eval()
    tot = 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(rows), batch):
            x = torch.from_numpy(np.stack([pix[i] for i in rows[s:s + batch]])).to(dev)
            t = torch.as_tensor(y[s:s + batch], device=dev, dtype=torch.long)
            tot += float(F.cross_entropy(net(x).float(), t, weight=w, reduction="sum"))
    return tot / max(len(rows), 1)


class Loader:
    """Batches of BATCH pictures (uint8) read from the memmap by a pool of worker processes."""
    def __init__(self, pix_file, n, rows, y, seed, workers=6):
        import torch
        self.ds = _DS(pix_file, n, rows, y)
        self.dl = torch.utils.data.DataLoader(self.ds, batch_size=BATCH, shuffle=True, drop_last=True, num_workers=workers,
                                              persistent_workers=True, generator=torch.Generator().manual_seed(seed),
                                              prefetch_factor=4)

    def __iter__(self):
        return iter(self.dl)

    def __len__(self):
        return len(self.dl)


class _DS:
    def __init__(self, pix_file, n, rows, y):
        self.f, self.n, self.rows, self.y, self.m = pix_file, n, rows, y, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        import torch
        if self.m is None:
            self.m = np.memmap(self.f, dtype=np.uint8, mode="r", shape=(self.n, S, S))
        return torch.from_numpy(np.array(self.m[self.rows[k]])), int(self.y[k])


def split_val(t, fold, rng):
    """Train rows (not the fold) and a 10% validation share of their patients."""
    tr = t[t.fold != fold]
    ps = np.array(sorted(tr.patient.unique()))
    val_p = set(ps[rng.permutation(len(ps))[:max(1, int(round(VAL_SHARE * len(ps))))]])
    isv = tr.patient.isin(val_p).to_numpy()
    return tr[~isv].index.to_numpy(), tr[isv].index.to_numpy()


def train_fold(t, fold, epochs, dev, limit=None):
    import copy
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(SEED + fold)
    tr, va = split_val(t, fold, rng)
    te = t[t.fold == fold].index.to_numpy()
    if limit:
        tr, va, te = tr[:limit], va[:max(8, limit // 8)], te[:max(8, limit // 8)]
    y = t.label.to_numpy()
    wpos, wneg = class_weights(y[tr])
    w = torch.tensor([wneg, wpos], device=dev, dtype=torch.float32)
    torch.manual_seed(SEED + fold)
    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR_END)
    n = len(t)
    ld = Loader(pix_path(), n, tr, y[tr], SEED + fold)
    pix = np.memmap(pix_path(), dtype=np.uint8, mode="r", shape=(n, S, S))
    best, best_state, hist = float("inf"), None, []
    step_s = None
    for ep in range(epochs):
        net.train()
        t0, k = time.time(), 0
        for x, yy in ld:
            x, yy = x.to(dev, non_blocking=True), yy.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x).float(), yy, weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            k += 1
            if k == 8:
                torch.cuda.synchronize()
                t8 = time.time()
        torch.cuda.synchronize()
        step_s = (time.time() - t8) / max(k - 8, 1) if k > 8 else (time.time() - t0) / max(k, 1)
        sched.step()
        vl = val_loss(net, pix, va, y[va], w, dev)
        hist.append(vl)
        if vl < best:
            best, best_state = vl, copy.deepcopy({a: b.detach().clone() for a, b in net.state_dict().items()})
        print("fold %d epoch %d/%d: train %d steps %.3f s/step, val loss %.4f (best %.4f), %.0f s"
              % (fold, ep + 1, epochs, k, step_s, vl, best, time.time() - t0), flush=True)
    net.load_state_dict(best_state)
    del ld
    logit = predict(net, pix, te, dev)
    return te, logit, int(np.argmin(hist)) + 1, step_s, len(tr) // BATCH


def run_speed(dev):
    t = pd_read_table()
    te, lg, best, step_s, per_epoch = train_fold(t, 0, 1, dev, limit=256)
    full_steps = int(len(t[t.fold != 0]) * (1 - VAL_SHARE)) // BATCH
    json.dump({"step_s": step_s, "steps_per_epoch": full_steps, "smoke_test_rows": int(len(te))}, open(speed_path(), "w"))
    print("speed: %.3f s/step, %d steps per full epoch; smoke fold read %d pictures, logits finite: %s"
          % (step_s, full_steps, len(te), bool(np.isfinite(lg).all())))
    return 0


def pd_read_table():
    import pandas as pd
    return pd.read_csv(table_path(), keep_default_na=False)


def report(oof, version, d):
    """oof: frame of every picture with fold and logit. Prints the cancer-against-benign line (v29/v30's) and the paper's task."""
    import mammo
    lab = oof[oof.kind == "labelled"]
    a, lo, hi = mammo.patient_bootstrap(lab.patient, lab.label, lab.logit)
    print("RIVAL v%d, cancer vs benign, per picture (our line): %d pictures, AUROC %.4f (95%% CI %.4f to %.4f)" % (version, len(lab), a, lo, hi))
    b = lab.groupby(["patient", "side"], as_index=False).agg(label=("label", "first"), logit=("logit", "mean"))
    ba, blo, bhi = mammo.patient_bootstrap(b.patient, b.label, b.logit)
    print("RIVAL v%d, cancer vs benign, per breast: AUROC %.4f (%.4f to %.4f)" % (version, ba, blo, bhi))
    pa, plo, phi = mammo.patient_bootstrap(oof.patient, oof.label, oof.logit)
    print("RIVAL v%d, cancer vs everything else (benign + normal breasts; the paper's task), per picture: %d pictures, AUROC %.4f (%.4f to %.4f)"
          % (version, len(oof), pa, plo, phi))
    nn_ = oof[(oof.kind == "normal") | (oof.label == 1)]
    na, nlo, nhi = mammo.patient_bootstrap(nn_.patient, nn_.label, nn_.logit)
    print("RIVAL v%d, cancer vs normal breasts only: %d pictures, AUROC %.4f (%.4f to %.4f)" % (version, len(nn_), na, nlo, nhi))
    for k in range(FOLDS):
        f = oof[oof.fold == k]
        print("  fold %d: %d pictures, all-negatives AUROC %.4f" % (k, len(f), mammo.auroc(f.label, f.logit)))
    json.dump({"version": version, "labelled_picture": [a, lo, hi], "labelled_breast": [ba, blo, bhi], "paper_task": [pa, plo, phi],
               "cancer_vs_normal": [na, nlo, nhi]}, open(os.path.join(d, "rival_report.json"), "w"), indent=1)


def run_train(version, dev):
    import pandas as pd
    import mammo
    t = pd_read_table()
    sp = json.load(open(speed_path()))
    epochs = int(max(1, min(EPOCHS, BUDGET_S // (FOLDS * sp["steps_per_epoch"] * sp["step_s"] * 1.08))))
    print("rival train v%d: %d s/step x %d steps/epoch x %d folds -> %d epochs (the paper's %d%s)"
          % (version, round(sp["step_s"] * 1000), sp["steps_per_epoch"], FOLDS, epochs, EPOCHS,
             "" if epochs == EPOCHS else ", cut to fit the %d h budget" % (BUDGET_S // 3600)), flush=True)
    d = mammo.out_dir(version)
    os.makedirs(d, exist_ok=True)
    t["logit"] = np.nan
    for k in range(FOLDS):
        te, lg, best, _, _ = train_fold(t, k, epochs, dev)
        t.loc[te, "logit"] = lg
        print("fold %d done: best validation epoch %d, test fold AUROC (all negatives) %.4f"
              % (k, best, mammo.auroc(t.label[te], lg)), flush=True)
        t.to_csv(os.path.join(d, "oof_all.csv"), index=False)
    t.to_csv(os.path.join(d, "oof_all.csv"), index=False)
    lab = t[t.kind == "labelled"]
    lab[["path", "patient", "side", "label", "fold", "logit"]].to_csv(os.path.join(d, "oof.csv"), index=False)
    json.dump({"epochs": epochs, "paper_epochs": EPOCHS, "batch": BATCH, "lr": [LR, LR_END], "size": S, "patch": PATCH,
               "shape_layers": list(SHAPE_LAYERS), "pretrained": False}, open(os.path.join(d, "settings.json"), "w"))
    report(t, version, d)
    return 0


def guard():
    if not os.environ.get("JOB"):
        sys.exit("rival_vit.py trains only on a fleet box (mammo_box.sh sets JOB); never on this PC")
    import torch
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    return torch.device("cuda")


def selftest():
    import torch
    x = torch.zeros(2, S, S, dtype=torch.uint8)
    x[0, :, :1024] = 100                      # the left half is breast
    m = token_mask(x)
    assert m.shape == (2, 257, 257) and m.dtype == torch.bool
    assert m[0, 1, 2] and not m[0, 1 + 8, 2]  # breast token 1 (row 0, col 0) sees token 2; token 9 + 8 is background (col 8 of row 0)
    assert m[0, 1 + 8, 1 + 8] and m[0, 0].all() and m[0, :, 0].all()
    assert not m[1, 1, 2] and m[1, 1, 1]      # an empty picture: each token sees itself only
    assert abs(sum(class_weights([1, 1, 0, 0, 0])) - 1.0) < 1e-9 and class_weights([1, 1, 0, 0, 0]) == (0.6, 0.4)
    a = np.ones((100, 60), np.uint8) * 50
    r = None
    try:
        import cv2  # noqa: F401
        r = pad_square_resize(a)
    except ImportError:
        pass
    if r is not None:
        assert r.shape == (S, S) and r[:, 0].max() == 0 and r[S // 2, S // 2] > 0   # padded sides stay empty
    net = make_net()
    n_par = sum(p.numel() for p in net.parameters())
    assert 95e6 < n_par < 101e6, n_par
    import tempfile
    import pandas as pd
    r = np.random.default_rng(0)
    n = 600
    fr = pd.DataFrame({"patient": ["p%d" % (i // 2) for i in range(n)], "side": ["L", "R"] * (n // 2), "label": r.integers(0, 2, n),
                       "fold": [(i // 2) % FOLDS for i in range(n)], "kind": ["labelled"] * 400 + ["normal"] * 200})
    fr.loc[fr.kind == "normal", "label"] = 0
    fr["logit"] = fr.label * 0.5 + r.normal(size=n)
    with tempfile.TemporaryDirectory() as d:
        report(fr, 0, d)
        assert os.path.exists(os.path.join(d, "rival_report.json"))
    print("selftest ok: mask, weights, padding, net with %.1f M parameters" % (n_par / 1e6))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "speed", "train", "selftest"])
    ap.add_argument("--version", type=int, default=191)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "prepare":
        guard()
        return prepare()
    dev = guard()
    return run_speed(dev) if a.cmd == "speed" else run_train(a.version, dev)


if __name__ == "__main__":
    sys.exit(main())
