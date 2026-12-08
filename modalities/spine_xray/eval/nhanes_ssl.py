"""NHANES II lumbar films as a self-taught start for the spine corner trunk (README idea 157: corners 73.2 against 76.75).

The set: Datasets/public/nhanes2-lumbar-xray, 7,408 lateral lumbar films from the US National Center for Health Statistics'
Second National Health and Nutrition Examination Survey (1976 to 1980), one 16-bit TIFF per participant, named L<SEQN>.tiff
(the survey's participant number; nothing else is read from the name). The films are about 2048 x 2487 and 6.7 MB each.
Terms (LICENSING.md, the NHANES II row, about line 699): NCHS terms, statistical reporting and analysis only; no attempt to
learn identity; no linking; no study of disclosure protections; training a model is taken as statistical analysis; no
participant number joined to other data. This module keeps to that: it trains on the pictures, reads no labels, joins
nothing and never opens the vertebra-mask pickles (LICENSING.md, about line 700).

Steps (python nhanes_ssl.py <command>):
  pool      every film, windowed and fitted to the corner trunk's input (corners SETTINGS height x width, aspect kept,
            centred, black-padded, as buu._fit does for the corner cache), into one uint8 .npy memmap with a .json of the
            file names in the same order
  bench     a few SimSiam steps on the pool, to time an epoch and see how many epochs fit an hour
  train     SimSiam on the corner trunk (corners' stem and five levels, the keys trunk.stem.* and trunk.enc.* that
            corners.load_trunk_init reads), resumable per epoch, saves paths.WORK/eval/spine_xray/nhanes-ssl-v<N>/trunk.pt
  selftest  CPU only, synthetic films: the window, the cache shape, two SimSiam steps on a tiny trunk, the saved keys
            loading through corners.load_trunk_init

Sources for the reused parts: simsiam (modalities/chest_xray/eval/simsiam.py) make_views, build_heads, simsiam_loss,
z_spread, train_step, features, save_trunk, fingerprint_of, Model.train and Model.optimiser, its X-ray window (_xray().scaled)
and its COLLAPSE_BELOW; corners.UNet and corners.load_trunk_init; buu._fit and buu.cache_path.
"""

import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "modalities", "chest_xray", "eval"))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from core import paths  # noqa: E402
import buu  # noqa: E402
import corners  # noqa: E402
import simsiam  # noqa: E402

SRC = os.path.join(paths.DATASETS, "public", "nhanes2-lumbar-xray")
HEIGHT, WIDTH = corners.SETTINGS["height"], corners.SETTINGS["width"]   # the LA corner trunk's input: 512 x 384
WIDTHS = corners.SETTINGS["widths"]                                     # [32, 48, 96, 160, 256]
VIEW = simsiam.VIEW              # the SimSiam views' side, as the chest pretraining (256)
BATCH = 64                       # whole batches only, drop-last as simsiam.fit_ssl
SEED = 20261013
FILM_COUNT = 7408                # the set's films, checked by the pool's report only (LICENSING.md row)


def out_dir(version):
    return os.path.join(paths.WORK, "eval", "spine_xray", "nhanes-ssl-v%d" % version)


def cache_base():
    """The cache's path without its extension: the same name buu.cache_path gives a view, with the .npy and .json next to it."""
    return buu.cache_path("nhanes", HEIGHT, WIDTH)[:-len(".npz")]


# ---------------------------------------------------------------- the pool

def window8(arr):
    """A 16-bit film to uint8 with simsiam's X-ray window (xray prepare.scaled: the 0.5th to 99.5th percentiles of the pixels
    above the dark border floor, to 0..255), so the film border does not set the scale. Clipped, not wrapped."""
    return np.clip(simsiam._xray().scaled(arr), 0, 255).astype(np.uint8)


def film_canvas(path):
    """One film as a HEIGHT x WIDTH uint8 canvas. The window runs before buu._fit: its convert('L') would clip above 255."""
    from PIL import Image
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    canvas, _scale, _offset, _size = buu._fit(Image.fromarray(window8(arr), mode="L"), HEIGHT, WIDTH)
    return canvas


def build_cache(src=SRC, base=None):
    """Every readable .tiff at the top of src (one level, sorted by name) into base.npy, with base.json holding the names in
    the same order. Written as a memmap so the 7,408 canvases (about 1.5 GB) never sit in memory at once. Reads 46.2 GB from
    src. A film that cannot be read is left out and named, so the names hold exactly the films the cache holds (2026-10-13:
    L00452.tiff is an empty file, a download that never finished, and its PIL error stopped the whole pool)."""
    base = base or cache_base()
    names = sorted(e.name for e in os.scandir(src) if e.is_file() and e.name.lower().endswith(".tiff"))
    if not names:
        sys.exit("no .tiff films at the top of %s" % src)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    pix = np.lib.format.open_memmap(base + ".npy", mode="w+", dtype=np.uint8, shape=(len(names), HEIGHT, WIDTH))
    kept, failed = [], []
    for k, name in enumerate(names):
        try:
            pix[len(kept)] = film_canvas(os.path.join(src, name))
        except Exception as e:  # noqa: BLE001  an unreadable film is left out and reported, not fatal
            failed.append((name, repr(e)))
        else:
            kept.append(name)
        if (k + 1) % 250 == 0:
            print("  pool: %d / %d films" % (k + 1, len(names)), flush=True)
    pix.flush()
    part = base + ".part.npy"
    if failed:      # the rows past len(kept) were never written: copy the kept ones into a cache of their own size
        out = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(len(kept), HEIGHT, WIDTH))
        for i in range(0, len(kept), 256):
            j = min(i + 256, len(kept))
            out[i:j] = pix[i:j]
        out.flush()
        del out
    del pix
    if failed:
        os.replace(part, base + ".npy")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(kept, f)
    print("pool: %d films -> %s.npy (%d are the set's %d; %d could not be read)"
          % (len(kept), base, len(kept), FILM_COUNT, len(failed)))
    for name, err in failed[:10]:
        print("  left out %s: %s" % (name, err))
    return base


def pool(base=None):
    """The cache as a read-only memmap and the file names; builds it when it is not there yet."""
    base = base or cache_base()
    if not os.path.exists(base + ".json"):
        build_cache(SRC, base)
    with open(base + ".json", encoding="utf-8") as f:
        names = json.load(f)
    pix = np.load(base + ".npy", mmap_mode="r")
    if pix.shape != (len(names), HEIGHT, WIDTH):
        sys.exit("%s.npy is %s, the names say %d films of %dx%d" % (base, pix.shape, len(names), HEIGHT, WIDTH))
    return pix, names


# ---------------------------------------------------------------- the trunk

class Encoder(nn.Module):
    """corners.UNet's stem and five encoder levels, built by corners.UNet itself so the names match (stem.*, enc.*) and every
    tensor copies into corners (corners.load_trunk_init: 66 at five levels). Level 0 at half the canvas, each next one
    after a 2 x 2 max pool, as UNet.forward runs them. (The chest trunk's layout, which load_chest_init maps, lacks level
    0's second convolution, so a trunk saved that way would leave a fresh convolution between its levels 0 and 1.)"""

    def __init__(self, widths):
        super().__init__()
        u = corners.UNet(widths, 1)
        self.stem, self.enc = u.stem, u.enc

    def forward(self, x):
        h = self.enc[0](self.stem(x))
        for blk in self.enc[1:]:
            h = blk(F.max_pool2d(h, 2))
        return h


class Trunk(nn.Module):
    """The corner encoder under the name simsiam.features reads (net.trunk); its last level's mean is the SimSiam feature.
    Saved keys are trunk.stem.* and trunk.enc.*."""

    def __init__(self, widths):
        super().__init__()
        self.trunk = Encoder(widths)
        self.channels_last = False


class Model(simsiam.Model):
    """simsiam.Model with the corner trunk in place of the chest reader's net; its train() and optimiser() are simsiam's."""

    def __init__(self, widths, dev):
        self.net = Trunk(widths).to(dev)
        self.proj, self.pred = simsiam.build_heads(widths[-1])
        self.proj, self.pred = self.proj.to(dev), self.pred.to(dev)


# ---------------------------------------------------------------- training

def _mean_sd(pix, sample=512):
    """The pool's mean and sd on 0..1, from a fixed sample of films (simsiam.mean_sd's job, on this pool)."""
    rows = np.sort(np.random.default_rng(SEED).permutation(len(pix))[:sample])
    x = np.asarray(pix[rows], dtype=np.float32) / 255.0
    return float(x.mean()), float(x.std())


def train(version, epochs, until=None, batch=BATCH, pool_path=None, out=None, widths=None, dev=None, collapse_check=True,
          say=print):
    """Trains (or continues from out/state.pt) up to epoch min(until, epochs). Each epoch's order and random generator are
    seeded from its number, so a stop at an epoch's end resumes exactly. Returns the last epoch's info."""
    base = pool_path or cache_base()
    pix = np.load(base + ".npy", mmap_mode="r")
    widths = widths or WIDTHS
    dev = dev or corners._device()
    out = out or out_dir(version)
    os.makedirs(out, exist_ok=True)
    state_path = os.path.join(out, "state.pt")
    until = epochs if until is None else min(until, epochs)
    n = len(pix)
    steps_ep = n // batch
    assert steps_ep >= 1, "the pool (%d) is smaller than one batch (%d)" % (n, batch)
    total_steps = epochs * steps_ep
    fp = simsiam.fingerprint_of(version, epochs, batch, base + ".npy")
    torch.manual_seed(SEED)
    mean, sd = _mean_sd(pix)
    m = Model(widths, dev)
    opt, lr_base = m.optimiser(batch)
    done_ep, info = 0, {"epoch": 0, "loss": float("nan"), "z_std": float("nan"), "collapsed": False, "finished": False}
    if os.path.exists(state_path):
        ck = torch.load(state_path, map_location="cpu", weights_only=False)
        if ck.get("fingerprint") != fp:
            sys.exit("%s was written by a different run (version, epochs, batch, pool or recipe differ); move it away to start again"
                     % state_path)
        m.net.load_state_dict(ck["net"]), m.proj.load_state_dict(ck["proj"]), m.pred.load_state_dict(ck["pred"])
        opt.load_state_dict(ck["opt"])
        done_ep = ck["epoch"]
        say("resumed from %s: %d epochs done" % (state_path, done_ep))
    for ep in range(done_ep + 1, until + 1):
        m.train()
        t0 = time.time()
        order = np.random.default_rng(SEED + ep).permutation(n)
        g = torch.Generator(device=dev).manual_seed(SEED + ep)
        tot = torch.zeros(2, dtype=torch.float64, device=dev)
        for b in range(steps_ep):
            rows = np.sort(order[b * batch:(b + 1) * batch])
            x = torch.from_numpy(np.ascontiguousarray(pix[rows])).to(dev)
            step = (ep - 1) * steps_ep + b
            loss, zs = simsiam.train_step(m, opt, lr_base, step, total_steps, x, g, mean, sd, False, HEIGHT, VIEW)
            tot += torch.stack([loss.double(), zs.double()])
        loss_e, z_e = (tot / steps_ep).tolist()
        info.update(epoch=ep, loss=loss_e, z_std=z_e)
        say("  epoch %2d  loss %.4f  z_std %.5f (healthy %.5f)  %.0f s" % (ep, loss_e, z_e, 1 / np.sqrt(simsiam.PROJ_DIM), time.time() - t0))
        torch.save({"net": m.net.state_dict(), "proj": m.proj.state_dict(), "pred": m.pred.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep, "fingerprint": fp}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        if ep == epochs:
            simsiam.save_trunk(m.net, os.path.join(out, "trunk.pt"))
            info["finished"] = True
        if collapse_check and ep >= 2 and z_e < simsiam.COLLAPSE_BELOW:
            say("COLLAPSED: z_std %.5f is below %.5f" % (z_e, simsiam.COLLAPSE_BELOW))
            info["collapsed"] = True
            return info
    return info


def bench(pool_path=None, steps=6, dev=None):
    """Times SimSiam steps on the pool (the first two untimed) and prints the seconds an epoch takes and how many epochs fit an hour."""
    base = pool_path or cache_base()
    pix = np.load(base + ".npy", mmap_mode="r")
    dev = dev or corners._device()
    m = Model(WIDTHS, dev)
    opt, lr_base = m.optimiser(BATCH)
    m.train()
    g = torch.Generator(device=dev).manual_seed(SEED)
    mean, sd = _mean_sd(pix)
    rng = np.random.default_rng(SEED)
    t0 = None
    for s in range(steps):
        if s == 2:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        rows = np.sort(rng.choice(len(pix), BATCH, replace=False))
        x = torch.from_numpy(np.ascontiguousarray(pix[rows])).to(dev)
        simsiam.train_step(m, opt, lr_base, s, steps, x, g, mean, sd, False, HEIGHT, VIEW)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    per_step = (time.time() - t0) / (steps - 2)
    per_epoch = per_step * (len(pix) // BATCH)
    print("bench on %s: %.3f s a step, %.0f s an epoch of %d films; an hour fits %d epochs"
          % (dev, per_step, per_epoch, len(pix), int(3600 // per_epoch)))


# ---------------------------------------------------------------- selftest

def selftest():
    """CPU only, no data: a synthetic 16-bit film set on disk, then the cache, two SimSiam steps on a tiny trunk, and the
    saved trunk loaded through corners.load_trunk_init."""
    dev = torch.device("cpu")
    tiny = [4, 8, 16, 32, 64]
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:   # Windows: a memmap may hold the cache
        src = os.path.join(tmp, "films")
        os.makedirs(src)
        from PIL import Image
        for seq in (156, 2002, 27793):
            film = rng.integers(0, 2000, size=(90, 70)).astype(np.uint16)
            film[:10] = 21056                      # a dark film border, the floor the window must not be set by
            film[40:60, 20:50] = rng.integers(40000, 60000, size=(20, 30)).astype(np.uint16)
            Image.fromarray(film).save(os.path.join(src, "L%05d.tiff" % seq))
        open(os.path.join(src, "README.txt"), "w").close()

        # the window: monotone, uint8, and the bright body sits above the border
        w8 = window8(film)
        assert w8.dtype == np.uint8 and w8.shape == film.shape, "window keeps the shape and gives uint8"
        assert w8[45:55, 25:45].mean() > w8[:10].mean(), "the film's bright body is above its dark border"

        # the cache: one canvas per .tiff, names in file-name order, the README left out
        base = os.path.join(tmp, "cache", "nhanes-%dx%d" % (HEIGHT, WIDTH))
        build_cache(src, base)
        pix, names = pool(base)
        assert names == ["L00156.tiff", "L02002.tiff", "L27793.tiff"], names
        assert pix.shape == (3, HEIGHT, WIDTH) and pix.dtype == np.uint8, pix.shape

        # two SimSiam steps: 3 films at batch 2 is one step an epoch, two epochs
        out = os.path.join(tmp, "run")
        info = train(0, 2, batch=2, pool_path=base, out=out, widths=tiny, dev=dev, collapse_check=False, say=lambda s: None)
        assert info["finished"] and os.path.exists(os.path.join(out, "trunk.pt")), "two epochs finish and save the trunk"
        assert np.isfinite(info["loss"]) and info["epoch"] == 2, info
        # a run stopped after epoch 1 resumes from its state file and finishes at 2
        out2 = os.path.join(tmp, "run2")
        train(1, 2, until=1, batch=2, pool_path=base, out=out2, widths=tiny, dev=dev, collapse_check=False, say=lambda s: None)
        info2 = train(1, 2, batch=2, pool_path=base, out=out2, widths=tiny, dev=dev, collapse_check=False, say=lambda s: None)
        assert info2["finished"] and info2["epoch"] == 2, info2

        # the saved keys load into corners' UNet with the tiny widths, the weights exactly as saved
        net = corners.UNet(tiny, 4)
        loaded = []
        n = corners.load_trunk_init(net, "nhanes-ssl-v1", say=loaded.append, path=os.path.join(out, "trunk.pt"))
        assert n == 66, "the corner trunk has 66 tensors to copy, got %d" % n
        saved = torch.load(os.path.join(out, "trunk.pt"), map_location="cpu", weights_only=False)["state"]
        assert torch.equal(net.enc[1][0].weight, saved["trunk.enc.1.0.weight"]), "level 1 copied from the saved trunk"
        assert torch.equal(net.stem[0].weight, saved["trunk.stem.0.weight"]), "stem copied from the saved trunk"
        assert torch.equal(net.enc[0][3].weight, saved["trunk.enc.0.3.weight"]), "level 0's second convolution copied too"
        assert torch.equal(net.enc[4][4].running_var, saved["trunk.enc.4.4.running_var"]), "the last level's statistics too"
    print("nhanes_ssl selftest OK")


def main():
    p = argparse.ArgumentParser(description="NHANES II lumbar films as a self-taught start for the spine corner trunk")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pool", help="window and fit every film to the corner trunk's input, into the cache")
    t = sub.add_parser("train", help="SimSiam on the corner trunk over the pool; saves trunk.pt for corners --set init=\"nhanes-ssl-v1\"")
    t.add_argument("--version", type=int, required=True)
    t.add_argument("--epochs", type=int, required=True)
    t.add_argument("--until", type=int, default=None, help="stop after this epoch (the state resumes later)")
    sub.add_parser("bench", help="time a few steps and say how many epochs fit an hour")
    sub.add_parser("selftest", help="CPU only, synthetic films")
    a = p.parse_args()
    if a.cmd == "pool":
        pool()
    elif a.cmd == "train":
        info = train(a.version, a.epochs, a.until)
        print("finished" if info["finished"] else "stopped at epoch %d" % info["epoch"])
    elif a.cmd == "bench":
        bench()
    else:
        selftest()


if __name__ == "__main__":
    main()
