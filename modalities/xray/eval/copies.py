"""Test pictures that are also development pictures, by their pixels, whatever their names.

FracAtlas publishes no patient identifier, and it holds some radiographs twice under two names. On
2026-10-12, 33 of its test pictures had an exact or near-exact copy among its development pictures
(41 pairs, 36 development pictures; one copy has its "R" marker blanked), so every net trained on the
development rows had seen them. Names cannot catch this; pixels can.

A pair is a copy when, on the 384 px caches, its 24 x 24 block-mean correlation (as
tools/xray_duplicates.py) is COARSE or more and, the second picture plain or mirrored left to right,
both fine reads of their 64 x 64 block means agree:
  rank  the correlation of the block means' ranks (ties averaged) is RANK or more;
  body  the correlation of the block means inside both pictures (blocks above the canvas's black
        padding, which look-alikes share) is BODY or more.
Calibrated 2026-10-13 on 6,063 pairs at coarse 0.97 or more: the 41 FracAtlas copies seen side by side
read rank 0.994 or more and body 0.969 or more; of the 6,022 others (101 FracAtlas, 5,921 GRAZPEDWRI-DX
pairs of different children, whose lateral wrists look alike), those at rank 0.99 or more read body
0.947 or less and those at body 0.95 or more read rank 0.9855 or less. No single read separates them.

find() returns the copy pairs between test and development, plus the pairs inside development that sit
in two folds (a fold net then trains on the twin of a picture it scores, which makes out-of-fold scores
a little optimistic). training_side() is the set of development pictures a trainer leaves out so that
no test picture is trained on, and digest() is what a version's meta.json records under
`test_copies_left_out` once its trainer has left them out; final_eval.py refuses a look without it.

Usage: python copies.py [fracatlas grazpedwri]   the pairs, from the caches read in chunks (a few minutes)
       python copies.py --selftest               no data, seconds"""
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets  # noqa: E402

COARSE = 0.97
RANK = 0.990
BODY = 0.957
BLOCK = 16          # 384 px -> 24 x 24, as tools/xray_duplicates.py
FINE_SIDE = 64      # 384 px -> 64 x 64 (6 x 6 blocks)
PADDING = 2         # a block mean at or under this is the canvas's black padding
MIN_BODY = 100      # blocks inside both pictures, or the body read is -1


def unit(v):
    v = np.asarray(v, np.float32)
    v = v - v.mean(axis=1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def block_means(imgs, side):
    """(N, side * side) block means of square pictures whose side is a multiple of `side`."""
    a = np.asarray(imgs, np.float32)
    k = a.shape[1] // side
    return a[:, :side * k, :side * k].reshape(len(a), side, k, side, k).mean(axis=(2, 4)).reshape(len(a), -1)


def fine_reads(a, b):
    """(rank, body) of two pictures, the second also mirrored; the orientation whose rank read is higher."""
    from scipy.stats import rankdata  # noqa: PLC0415
    A = block_means(np.asarray(a)[None], FINE_SIDE)[0]
    best = (-2.0, -2.0)
    for b2 in (np.asarray(b), np.asarray(b)[:, ::-1]):
        B = block_means(b2[None], FINE_SIDE)[0]
        ra, rb = unit(np.stack([rankdata(A), rankdata(B)]))
        rank = float(ra @ rb)
        inside = (A > PADDING) & (B > PADDING)
        body = float(unit(A[inside][None])[0] @ unit(B[inside][None])[0]) if inside.sum() >= MIN_BODY else -1.0
        if rank > best[0]:
            best = (rank, body)
    return best


def is_copy(rank, body):
    return rank >= RANK and body >= BODY


def coarse_reads(imgs):
    """(plain, mirrored) unit vectors of the 24 x 24 block means."""
    c = block_means(imgs, len(np.asarray(imgs[0])) // BLOCK)
    n = int(np.sqrt(c.shape[1]))
    return unit(c), unit(c.reshape(len(c), n, n)[:, :, ::-1].reshape(len(c), -1))


def chunked_reads(arr, rows, chunk=1024):
    """coarse_reads of arr[rows], read `chunk` pictures at a time (a cache never sits in memory whole)."""
    parts = [coarse_reads(np.asarray(arr[rows[s:s + chunk]])) for s in range(0, len(rows), chunk)]
    if not parts:
        return np.empty((0, 1), np.float32), np.empty((0, 1), np.float32)
    return np.concatenate([p for p, _m in parts]), np.concatenate([m for _p, m in parts])


def pairs_from_reads(a_reads, b_reads, get_a, get_b, same=False, chunk=2048):
    """[(i, j, coarse, rank, body)] of every copy pair, from coarse_reads of both sides; get_a(i) and get_b(j) give
    the pictures for the fine reads. same=True when both are one list (each pair once, never a picture with itself)."""
    ap, am = a_reads
    bp = b_reads[0]
    out = []
    for s in range(0, len(bp), chunk):
        c = np.maximum(ap @ bp[s:s + chunk].T, am @ bp[s:s + chunk].T)
        for i, j in zip(*np.nonzero(c >= COARSE)):
            j = int(j) + s
            if same and j <= i:
                continue
            rank, body = fine_reads(get_a(int(i)), get_b(j))
            if is_copy(rank, body):
                out.append((int(i), j, float(c[i, j - s]), rank, body))
    return out


def pairs_between(a_imgs, b_imgs, same=False, chunk=2048):
    """pairs_from_reads of two lists of pictures held in memory."""
    ar = coarse_reads(a_imgs)
    return pairs_from_reads(ar, ar if same else coarse_reads(b_imgs), lambda i: a_imgs[i], lambda j: b_imgs[j],
                            same=same, chunk=chunk)


def sides(names):
    """{dataset: {image: "test" | fold number}} from the locked split, by unit; images only (no truth)."""
    import split as splitmod  # noqa: PLC0415
    s = splitmod.load()
    out = {}
    for d in names:
        a = splitmod.assignment(d, s)
        idx = datasets.index(d)[["image", "patient"]]
        out[d] = {i: a[p] for i, p in zip(idx.image, idx.patient) if p in a}
    return out


def find(names=None, cross_fold=True):
    """{"test": [(dataset, test image, other dataset, development image, its fold, coarse, rank, body)],
        "cross_fold": [(dataset, image, fold, other image, other fold, coarse, rank, body)]} (cross_fold empty when
    not asked for)"""
    import prepare  # noqa: PLC0415
    names = list(names or datasets.NAMES)
    where = sides(names)
    side = {}                    # (dataset, "test" | "dev") -> (keys, cache, cache rows, coarse reads)
    for d in names:
        arr, order, _size = prepare.load(d)
        bad = prepare.unreadable(d)
        keys = [k for k in order if k not in bad and k in where[d]]
        for part, want in (("test", lambda w: w == "test"), ("dev", lambda w: w != "test")):
            ks = [k for k in keys if want(where[d][k])]
            rows = np.array([order[k] for k in ks], dtype=np.int64)
            side[d, part] = (ks, arr, rows, chunked_reads(arr, rows))

    def pairs(a, b, same=False):
        (ak, aarr, arows, ar), (bk, barr, brows, br) = side[a], side[b]
        if not (len(ak) and len(bk)):
            return []
        return pairs_from_reads(ar, br, lambda i: np.asarray(aarr[int(arows[i])]), lambda j: np.asarray(barr[int(brows[j])]),
                                same=same)

    out = {"test": [], "cross_fold": []}
    for d in names:
        tk = side[d, "test"][0]
        for o in names:
            dk = side[o, "dev"][0]
            for i, j, c, r, b in pairs((d, "test"), (o, "dev")):
                out["test"].append((d, tk[i], o, dk[j], where[o][dk[j]], c, r, b))
        if not cross_fold:
            continue
        dk = side[d, "dev"][0]
        for i, j, c, r, b in pairs((d, "dev"), (d, "dev"), same=True):
            if where[d][dk[i]] != where[d][dk[j]]:
                out["cross_fold"].append((d, dk[i], where[d][dk[i]], dk[j], where[d][dk[j]], c, r, b))
    return out


def training_side(test_pairs):
    """Sorted (dataset, image) of the development pictures that copy a test picture."""
    return sorted({(p[2], p[3]) for p in test_pairs})


def digest(test_pairs):
    """What meta.json records under test_copies_left_out when a trainer left training_side() out."""
    text = "\n".join("%s/%s" % k for k in training_side(test_pairs))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def selftest():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (6, 384, 384)).astype(np.uint8)
    smooth = np.stack([np.kron(rng.integers(0, 256, (24, 24)), np.ones((16, 16))) for _ in range(6)]).astype(np.uint8)
    test = smooth[:3]
    dev = np.concatenate([smooth[3:], np.stack([np.clip(test[0].astype(int) + 3, 0, 255).astype(np.uint8),
                                                 test[1][:, ::-1].copy()])])
    got = pairs_between(test, dev)
    ok = sorted((i, j) for i, j, *_r in got) == [(0, 3), (1, 4)]
    same = pairs_between(dev, dev, same=True)
    ok &= all(i < j for i, j, *_r in same)
    ok &= pairs_between(base[:3], base[3:]) == []
    tr, dr = chunked_reads(test, np.arange(3), chunk=2), chunked_reads(dev, np.arange(len(dev)), chunk=2)
    ok &= pairs_from_reads(tr, dr, lambda i: test[i], lambda j: dev[j]) == got           # read in chunks, as find()
    ok &= pairs_from_reads(dr, dr, lambda i: dev[i], lambda j: dev[j], same=True) == same
    p = [("fracatlas", "t1", "fracatlas", "d2", 0, 1.0, 1.0, 1.0), ("fracatlas", "t2", "fracatlas", "d1", 3, 1.0, 1.0, 1.0),
         ("fracatlas", "t3", "fracatlas", "d1", 3, 1.0, 1.0, 1.0)]
    ok &= training_side(p) == [("fracatlas", "d1"), ("fracatlas", "d2")] and digest(p) == digest(p[::-1])
    if not ok:
        raise SystemExit("copies selftest: FAILED")
    print("copies selftest ok")


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest()
    res = find(argv or None)
    t = res["test"]
    print("test pictures with a copy among development pictures: %d (%d pairs, %d development pictures; "
          "coarse %.2f+, rank %.3f+, body %.3f+)" % (len({p[:2] for p in t}), len(t), len(training_side(t)), COARSE, RANK, BODY))
    for p in sorted(t):
        print("  %s %s (test)  =  %s %s (fold %s)  coarse %.4f rank %.4f body %.4f" % p)
    print("digest of the development side: %s" % digest(t))
    cf = res["cross_fold"]
    print("development pictures with a copy in another fold: %d pairs" % len(cf))
    for p in sorted(cf)[:60]:
        print("  %s %s (fold %s)  =  %s (fold %s)  coarse %.4f rank %.4f body %.4f" % p)


if __name__ == "__main__":
    main(sys.argv[1:])
