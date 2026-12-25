"""NL-Breast-Screen as a same-vendor pretraining stage for the CMMD readers (idea 155, README idea 155: CMMD 0.793 vs 0.848).

NL-Breast-Screen (FRDR, doi 10.20383/103.01526, the version of 2025-11-25): full-field digital mammograms of the Newfoundland
and Labrador screening programme, 2010 to 2011, on GE Senographe Essential units, DICOM with the header anonymised. Licence
cc-by-4.0 (CC BY 4.0: credit the dataset, cite it as its CITATION.txt says; no other terms), as LICENSING.md's row for it
states it (read 2026-10-11). Downloaded to Datasets/public/nl-breast-screen (a junction to H:/rAidiology/cold/...).

The sheet NLBSD_Metadata.csv (26,988 rows, probe 2026-10-13) has a 'File Path' per picture, e.g.
normal\\p_1024\\left\\MLO\\IM-0100-0004-0001.dcm: top folder, patient folder, side folder, view folder, file. Every row has
these 5 parts, and every patient folder sits under one top only. The DICOM PatientID is empty, so the path gives the patient.

LABEL RULE (the data chat's: cancer = read abnormal minus the 'False Positive' folder; refined 2026-10-13 to the breast):
  the folder decides the patient, the sheet's Cancer column the side. abnormal with Cancer 1 = 1 (the cancer breast of a
  biopsy-proven patient); abnormal with Cancer 0 = -1, left out (that patient's other, clear breast: Cancer marks one side on
  145 of the 149 abnormal patients, both on 4, and never differs within a side, probe 2026-10-13, so the folder alone would
  call 315 clear breasts cancer); 'False Positive' = 0 (benign on work-up); normal = 0 (read normal). The Cancer column is
  never the label on its own: it is read only inside the abnormal folder.

Pretraining uses the abnormal and 'False Positive' folders only: a reader learns cancer against benign-on-work-up. The normal
folder is NOT used by pretrain (it is 19,942 of the 26,988 rows, and an all-normal pool would teach only "looks normal").
The checkpoint is the same format as omama.py's (net, mean, sd, settings), so cbis.load_init reads it under init="nlbs-v1".

    python nlbs.py index                                  the sheet -> OUT/index.csv, labels by the rule above, a crosstab
    python nlbs.py prepare --only abnormal,"False Positive"  those pictures once into a uint8 memmap, 1024 x 640 (resumable)
    python nlbs.py prepare                                every picture (the normal folder too; not needed for pretrain)
    python nlbs.py pretrain --epochs E [--set key=<json>]    the supervised stage -> OUT/v1/fold0.pt
    python nlbs.py pretrain --minutes M --sec-per-epoch S    minutes become epochs = M * 60 // S (train_fold has no clock stop)
    python nlbs.py selftest                               CPU only, synthetic rows: label rule, path parse, guard, one tiny step

The cache lives in work/eval/mammo/nlbs, a sibling of the omama junction, never under F: (guard).
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mammo  # noqa: E402  (no side effects beyond KMP_BLOCKTIME and the repo path)
from core import paths  # noqa: E402
from core.rows import FileRows  # noqa: E402

NLBS = os.path.join(paths.BESIDE, "Datasets", "public", "nl-breast-screen")
SHEET = os.path.join(NLBS, "NLBSD_Metadata.csv")
OUT = os.path.join(paths.WORK, "eval", "mammo", "nlbs")
OMAMA = os.path.join(paths.WORK, "eval", "mammo", "omama")     # a junction to F:/rAidiology/eval-hot/mammo-omama
INDEX = os.path.join(OUT, "index.csv")
PIX = os.path.join(OUT, "nlbs_1024x640.u8")
DONE = os.path.join(OUT, "nlbs_1024x640.done")
H, W = mammo.H, mammo.W                                         # the CMMD canvas: 1024 x 640
TOPS = ("abnormal", "False Positive", "normal")
LABEL = {"abnormal": 1, "False Positive": 0, "normal": 0}
PRETRAIN_TOPS = ("abnormal", "False Positive")
INITS = {"nlbs-v1": os.path.join(OUT, "v1", "fold0.pt")}


def guard(path):
    """Refuse a path that resolves under F: or under the omama junction (eval-hot): the NLBS cache stays on the other drives."""
    rp = os.path.normcase(os.path.realpath(path))
    ob = os.path.normcase(os.path.realpath(OMAMA))
    if os.path.splitdrive(rp)[0].lower() == "f:" or rp == ob or rp.startswith(ob + os.sep):
        raise ValueError("refusing %s: it resolves under F: or the omama junction" % path)


def parse_path(fp):
    """(top, patient, side folder, view folder, file) of one sheet 'File Path' (a backslash path, 5 parts on all 26,988 rows)."""
    parts = fp.replace("/", "\\").split("\\")
    if len(parts) != 5 or parts[0] not in TOPS:
        raise ValueError("unexpected File Path %r: want top\\patient\\side\\view\\file with a known top" % fp)
    return parts


def label_of(top, cancer):
    """The rule above: 1 for the cancer breast of an abnormal patient, -1 (left out) for that patient's clear breast, else
    LABEL[top]. cancer is the sheet's Cancer cell, read only under abnormal."""
    if top == "abnormal":
        return 1 if str(cancer).strip() in ("1", "1.0") else -1
    return LABEL[top]


def sheet_table(sheet):
    """The sheet's rows as the index: patient, top, laterality, view, label (the rule above), path (under NLBS, forward slashes).
    The Cancer column rides along as cancer_column for the crosstab; it sets the label only inside the abnormal folder."""
    parts = [parse_path(p) for p in sheet["File Path"]]
    out = {"patient": [p[1] for p in parts], "top": [p[0] for p in parts],
           "laterality": sheet["Image Laterality"].to_numpy(), "view": sheet["View Position"].to_numpy(),
           "label": [label_of(p[0], c) for p, c in zip(parts, sheet["Cancer"])], "cancer_column": sheet["Cancer"].to_numpy(),
           "path": ["/".join(p) for p in parts]}
    import pandas as pd
    out = pd.DataFrame(out)
    if (out.groupby("patient").top.nunique() > 1).any():
        raise ValueError("a patient folder sits under two tops; the patient key would be ambiguous")
    return out


def index():
    import pandas as pd
    guard(OUT)
    os.makedirs(OUT, exist_ok=True)
    sheet = pd.read_csv(SHEET, usecols=["File Path", "Image Laterality", "View Position", "Cancer"], dtype=str, keep_default_na=False)
    out = sheet_table(sheet)
    out.to_csv(INDEX, index=False)
    print("index: %d pictures, %d patients -> %s" % (len(out), out.patient.nunique(), INDEX))
    print("crosstab, top x the sheet's Cancer column (not the label):")
    print(pd.crosstab(out.top, out.cancer_column).to_string())
    print("label: 1 for an abnormal patient's cancer breast, -1 (left out) for its clear breast, 0 for 'False Positive' and normal")
    return 0


def load_index():
    import pandas as pd
    if not os.path.exists(INDEX):
        sys.exit("no %s: run `index` first" % INDEX)
    return pd.read_csv(INDEX, keep_default_na=False, dtype={"path": str, "patient": str, "top": str,
                                                              "laterality": str, "view": str, "cancer_column": str})


def prep_one(job):
    import pydicom
    i, rel = job
    try:
        a = mammo.breast_crop(mammo.window_to_u8(pydicom.dcmread(os.path.join(NLBS, *rel.split("/")))))
    except Exception as e:  # noqa: BLE001  a file that cannot be read is counted and reported, not fatal
        return i, None, repr(e)
    return i, a, None


def prepare(only=None):
    import multiprocessing as mp
    guard(OUT)
    df = load_index()
    n = len(df)
    keep = df.top.isin(only).to_numpy() if only else np.ones(n, bool)
    fresh = not (os.path.exists(PIX) and os.path.getsize(PIX) == n * H * W and os.path.exists(DONE)
                 and os.path.getsize(DONE) == n)
    pix = np.memmap(PIX, dtype=np.uint8, mode="w+" if fresh else "r+", shape=(n, H, W))
    done = np.memmap(DONE, dtype=np.uint8, mode="w+" if fresh else "r+", shape=(n,))
    todo = [(i, p) for i, p in enumerate(df.path) if keep[i] and not done[i]]
    print("prepare: %d pictures in scope, %d to do" % (int(keep.sum()), len(todo)), flush=True)
    failed = []
    with mp.Pool(min(mammo.PROCS, mp.cpu_count())) as pool:
        for c, (i, a, err) in enumerate(pool.imap_unordered(prep_one, todo, chunksize=4), 1):
            if err:
                failed.append((df.path.iloc[i], err))
                continue
            pix[i] = a
            done[i] = 1
            if c % 200 == 0:
                pix.flush(), done.flush()
                print("  %d / %d" % (c, len(todo)), flush=True)
    pix.flush(), done.flush()
    print("prepare: %d of %d pictures cached, %d failed" % (int(done.sum()), n, len(failed)))
    for p, err in failed[:5]:
        print("  failed %s: %s" % (p, err))
    return 0 if not failed else 1


class Rows:
    """The pretrain pictures by position: pix[r] is the memmap row rows[r] (the adapter omama.py's Picked is)."""

    def __init__(self, mem, rows):
        self.mem, self.rows = mem, rows

    def __getitem__(self, r):
        return self.mem[self.rows[np.asarray(r)]]


def pretrain_rows():
    import pandas as pd
    guard(OUT)
    if not (os.path.exists(INDEX) and os.path.exists(DONE) and os.path.exists(PIX)):
        sys.exit("run `index` and `prepare --only abnormal,\"False Positive\"` first")
    df = load_index()
    n = len(df)
    done = np.array(np.memmap(DONE, dtype=np.uint8, mode="r", shape=(n,)))
    rows = np.nonzero(df.top.isin(PRETRAIN_TOPS).to_numpy() & (df.label.to_numpy() >= 0) & (done == 1))[0]
    if not len(rows):
        sys.exit("no prepared abnormal or 'False Positive' pictures: run prepare --only first")
    sub = df.iloc[rows].reset_index(drop=True)
    if sub.label.nunique() < 2:
        sys.exit("the prepared pictures hold one label only; prepare both abnormal and 'False Positive'")
    print("pretrain pictures: %d (abnormal %d, False Positive %d); normal not used"
          % (len(sub), int((sub.top == "abnormal").sum()), int((sub.top == "False Positive").sum())), flush=True)
    # patient-level folds (mammo.assign_folds, seeded, stratified); fold 0 is held out, as in omama.py
    sub["fold"] = sub.patient.map(mammo.assign_folds(sub.groupby("patient").label.max().to_dict())).astype(int)
    sub["side"] = sub.laterality                 # train_fold's never_trained reads side and view
    return sub, Rows(FileRows(PIX, (n, H, W)), rows)


def pretrain(epochs, minutes, sec_per_epoch, sets, twoview=False, bilateral=False, init=None):
    import torch
    if (epochs is None) == (minutes is None):
        sys.exit("pretrain takes --epochs E, or --minutes M with --sec-per-epoch S; not both, not neither")
    if minutes is not None:
        if not sec_per_epoch:
            sys.exit("--minutes needs --sec-per-epoch S: train_fold has no wall-clock stop, so epochs = M * 60 // S")
        epochs = max(1, int(minutes * 60 // sec_per_epoch))
    o = mammo.parse_sets(list(sets))
    o["epochs"] = epochs
    if bilateral:
        o["bilateral"] = True
    elif twoview:
        o["twoview"] = True
    if init:
        o["init"] = init
    mammo.limit_card_memory(torch)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, pix = pretrain_rows()
    d = os.path.join(OUT, "v1")
    os.makedirs(d, exist_ok=True)
    fp = "nlbs|" + json.dumps(o, sort_keys=True)
    te, z, best, hist, info, best_state, mean, sd = mammo.train_fold(df, pix, 0, o, dev, os.path.join(d, "fold0.partial.pt"),
                                                                       fp + "|fold0", None, None)
    torch.save({"net": best_state, "mean": mean, "sd": sd, "settings": o}, os.path.join(d, "fold0.pt"))
    f = df.iloc[te][["patient", "top", "label", "fold"]].copy()
    f["logit"] = z
    f.to_csv(os.path.join(d, "fold0.csv"), index=False)
    print("pretrain: %d epochs, early-stop AUROC %.4f, NLBS fold 0 (own holdout) AUROC %.4f -> %s"
          % (epochs, best, mammo.auroc(df.label.to_numpy()[te], z), INITS["nlbs-v1"]), flush=True)
    return 0


def raises(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def selftest():
    import tempfile
    import pandas as pd
    import torch
    # the label rule: abnormal's cancer breast 1, its clear breast -1 (left out), 'False Positive' 0, normal 0; the Cancer
    # column (1 on a 'False Positive' and a normal row here) is not read outside the abnormal folder
    sheet = pd.DataFrame({"File Path": ["abnormal\\p_1\\left\\CC\\a.dcm", "False Positive\\p_2\\right\\MLO\\b.dcm",
                                        "normal\\p_3\\left-c\\CC\\c.dcm", "abnormal\\p_1\\right\\CC\\d.dcm"],
                          "Image Laterality": ["L", "R", "L", "R"], "View Position": ["CC", "MLO", "CC", "CC"],
                          "Cancer": ["1", "1", "1", "0"]})
    t = sheet_table(sheet)
    assert list(t.label) == [1, 0, 0, -1], list(t.label)
    assert t.path.iloc[0] == "abnormal/p_1/left/CC/a.dcm" and list(t.patient) == ["p_1", "p_2", "p_3", "p_1"]
    # the path parse refuses a short path, an unknown top, and a patient folder under two tops
    assert raises(parse_path, "abnormal\\p_1\\left.dcm") and raises(parse_path, "other\\p_1\\left\\CC\\a.dcm")
    two = pd.DataFrame({"File Path": ["normal\\p_9\\left\\CC\\e.dcm", "abnormal\\p_9\\left\\CC\\f.dcm"],
                        "Image Laterality": ["L", "L"], "View Position": ["CC", "CC"], "Cancer": ["0", "1"]})
    assert raises(sheet_table, two)
    # the guard refuses F: and the omama junction, and takes the NLBS cache
    assert raises(guard, "F:/rAidiology/eval-hot/mammo-omama/x") and raises(guard, os.path.join(OMAMA, "v1"))
    guard(OUT)
    assert INITS["nlbs-v1"].endswith(os.path.join("nlbs", "v1", "fold0.pt"))
    # one tiny pretrain step on CPU (the omama selftest's widths) and its checkpoint through cbis.load_init
    rng = np.random.default_rng(0)
    n_p = 24
    pat = ["p%d" % (i // 2) for i in range(2 * n_p)]
    lab = [i // 2 % 2 for i in range(2 * n_p)]
    df = pd.DataFrame({"patient": pat, "label": lab, "top": ["abnormal" if x else "False Positive" for x in lab],
                       "laterality": ["L"] * len(pat), "view": ["CC", "MLO"] * n_p})
    df["side"] = df.laterality
    df["fold"] = df.patient.map(mammo.assign_folds(df.groupby("patient").label.max().to_dict())).astype(int)
    pix = rng.integers(0, 256, size=(len(df), H, W), dtype=np.uint8)
    o = mammo.parse_sets(["widths=[4,4,4,4,4]", "batch=4", "epochs=1"])
    tmp = tempfile.mkdtemp()
    te, z, best, hist, info, best_state, mean, sd = mammo.train_fold(df, pix, 0, o, torch.device("cpu"),
                                                                       os.path.join(tmp, "p.pt"), "selftest", None, None)
    ck = os.path.join(tmp, "fold0.pt")
    torch.save({"net": best_state, "mean": mean, "sd": sd, "settings": o}, ck)
    net = mammo.make_net(mammo.reader_module(), [4, 4, 4, 4, 4], 0.0, False)
    got = mammo.cbis_module().load_init(net, "nlbs-v1", say=lambda *a: None, path=ck)
    assert got > 0 and len(z) == len(te), (got, len(z), len(te))
    print("nlbs selftest ok: label rule, path parse, guard, tiny pretrain step, %d trunk tensors loaded" % got)
    return 0


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    pr = sub.add_parser("prepare")
    pr.add_argument("--only", help="comma list of tops, e.g. abnormal,\"False Positive\"")
    t = sub.add_parser("pretrain")
    t.add_argument("--epochs", type=int)
    t.add_argument("--minutes", type=float)
    t.add_argument("--sec-per-epoch", type=float)
    t.add_argument("--twoview", action="store_true", help="Pretrain with CC+MLO TwoViewNet")
    t.add_argument("--bilateral", action="store_true", help="Pretrain with bilateral L/R + CC+MLO BilateralTwoViewNet")
    t.add_argument("--init", default=None, help="Optional warm-start checkpoint path (e.g. omama-v1)")
    t.add_argument("--set", action="append", default=[], metavar="key=<json>")
    sub.add_parser("selftest")
    x = ap.parse_args()
    if x.cmd == "index":
        return index()
    if x.cmd == "prepare":
        only = None
        if x.only:
            only = [s.strip().strip("'\"") for s in x.only.split(",")]
            if any(s not in TOPS for s in only):
                sys.exit("--only takes tops from %s, got %r" % (", ".join(TOPS), x.only))
        return prepare(only)
    if x.cmd == "pretrain":
        return pretrain(x.epochs, x.minutes, x.sec_per_epoch, x.set, twoview=x.twoview, bilateral=x.bilateral, init=x.init)
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
