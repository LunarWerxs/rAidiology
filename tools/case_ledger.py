"""Per-case error ledger: how hard each development case is, across every run that predicted it.

Each modality writes its out-of-fold predictions for the development set under work/eval. This tool reads those
files, gives every case in every run a label, a score and an error in [0, 1], and keeps the cases that stay hard
across runs and the cases that flip between right and wrong. The test sets are never read: a path with a segment or
name containing test, look, lungx, final or holdout (case-insensitive) is dropped before the whitelist is applied,
and its folder is never listed.

Error definitions (each reader says which one it uses):
  ranking tasks: the share of the other class that outranks the case;
  Dice tasks: 1 - Dice;
  distance tasks: the error over a stated tolerance, capped at 1.

A set is one ranking: the X-ray detector's runs give one set per dataset (`xray.grazpedwri`), the NIH reader and TAIX
one per finding (`chest_reader.Effusion`), since a mixed ranking would call a case hard for the dataset it comes from.

Outputs (2026-10-14, records 10x):
  work/cases/<set>.npz, kept: one set's matrices, rows the set's runs (oldest first) and columns its cases (sorted by
    id): label (float16), score (float32) and error (float16), NaN where a run did not score a case; plus the case ids,
    the runs (run, version, source) and the per-case stats (runs, mean_error, last_error, flips). Written with
    np.savez_compressed. A set name unsafe in a file name is mapped by `safe_name`. Uncompressed a cell is 8 bytes; the
    real sizes are not measured yet (the full build has not run on this layout), so `matrix <set>` prints them.
  work/cases.sqlite: the build's staging file (tables runs, cases, errors: every case of every run). It is deleted once
    the matrices are written, unless `build --sqlite` keeps it at --db. It is tens of millions of rows, most of them the
    NIH reader's, so it is never committed.
  records/cases/<set>.jsonl, committed: the hard cases then the flipping ones (`kind`), at most 500 each, worst first;
  records/cases/summary.json, committed: per set the runs, cases, hard, flipping and the mean error of each run.
Why matrices: one matrix per set answers "which runs got this case wrong" with one numpy load, where the database
needed a join over 26 M rows (1.4 GB). Each file is read once and its cases go straight into the staging database, and
the sets are then summarised and written one at a time, so memory holds one set, never the whole history (the first
build held it all as Python objects and passed 6.5 GB before it was stopped, 2026-10-13).

Usage:
    python tools/case_ledger.py build [--root DIR] [--out DIR] [--db FILE] [--matrices DIR] [--sqlite]
    python tools/case_ledger.py hard <set> [--out DIR] [--limit N]
    python tools/case_ledger.py case <set> <id> [--matrices DIR] [--db FILE]
    python tools/case_ledger.py matrix <set> [--matrices DIR]
    python tools/case_ledger.py --selftest
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK_EVAL = os.path.join(REPO, "work", "eval")
OUT = os.path.join(REPO, "records", "cases")
DB = os.path.join(REPO, "work", "cases.sqlite")
CASES = os.path.join(REPO, "work", "cases")     # one <set>.npz of matrices per set, the kept output
# the NIH reader's 15 columns (modalities/chest_xray/eval/datasets.py LABELS) and TAIX's 8 (taix.py NAMES), copied so
# this tool imports no trainer; a file with another column count names its columns f0, f1, ...
NIH_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
              "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
              "Abnormal"]
TAIX_NAMES = ["heart", "congestion", "effusion_left", "effusion_right", "opacities_left", "opacities_right",
              "atelectasis_left", "atelectasis_right"]
DENY = ("test", "look", "lungx", "final", "holdout")
WHITELIST_NAMES = ("val_logits.npz",)
HARD_ERROR = 0.5     # a run where a case's error is at least this is a wrong run for it; below, a right one
HARD_RUNS = 3        # a hard case has been predicted in at least this many runs
CAP = 500            # at most this many cases per set and kind in <set>.jsonl
OPENED = []          # every file an adapter read; the selftest checks that no denied file is among them
SCHEMA = """
CREATE TABLE runs (rid INTEGER PRIMARY KEY, set_name TEXT, run TEXT, version INTEGER, source TEXT);
CREATE TABLE cases (cid INTEGER PRIMARY KEY, set_name TEXT, case_id TEXT);
CREATE TABLE errors (cid INTEGER, rid INTEGER, label REAL, score REAL, error REAL);
"""
# made after the load, which is faster than keeping them up to date row by row
INDEXES = """
CREATE INDEX errors_cid ON errors (cid);
CREATE INDEX cases_set ON cases (set_name, case_id);
"""


def denied(segment):
    """True when a path segment or a file name holds one of the words the test sets use (case-insensitive)."""
    low = segment.lower()
    return any(word in low for word in DENY)


def walk(root):
    """Yields (relative posix path, absolute path) of every whitelisted file under root. A denied folder is pruned
    before it is listed; a denied name is dropped before the whitelist is checked."""
    # junction-safe: this walk only reads, and it follows a junction on purpose (work/eval/mammo/omama is one, to
    # F:/rAidiology/eval-hot); the files this tool deletes (its staging database, old matrices and set files) are named by it, in build()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not denied(d))
        for name in sorted(filenames):
            if denied(name):
                continue
            if "oof" not in name.lower() and name not in WHITELIST_NAMES:
                continue
            path = os.path.join(dirpath, name)
            yield os.path.relpath(path, root).replace("\\", "/"), path


def to_cases(ids, label, score, err):
    """A frame of the cases whose error is known: case, label, score, error.

    An id seen again in the same file is another case, numbered in file order: id, id#2, ... (2026-10-14: foramen
    grades a few slices twice, with different grades, about 2 per run; the shared id merged them, and the per-set
    matrix, one cell per run and case, kept only one)."""
    ids = pd.Series(np.asarray(ids).astype(str))
    seen = ids.groupby(ids).cumcount().to_numpy()
    ids = np.where(seen > 0, ids + "#" + (seen + 1).astype(str), ids)
    df = pd.DataFrame({"case": ids, "label": np.asarray(label, float),
                       "score": np.asarray(score, float), "error": np.asarray(err, float)})
    return df[~np.isnan(df.error.to_numpy())].reset_index(drop=True)


def ranking(ids, label, score):
    """Ranking tasks. A positive's error is the share of the negatives scored above it, a negative's the share of the
    positives scored below it (a tie counts for neither). A set with only one class has no error to give, so its cases
    are left out. (The first version also counted the positives above a negative, so the lowest-scored negative read
    1.0, the worst; fixed 2026-10-13 before any record was committed.)"""
    label = np.asarray(label, float)
    score = np.asarray(score, float)
    err = np.full(len(score), np.nan)
    pos, neg = label == 1, label == 0
    ok_pos, ok_neg = pos & ~np.isnan(score), neg & ~np.isnan(score)
    if ok_pos.any() and ok_neg.any():
        pos_sorted, neg_sorted = np.sort(score[ok_pos]), np.sort(score[ok_neg])
        err[pos] = (len(neg_sorted) - np.searchsorted(neg_sorted, score[pos], side="right")) / len(neg_sorted)
        err[neg] = np.searchsorted(pos_sorted, score[neg], side="left") / len(pos_sorted)
    err[np.isnan(score)] = np.nan
    return to_cases(ids, label, score, err)


def collapse(label, score):
    """Several levels per case: the case is positive when any of them is, and its score is the highest of them. A
    case with one level passes through unchanged."""
    label = np.asarray(label)
    score = np.asarray(score, float)
    if label.ndim > 1:
        label = (label == 1).any(axis=1).astype(float)
    if score.ndim > 1:
        score = score.max(axis=1)
    return label.astype(float), score


def per_column(ids, label, score, names):
    """{column name: cases}, one ranking per finding: a picture is a case once per finding. A one-column file is one
    ranking under the set's own name."""
    label, score = np.asarray(label), np.asarray(score, float)
    if label.ndim == 1:
        return {"": ranking(ids, label, score)}
    names = names if len(names) == label.shape[1] else ["f%d" % j for j in range(label.shape[1])]
    return {names[j]: ranking(ids, label[:, j], score[:, j]) for j in range(label.shape[1])}


def read_xray(path):
    """detector.py writes detector-vN/model/oof_dev.csv (dataset, image, patient, fold, truth, score) with
    `oof_frame.to_csv`. Ranking per dataset (GRAZPEDWRI-DX and FracAtlas are scored apart): label truth, score score."""
    df = pd.read_csv(path, dtype={"dataset": str, "image": str, "patient": str})
    return {name: ranking(part.image, part.truth, part.score) for name, part in df.groupby("dataset")}


def read_chest_reader(path):
    """reader.py writes reader-vN/oof_logits.npz (image, patient, fold, y, logit) with `np.savez`; y holds one column
    per label (the 14 findings and Abnormal). Ranking per finding."""
    z = np.load(path, allow_pickle=False)
    return per_column(z["image"], z["y"], z["logit"], NIH_LABELS)


def read_taix(path):
    """taix.py writes taix-vN/val_logits.npz (UID, PatientID, logits, truth) with `np.savez`; truth is 0/1 per finding
    (taix.py turns the grades into presence). Ranking per finding. Ordinal runs also carry `cumulative`, which this
    does not read."""
    z = np.load(path, allow_pickle=False)
    return per_column(z["UID"], z["truth"], z["logits"], TAIX_NAMES)


def read_ct(path):
    """segmenter.py writes segmenter-vN/oof_fold<k>.csv with `pd.DataFrame(got)[COLUMNS]` (method, split, fold, scan,
    structure, in_scope, drop_reason, truth_voxels, pred_voxels, both_voxels). One row per scan and structure: the
    Dice is 2 * both / (truth + pred), error 1 - Dice, and a structure absent from both masks has no Dice and is left
    out. The five untagged fold files of the version are read together; tagged pair files are not."""
    folder = os.path.dirname(path)
    rows = []
    for name in sorted(os.listdir(folder)):
        if re.fullmatch(r"oof_fold\d\.csv", name):
            OPENED.append(os.path.join(folder, name))
            rows.append(pd.read_csv(os.path.join(folder, name), dtype={"scan": str}, keep_default_na=False))
    df = pd.concat(rows, ignore_index=True)
    df = df[df.in_scope == 1]
    df = df[df.truth_voxels + df.pred_voxels > 0]
    dice = 2.0 * df.both_voxels / (df.truth_voxels + df.pred_voxels)
    return to_cases(df.scan + "|" + df.structure, (df.truth_voxels > 0).astype(float), dice, 1.0 - dice)


def read_slip(path):
    """slip_crops.py writes slip-crops-vN/oof.npz (ids, fold, prob, level_label, label) with `np.savez`. Ranking on
    the patient; the score is the highest level probability, see collapse()."""
    z = np.load(path, allow_pickle=False)
    label, score = collapse(z["label"], z["prob"])
    return ranking(z["ids"], label, score)


def read_foramen(path):
    """foramen.py writes foramen/vN/oof.csv (row, patient, slice, level, side, grade, fold, pred, z0..z2) with
    `df.to_csv`. Grade is ordinal (0 to 3). Distance task: error = min(1, |pred - grade| / 2), so one grade off is
    0.5 and two or more are 1."""
    df = pd.read_csv(path, dtype={"patient": str, "level": str, "side": str})
    ids = df.patient + ":" + df.level + ":" + df.side + ":" + df.slice.astype(str)
    return to_cases(ids, df.grade, df.pred, np.minimum(1.0, np.abs(df.pred - df.grade) / 2.0))


def read_axial(path):
    """axial_stenosis.py writes axial_stenosis/vN/oof.csv (row, patient, structure, level, fold, y_mm, p_mm, y_grade,
    p_grade) with `d.to_csv`. Distance task in millimetres: error = min(1, |y_mm - p_mm| / 2), a 2 mm tolerance. The
    label is the grade."""
    df = pd.read_csv(path, dtype={"patient": str, "structure": str, "level": str})
    ids = df.patient + ":" + df.structure + ":" + df.level
    return to_cases(ids, df.y_grade, df.p_mm, np.minimum(1.0, np.abs(df.y_mm - df.p_mm) / 2.0))


def read_mammo(path):
    """mammo.py writes mammo-vN/oof.csv (path, patient, side, view, label, fold, logit, p) with `res.to_csv`. Ranking
    on the picture, score logit."""
    df = pd.read_csv(path, dtype={"path": str, "patient": str}, keep_default_na=False)
    return ranking(df.path, df.label, df.logit)


def read_cbis(path):
    """cbis.py writes cbis/vN/oof.csv, the fold files pooled (row, patient, fold, y, p), with `oof.to_csv`. Ranking on
    the patient-and-row, score p."""
    df = pd.read_csv(path, dtype={"patient": str})
    return ranking(df.patient + ":" + df.row.astype(str), df.y, df.p)


def read_lung(path):
    """nodule_malignancy.py writes malignancy-vN/oof.csv (seriesuid, coordX, coordY, coordZ, diameter_mm, label, p,
    fold, logit) with `to_csv`. Ranking on the nodule, score logit."""
    df = pd.read_csv(path, dtype={"seriesuid": str})
    ids = df.seriesuid + "@" + df.coordX.round(1).astype(str) + "," + df.coordY.round(1).astype(str) + "," \
        + df.coordZ.round(1).astype(str)
    return ranking(ids, df.label, df.logit)


ADAPTERS = [
    # (set, pattern on the path relative to work/eval, reader)
    ("xray", r"(?:^|/)detector-v(\d+)/model/oof_dev\.csv$", read_xray),
    ("chest_reader", r"(?:^|/)reader-v(\d+)/oof_logits\.npz$", read_chest_reader),
    ("taix", r"(?:^|/)taix-v(\d+)/val_logits\.npz$", read_taix),
    ("ct", r"(?:^|/)segmenter-v(\d+)/oof_fold0\.csv$", read_ct),
    ("spine_xray", r"(?:^|/)slip-crops-v(\d+)/oof\.npz$", read_slip),
    ("foramen", r"(?:^|/)foramen/v(\d+)/oof\.csv$", read_foramen),
    ("axial_stenosis", r"(?:^|/)axial_stenosis/v(\d+)/oof\.csv$", read_axial),
    ("mammo", r"(?:^|/)mammo-v(\d+)/oof\.csv$", read_mammo),
    ("cbis", r"(?:^|/)cbis/v(\d+)/oof\.csv$", read_cbis),
    ("lung", r"(?:^|/)malignancy-v(\d+)/oof\.csv$", read_lung),
]


class Store:
    """The database while a build fills it: one runs row per (set, file), one cases row per (set, case id), one
    errors row per case and run."""

    def __init__(self, con):
        self.con, self.case_ids, self.next_cid = con, {}, 1

    def add(self, set_name, run, version, source, cases):
        rid = self.con.execute("INSERT INTO runs (set_name, run, version, source) VALUES (?, ?, ?, ?)",
                               (set_name, run, version, source)).lastrowid
        known = self.case_ids.setdefault(set_name, {})
        new = [c for c in pd.unique(cases.case) if c not in known]
        if new:
            self.con.executemany("INSERT INTO cases VALUES (?, ?, ?)",
                                 ((self.next_cid + i, set_name, c) for i, c in enumerate(new)))
            known.update((c, self.next_cid + i) for i, c in enumerate(new))
            self.next_cid += len(new)
        cids = [known[c] for c in cases.case]
        self.con.executemany("INSERT INTO errors VALUES (?, ?, ?, ?, ?)",
                             zip(cids, [rid] * len(cids), cases.label.tolist(), cases.score.tolist(),
                                 cases.error.tolist()))


def stream(root, store, only=None, skipped=None):
    """Reads every whitelisted file under root into the store, one file at a time. A file that will not read is
    reported, its run dropped and its path added to `skipped`; the reading goes on. Returns the set names filled."""
    filled = set()
    for rel, path in walk(root):
        if os.path.basename(rel).startswith("candidates"):
            continue        # lung candidate files score candidates, not cases
        for name, pattern, reader in ADAPTERS:
            m = re.search(pattern, rel)
            if not m or (only and name != only):
                continue
            try:
                OPENED.append(path)
                found = reader(path)
            except Exception as err:        # one bad file loses its run, not the build
                print("skipped %s: %s" % (rel, err), file=sys.stderr)
                if skipped is not None:
                    skipped.append(rel)
                break
            # a reader gives one set's cases, or {subset: cases} for one ranking per dataset or finding
            parts = found if isinstance(found, dict) else {"": found}
            version = int(m.group(1))
            for part, cases in parts.items():
                if len(cases):
                    set_name = name + ("." + part if part else "")
                    store.add(set_name, "%s-v%d" % (name, version), version, rel, cases)
                    filled.add(set_name)
            store.con.commit()
            break
    return filled


def summarize(set_name, df, names=None):
    """Hard cases, flipping cases (each list worst first, at most CAP) and the summary for one set. df: one row per
    case and run with columns rid, run, version, case, label, error; names maps df's case to the case id when the case
    column holds the database's case numbers. Returns the hard rows, the flipping rows, the summary and the per-case
    stats (indexed by case, as df has it)."""
    df = df.sort_values(["case", "version", "rid"], kind="stable").reset_index(drop=True)
    stats = df.groupby("case", sort=False).agg(
        runs=("error", "size"), mean_error=("error", "mean"), last_error=("error", "last"), label=("label", "last"),
        first_run=("run", "first"), last_run=("run", "last"))
    wrong = df.error.to_numpy() >= HARD_ERROR
    case = df.case.to_numpy()
    same = np.r_[False, case[1:] == case[:-1]]
    flip = same & ~np.r_[False, wrong[:-1]] & wrong            # right in a run, wrong in the case's next run
    stats["flips"] = pd.Series(flip).groupby(case).sum()
    hard = stats[(stats.runs >= HARD_RUNS) & (stats.mean_error >= HARD_ERROR)]
    flipping = stats[stats.flips > 2]
    per_run = df.groupby(["version", "run"]).error.mean().round(4)
    summary = {"set": set_name, "runs": int(df.rid.nunique()), "cases": int(len(stats)), "hard": int(len(hard)),
               "flipping": int(len(flipping)), "per_run": {run: float(v) for (_ver, run), v in per_run.items()}}
    return entries(set_name, hard, names), entries(set_name, flipping, names), summary, stats


def entries(set_name, stats, names=None):
    """The committed rows of a stats frame, worst first, at most CAP."""
    stats = stats.reset_index().sort_values(["mean_error", "case"], ascending=[False, True]).head(CAP)
    return [{"set": set_name, "case": names[r.case] if names else r.case, "label": float(r.label),
             "runs": int(r.runs), "mean_error": round(float(r.mean_error), 4),
             "last_error": round(float(r.last_error), 4), "first_run": r.first_run, "last_run": r.last_run}
            for r in stats.itertuples()]


def set_frame(con, set_name):
    """One set's rows from the database (rid, run, version, case number, label, score, error), {case number: case id}
    and the set's runs (run, version, source) indexed by rid."""
    runs = pd.read_sql_query("SELECT rid, run, version, source FROM runs WHERE set_name = ?", con,
                             params=(set_name,)).set_index("rid")
    df = pd.read_sql_query('SELECT e.rid, e.cid AS "case", e.label, e.score, e.error FROM cases c '
                           "JOIN errors e USING (cid) WHERE c.set_name = ?", con, params=(set_name,))
    df["run"] = df.rid.map(runs.run)
    df["version"] = df.rid.map(runs.version)
    names = dict(con.execute("SELECT cid, case_id FROM cases WHERE set_name = ?", (set_name,)))
    return df, names, runs


def safe_name(set_name):
    """A file name for a set. Each character outside letters, digits, dot, dash and underscore becomes an underscore;
    when that changes the name, a short hash of the whole name is added so two names that map alike stay apart. The
    same name always gives the same file name."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", set_name)
    if safe == set_name:
        return safe
    return "%s-%s" % (safe, hashlib.sha1(set_name.encode("utf-8")).hexdigest()[:8])


def matrix_path(matrices, set_name):
    """Where one set's matrices live."""
    return os.path.join(matrices, safe_name(set_name) + ".npz")


def write_matrix(path, df, stats, names, runs):
    """Writes one set's matrices to path. Rows are the set's runs, oldest first; columns its cases, sorted by case id;
    a cell the run did not score is NaN. The per-case stats ride along, aligned with case_id. Only one set is in memory
    at a time."""
    runs = runs.reset_index().sort_values(["version", "rid"])
    row = {rid: i for i, rid in enumerate(runs.rid)}
    cids = sorted(stats.index, key=names.get)
    col = {cid: j for j, cid in enumerate(cids)}
    stats = stats.reindex(cids)
    r = df.rid.map(row).to_numpy()
    c = df["case"].map(col).to_numpy()
    label = np.full((len(row), len(col)), np.nan, np.float16)
    score = np.full(label.shape, np.nan, np.float32)
    error = np.full(label.shape, np.nan, np.float16)
    label[r, c] = df.label.to_numpy()
    score[r, c] = df.score.to_numpy()
    error[r, c] = df.error.to_numpy()
    np.savez_compressed(path, case_id=np.array([names[cid] for cid in cids], dtype=str),
                        run=runs.run.to_numpy(dtype=str), version=runs.version.to_numpy(np.int32),
                        source=runs.source.to_numpy(dtype=str), label=label, score=score, error=error,
                        runs=stats.runs.to_numpy(np.int32), mean_error=stats.mean_error.to_numpy(np.float32),
                        last_error=stats.last_error.to_numpy(np.float32), flips=stats.flips.to_numpy(np.int32))


def build(root, out, db=DB, matrices=CASES, keep_sqlite=False):
    """Stages every case of every file under root in db, built aside (so a reader never sees half a table). For each
    set, in turn, it writes <set>.jsonl and the set's matrices; then it writes summary.json over all of them, drops the
    files of a set no longer built, and deletes the staging database unless keep_sqlite. Returns {set: summary}.
    With an input skipped, no set filled, or a set that has records and no input at all (work/ is not in git, so a
    fresh copy has none), it exits with an error and writes and deletes nothing."""
    os.makedirs(os.path.dirname(os.path.abspath(db)), exist_ok=True)
    tmp = db + ".tmp"
    for leftover in (tmp, tmp + "-journal"):
        if os.path.exists(leftover):
            os.remove(leftover)     # a build that was stopped half way
    con = sqlite3.connect(tmp)
    con.execute("PRAGMA journal_mode = OFF")    # a failed build is thrown away whole, so no journal is needed
    con.execute("PRAGMA synchronous = OFF")
    con.executescript(SCHEMA)
    skipped = []
    filled = stream(root, Store(con), skipped=skipped)
    built = {s.split(".")[0] for s in filled}
    recorded = {n.split(".")[0] for n in (os.listdir(out) if os.path.isdir(out) else []) if n.endswith(".jsonl")}
    absent = sorted(recorded & {name for name, _, _ in ADAPTERS} - built)
    why = ("could not read %s" % ", ".join(skipped) if skipped else
           "nothing to build under %s" % root if not filled else
           "no input under %s for %s, which has records" % (root, ", ".join(absent)) if absent else None)
    if why:
        con.close()
        os.remove(tmp)
        raise SystemExit("case ledger not rebuilt, its records are left as they were: " + why)
    con.executescript(INDEXES)
    con.commit()
    os.makedirs(out, exist_ok=True)
    os.makedirs(matrices, exist_ok=True)
    summaries = {}
    for set_name in sorted(filled):
        df, names, runs = set_frame(con, set_name)
        hard, flipping, summary, stats = summarize(set_name, df, names)
        summaries[set_name] = summary
        with open(os.path.join(out, set_name + ".jsonl"), "w", encoding="utf-8", newline="\n") as fh:
            for kind, rows in (("hard", hard), ("flipping", flipping)):
                for e in rows:
                    fh.write(json.dumps(dict(e, kind=kind), sort_keys=True) + "\n")
        write_matrix(matrix_path(matrices, set_name), df, stats, names, runs)
        print("%s: %d runs, %d cases, %d hard, %d flipping" % (set_name, summary["runs"], summary["cases"],
                                                              summary["hard"], summary["flipping"]), flush=True)
    con.close()
    if keep_sqlite:
        os.replace(tmp, db)
    else:
        os.remove(tmp)              # the staging database goes once the matrices are written
        if os.path.exists(db):
            os.remove(db)           # and a database an older build left at the same path
    for name in os.listdir(out):
        if name.endswith(".jsonl") and name[:-len(".jsonl")] not in summaries:
            os.remove(os.path.join(out, name))
    kept = {safe_name(s) + ".npz" for s in summaries}
    for name in os.listdir(matrices):
        if name.endswith(".npz") and name not in kept:
            os.remove(os.path.join(matrices, name))
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summaries, fh, indent=1, sort_keys=True)
    return summaries


def show_hard(set_name, out, limit):
    with open(os.path.join(out, set_name + ".jsonl"), encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if r["kind"] == "hard"]
    print("%-40s %4s %5s %8s %8s  %s" % ("case", "runs", "label", "mean", "last", "first..last"))
    for e in rows[:limit]:
        print("%-40s %4d %5g %8.4f %8.4f  %s..%s" % (e["case"][:40], e["runs"], e["label"], e["mean_error"],
                                                    e["last_error"], e["first_run"], e["last_run"]))
    return 0


def case_rows(db, set_name, cid):
    """(run, label, score, error) of one case in each run that predicted it, oldest first."""
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT r.run, e.label, e.score, e.error FROM cases c JOIN errors e USING (cid) "
                           "JOIN runs r USING (rid) WHERE c.set_name = ? AND c.case_id = ? ORDER BY r.version, r.rid",
                           (set_name, cid)).fetchall()
    finally:
        con.close()


def case_rows_matrix(path, cid):
    """(run, label, score, error) of one case in each run that predicted it, oldest first, from a set's matrices."""
    with np.load(path) as z:
        hit = np.flatnonzero(z["case_id"] == cid)
        if not len(hit):
            return []
        j = hit[0]
        label, score, err, runs = z["label"][:, j], z["score"][:, j], z["error"][:, j], z["run"]
    return [(str(runs[i]), float(label[i]), float(score[i]), float(err[i])) for i in np.flatnonzero(~np.isnan(err))]


def show_case(set_name, cid, db=DB, matrices=CASES):
    """Reads the set's matrices; the staging database answers only when a set has no matrices."""
    path = matrix_path(matrices, set_name)
    if os.path.exists(path):
        seen = case_rows_matrix(path, cid)
    elif os.path.exists(db):
        seen = case_rows(db, set_name, cid)
    else:
        print("no %s or %s: run `build` first" % (path, db))
        return 1
    if not seen:
        print("%s: %s is in no run" % (set_name, cid))
        return 1
    for run, label, score, err in seen:
        print("%-18s label %g  score %.4f  error %.4f" % (run, label, score, err))
    return 0


def show_matrix(set_name, matrices):
    """Prints one set's matrix shapes, their bytes and the share of cells filled."""
    path = matrix_path(matrices, set_name)
    if not os.path.exists(path):
        print("no %s: run `build` first" % path)
        return 1
    with np.load(path) as z:
        print("%s: %d runs x %d cases, %d bytes on disk" % (set_name, z["label"].shape[0], z["label"].shape[1],
                                                           os.path.getsize(path)))
        for key in ("label", "score", "error"):
            mat = z[key]
            print("  %-6s %s %s, %d bytes in memory, %.1f%% filled" % (key, mat.shape, mat.dtype, mat.nbytes,
                                                                     100 * np.mean(~np.isnan(mat))))
    return 0


def put(root, rel, arrays=None, frame=None):
    """Writes one made-up fixture file under root (CSV from frame, NPZ from arrays) and returns its path."""
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if arrays is not None:
        np.savez(path, **arrays)
    else:
        frame.to_csv(path, index=False)
    return path


def selftest():
    """Made-up inputs in a temp folder: the rank rule on a worked case, the hard and flipping rules on hand-made runs,
    every adapter end to end through the database, a stale set file dropped, and a planted denied folder that must
    never be listed or opened."""
    with tempfile.TemporaryDirectory() as tmp:
        root, out, db = os.path.join(tmp, "eval"), os.path.join(tmp, "cases"), os.path.join(tmp, "cases.sqlite")
        mats, out2, mats2 = os.path.join(tmp, "matrices"), os.path.join(tmp, "cases2"), os.path.join(tmp, "matrices2")
        db2 = os.path.join(tmp, "kept.sqlite")

        # ranking: positives 0.9 and 0.4, negatives 0.5 and 0.1; p2 sits under n1 and n1 over p2, the rest are right,
        # and a tie (p 0.3, n 0.3) is no error for either
        r = ranking(["p1", "p2", "n1", "n2"], [1, 1, 0, 0], [0.9, 0.4, 0.5, 0.1]).set_index("case").error
        assert r["p1"] == 0 and r["p2"] == 0.5 and r["n1"] == 0.5 and r["n2"] == 0.0, r
        r = ranking(["p", "n"], [1, 0], [0.3, 0.3]).set_index("case").error
        assert r["p"] == 0 and r["n"] == 0, r

        # hard and flipping on hand-made runs: "a" alternates 0 and 1 (mean 0.5, three right-to-wrong steps), "b" is
        # always right; the rows come in shuffled, as the database gives them
        df = pd.DataFrame([{"rid": v, "run": "xray-v%d" % v, "version": v, "case": c, "label": lab, "error": e}
                           for v in range(1, 7)
                           for c, lab, e in (("a", 1.0, 1.0 if v % 2 == 0 else 0.0), ("b", 0.0, 0.0))])
        hard, flipping, summ, _stats = summarize("xray", df.sample(frac=1.0, random_state=0))
        assert [e["case"] for e in hard] == ["a"] and [e["case"] for e in flipping] == ["a"], (hard, flipping)
        assert hard[0]["first_run"] == "xray-v1" and hard[0]["last_run"] == "xray-v6", hard
        assert summ["cases"] == 2 and summ["hard"] == 1 and summ["flipping"] == 1 and len(summ["per_run"]) == 6, summ

        # one made-up file per adapter
        put(root, "xray/detector-v1/model/oof_dev.csv", frame=pd.DataFrame(
            {"dataset": ["d", "d"], "image": ["a", "b"], "patient": ["1", "2"], "fold": [0, 1],
             "truth": [1, 0], "score": [0.9, 0.1]}))
        put(root, "xray/detector-v2/model/oof_dev.csv", frame=pd.DataFrame(
            {"dataset": ["d", "d", "e", "e"], "image": ["a", "b", "a", "b"], "patient": ["1", "2", "3", "4"],
             "fold": [0, 1, 0, 1], "truth": [1, 0, 0, 1], "score": [0.9, 0.1, 0.8, 0.2]}))
        put(root, "chest/reader-v1/oof_logits.npz", arrays={
            "image": np.array(["a", "b"]), "patient": np.array(["1", "2"]), "fold": np.array([0, 1]),
            "y": np.array([[1, 0], [0, 1]]), "logit": np.array([[2.0, -1.0], [-2.0, -3.0]])})
        put(root, "chest/taix-v1/val_logits.npz", arrays={
            "UID": np.array(["a", "b"]), "PatientID": np.array(["1", "2"]),
            "logits": np.array([0.5, -0.5]), "truth": np.array([1, 0])})
        for k, scan in ((0, "s1"), (1, "s2")):
            put(root, "ct/segmenter-v1/oof_fold%d.csv" % k, frame=pd.DataFrame(
                {"method": ["m", "m"], "split": ["dev", "dev"], "fold": [k, k], "scan": [scan, scan],
                 "structure": ["liver", "spleen"], "in_scope": [1, 1], "drop_reason": ["", ""],
                 "truth_voxels": [100, 0], "pred_voxels": [80, 0], "both_voxels": [70, 0]}))
        put(root, "spine_xray/slip-crops-v1/oof.npz", arrays={
            "ids": np.array(["p1", "p2"]), "fold": np.array([0, 1]),
            "prob": np.array([[0.9, 0.1, 0.2, 0.1, 0.0], [0.1, 0.0, 0.1, 0.0, 0.0]]),
            "level_label": np.zeros((2, 5)), "label": np.array([1, 0])})
        put(root, "spine_mri/foramen/v1/oof.csv", frame=pd.DataFrame(
            {"row": [0, 1, 2], "patient": ["7", "8", "7"], "slice": [3, 4, 3], "level": ["L1-L2", "L2-L3", "L1-L2"],
             "side": ["L", "R", "L"], "grade": [2, 0, 1], "fold": [0, 1, 0], "pred": [2, 3, 2],
             "z0": [0.0, 0.0, 0.0], "z1": [0.0, 0.0, 0.0], "z2": [0.0, 0.0, 0.0]}))   # row 2: slice 3 graded again
        put(root, "spine_mri/axial_stenosis/v1/oof.csv", frame=pd.DataFrame(
            {"row": [0, 1], "patient": ["7", "8"], "structure": ["CCS", "CCS"], "level": ["L1-L2", "L2-L3"],
             "fold": [0, 1], "y_mm": [5.0, 6.0], "p_mm": [5.5, 9.0], "y_grade": [1, 1], "p_grade": [1, 2]}))
        put(root, "mammo/mammo-v1/oof.csv", frame=pd.DataFrame(
            {"path": ["p/a.png", "p/b.png"], "patient": ["1", "2"], "side": ["L", "R"], "view": ["CC", "MLO"],
             "label": [1, 0], "fold": [0, 1], "logit": [1.5, -0.5], "p": [0.8, 0.4]}))
        put(root, "mammo/cbis/v1/oof.csv", frame=pd.DataFrame(
            {"row": [0, 1], "patient": ["1", "2"], "fold": [0, 1], "y": [1, 0], "p": [0.7, 0.3]}))
        put(root, "lung/malignancy-v1/oof.csv", frame=pd.DataFrame(
            {"seriesuid": ["1.2", "1.2"], "coordX": [1.0, 2.0], "coordY": [1.0, 2.0], "coordZ": [1.0, 2.0],
             "diameter_mm": [8.0, 12.0], "label": [1, 0], "p": [0.7, 0.2], "fold": [0, 1], "logit": [0.8, -1.4]}))
        put(root, "lung/nodule-v1/candidates_oof.csv", frame=pd.DataFrame({"x": [1]}))

        # planted denied folder: a whitelisted file whose run would show up if it were read
        put(root, "xray/HOLDOUT/detector-v9/model/oof_dev.csv", frame=pd.DataFrame(
            {"dataset": ["d", "d"], "image": ["a", "b"], "patient": ["1", "2"], "fold": [0, 1],
             "truth": [0, 1], "score": [0.99, 0.01]}))
        # a set file left by an older build, and a half-built database left by a stopped one
        os.makedirs(out)
        open(os.path.join(out, "gone.jsonl"), "w").close()
        open(db + ".tmp", "w").close()

        sets = build(root, out, db, mats)
        assert set(sets) == {"xray.d", "xray.e", "chest_reader.f0", "chest_reader.f1", "taix", "ct", "spine_xray",
                             "foramen", "axial_stenosis", "mammo", "cbis", "lung"}, sorted(sets)
        assert not os.path.exists(os.path.join(out, "gone.jsonl")) and not os.path.exists(db + ".tmp")
        assert not os.path.exists(db), "the staging database is kept without --sqlite"

        # the same build with --sqlite keeps the database; its set files and summary match the first build's
        assert build(root, out2, db2, mats2, keep_sqlite=True) == sets and os.path.exists(db2)
        assert not os.path.exists(db2 + ".tmp")
        for set_name in sets:
            name = set_name + ".jsonl"
            assert open(os.path.join(out, name), encoding="utf-8").read() == \
                open(os.path.join(out2, name), encoding="utf-8").read(), name
        assert open(os.path.join(out, "summary.json"), encoding="utf-8").read() == \
            open(os.path.join(out2, "summary.json"), encoding="utf-8").read()
        for p in OPENED:
            assert not any(denied(seg) for seg in os.path.relpath(p, root).replace("\\", "/").split("/")), p

        # one matrix per set, runs x cases as the summary says, with the per-case stats aligned to case_id
        for set_name, s in sets.items():
            assert os.path.exists(matrix_path(mats, set_name)), set_name
            with np.load(matrix_path(mats, set_name)) as z:
                assert z["label"].shape == (s["runs"], s["cases"]), (set_name, z["label"].shape)
                assert z["score"].shape == z["error"].shape == z["label"].shape, set_name
                assert z["runs"].shape == z["flips"].shape == z["case_id"].shape == (s["cases"],), set_name
        assert sorted(os.listdir(mats)) == sorted(os.path.basename(matrix_path(mats, s)) for s in sets)

        def cell(set_name, run, case, key):
            with np.load(matrix_path(mats, set_name)) as z:
                return float(z[key][list(z["run"]).index(run), list(z["case_id"]).index(case)])

        # hand-made values survive the round trip: e's positive scored 0.2 under its negative 0.8 (error 1), d's 0.9
        assert abs(cell("xray.e", "xray-v2", "b", "score") - 0.2) < 1e-6 and cell("xray.e", "xray-v2", "b", "error") == 1.0
        assert cell("xray.e", "xray-v2", "b", "label") == 1.0 and abs(cell("xray.d", "xray-v2", "a", "score") - 0.9) < 1e-6
        with np.load(matrix_path(mats, "xray.d")) as z:
            assert list(z["run"]) == ["xray-v1", "xray-v2"] and list(z["runs"]) == [2, 2], z["run"]
        assert safe_name("xray.d") == "xray.d"
        unsafe = safe_name("a/b c")
        assert "/" not in unsafe and " " not in unsafe and unsafe == safe_name("a/b c") != safe_name("a_b c")

        def err(set_name, run, case):
            got = [e for r, _lab, _s, e in case_rows(db2, set_name, case) if r == run]
            return got[0] if got else None

        con = sqlite3.connect(db2)
        assert con.execute("SELECT count(*) FROM runs WHERE run = 'xray-v9'").fetchone()[0] == 0
        n = con.execute("SELECT count(*) FROM errors").fetchone()[0]
        lung = con.execute("SELECT count(*) FROM errors JOIN runs USING (rid) WHERE set_name = 'lung'").fetchone()[0]
        con.close()
        # one ranking per dataset: e's positive scored 0.2 under e's negative 0.8 is wrong in e, whatever d holds
        assert err("xray.e", "xray-v2", "b") == 1.0 and err("xray.d", "xray-v2", "a") == 0.0
        assert abs(err("ct", "ct-v1", "s1|liver") - (1 - 140 / 180)) < 1e-9
        assert err("ct", "ct-v1", "s1|spleen") is None
        assert lung == 2, lung
        assert sets["xray.d"]["runs"] == 2 and sets["xray.d"]["cases"] == 2, sets["xray.d"]
        assert sets["xray.d"]["per_run"] == {"xray-v1": 0.0, "xray-v2": 0.0}, sets["xray.d"]
        with np.load(matrix_path(mats, "foramen")) as z:          # a slice graded twice is two cases, both kept
            assert sorted(z["case_id"]) == ["7:L1-L2:L:3", "7:L1-L2:L:3#2", "8:L2-L3:R:4"], z["case_id"]
            assert sorted(z["label"][0].tolist()) == [0.0, 1.0, 2.0], z["label"]
        summary = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
        assert set(summary) == set(sets), summary.keys()
        for set_name in sets:
            assert os.path.exists(os.path.join(out, set_name + ".jsonl")), set_name

        # the case command reads the matrices (the database is gone there), and falls back to the database without them
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert show_case("ct", "s1|liver", db, mats) == 0
        assert "ct-v1" in buf.getvalue() and "error 0.2222" in buf.getvalue(), buf.getvalue()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert show_case("ct", "s1|liver", db2, os.path.join(tmp, "nowhere")) == 0
        assert "ct-v1" in buf.getvalue(), buf.getvalue()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert show_matrix("xray.d", mats) == 0
        assert "2 runs x 2 cases" in buf.getvalue(), buf.getvalue()
        print("selftest ok: %d sets, %d case rows, the denied folder never opened" % (len(sets), n))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-case error ledger for the development out-of-fold predictions.")
    ap.add_argument("--selftest", action="store_true", help="run the made-up-input checks and exit")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build", help="write work/cases/<set>.npz, records/cases/<set>.jsonl and summary.json")
    b.add_argument("--root", default=WORK_EVAL)
    b.add_argument("--out", default=OUT)
    b.add_argument("--db", default=DB)
    b.add_argument("--matrices", default=CASES)
    b.add_argument("--sqlite", action="store_true", help="keep the staging database at --db")
    h = sub.add_parser("hard", help="print a set's hard cases, worst first")
    h.add_argument("set")
    h.add_argument("--out", default=OUT)
    h.add_argument("--limit", type=int, default=50)
    c = sub.add_parser("case", help="print one case's label, score and error in each run")
    c.add_argument("set")
    c.add_argument("id")
    c.add_argument("--db", default=DB)
    c.add_argument("--matrices", default=CASES)
    m = sub.add_parser("matrix", help="print a set's matrix shapes, bytes and share of cells filled")
    m.add_argument("set")
    m.add_argument("--matrices", default=CASES)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.cmd == "build":
        build(args.root, args.out, args.db, args.matrices, args.sqlite)
        return 0
    if args.cmd == "hard":
        return show_hard(args.set, args.out, args.limit)
    if args.cmd == "case":
        return show_case(args.set, args.id, args.db, args.matrices)
    if args.cmd == "matrix":
        return show_matrix(args.set, args.matrices)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
