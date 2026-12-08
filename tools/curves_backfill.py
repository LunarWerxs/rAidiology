"""Backfill training curves from old logs into records/curves/<kind>.jsonl.gz.

The runs of the past left their per-epoch numbers in logs under work/. Each parser
below mirrors one trainer's own per-epoch print statement: the regex is that print's
format string read back, and the entry names the file and line it comes from. When a
trainer changes its print, change its entry here too.

Version and fold come from the log's own lines, read top to bottom:
  - "== v101: ..." starts a run of version 101 (the detector's run header); with no
    such header the version comes from a "-vN" or "_vN" name in the log's path.
  - "fold 3: ..." sets the current fold; epoch lines that carry their own fold
    ("fold 3 epoch 2/48: ...") use that instead.
  - A line whose x does not go up (epoch 1 again after epoch 9) starts a new run of
    the same fold, so a resumed or re-run fold is kept apart.

One output row per run: {"kind", "run", "version", "fold", "source", "at", "series"}.
`at` is the first ISO timestamp in the log's first 200 lines, else the file's mtime.
Series names follow the contract: train.loss, val.<metric>, epoch_s, items_per_s,
and the @step suffix for per-step points. Logs whose path has a segment or name
containing test, look, lungx, final or holdout are never opened.

Usage:
    python tools/curves_backfill.py
    python tools/curves_backfill.py --work work --out records/curves
    python tools/curves_backfill.py --selftest
"""

import argparse
import datetime
import gzip
import json
import math
import os
import re
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DENY = ("test", "look", "lungx", "final", "holdout")

HEADER = re.compile(r"^== v(\d+)\b")
FOLD_LINE = re.compile(r"^fold (\d+): ")
VERSION_IN_PATH = re.compile(r"[-_]v(\d+)\b")
ISO = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")
REDACT_KV = re.compile(r"(key|token|secret|password|passwd|auth)\s*[=:]\s*\S+", re.I)
REDACT_RUN = re.compile(r"[A-Za-z0-9+/]{32,}")

# Each parser: the print it mirrors (source), the regex that reads its output back,
# the series it fills (name template, named group), and where the kind comes from.
# by_path lists (substring, kind) pairs tried on the log's path, because some
# trainers print the same line and the line alone does not name the trainer.
PARSERS = [
    {"kind": "detector", "by_path": [("vit", "vit_detector")],
     "source": ["modalities/xray/eval/detector.py:1014", "modalities/xray/eval/vit_detector.py:222"],
     "regex": r"^\s+epoch\s+(?P<x>\d+)\s+loss\s+(?P<loss>\S+)\s+val auroc\s+(?P<auroc>\S+)\s+(?P<s>\S+) s",
     "series": [("train.loss", "loss"), ("val.auroc", "auroc"), ("epoch_s", "s")]},
    {"kind": "detector", "by_path": [("vit", "vit_detector")],
     "source": ["modalities/xray/eval/detector.py:1006", "modalities/xray/eval/vit_detector.py:227"],
     "regex": r"^\s+epoch\s+(?P<x>\d+)\s+loss\s+(?P<loss>\S+)\s+(?P<s>\S+) s",
     "series": [("train.loss", "loss"), ("epoch_s", "s")]},
    {"kind": "mae", "by_path": [("mae_xr", "mae_xr")],
     "source": ["modalities/xray/eval/mae_xr.py:423", "modalities/chest_xray/eval/mae.py:486"],
     "regex": r"^epoch\s+(?P<x>\d+)[^\n]*?\s+loss\s+(?P<loss>\S+)\s+(?P<s>\S+) s\s+(?P<ips>\S+) pictures/s",
     "series": [("train.loss", "loss"), ("epoch_s", "s"), ("items_per_s", "ips")]},
    {"kind": "reader", "by_path": [("taix", "taix"), ("mae", "mae")],
     "source": ["modalities/chest_xray/eval/reader.py:963", "modalities/chest_xray/eval/taix.py:722",
                "modalities/chest_xray/eval/mae.py:620"],
     "regex": r"^\s+epoch\s+(?P<x>\d+)\s+loss\s+(?P<loss>\S+)\s+early-stop auroc\s+(?P<auroc>\S+)\s+(?P<s>\S+) s",
     "series": [("train.loss", "loss"), ("val.auroc", "auroc"), ("epoch_s", "s")]},
    {"kind": "simsiam",
     "source": ["modalities/chest_xray/eval/simsiam.py:609"],
     "regex": r"^\s+epoch\s+(?P<x>\d+)\s+loss\s+(?P<loss>\S+)\s+z_std\s+\S+\s+\(healthy\s+\S+\)\s+(?P<s>\S+) s",
     "series": [("train.loss", "loss"), ("epoch_s", "s")]},
    {"kind": "corners", "by_path": [("refine", "corners_refine")],
     "source": ["modalities/spine_xray/eval/corners.py:534", "modalities/spine_xray/eval/corners_refine.py:336"],
     "regex": r"^\s+epoch\s+(?P<x>\d+)\s+loss\s+(?P<loss>\S+)\s+corner miss on training batches\s+(?P<miss>\S+) px"
              r"(?: \(canvas\))?\s+(?P<s>\S+) s",
     "series": [("train.loss", "loss"), ("train.corner_miss_px", "miss"), ("epoch_s", "s")]},
    {"kind": "corners", "by_path": [("refine", "corners_refine")],
     "source": ["modalities/spine_xray/eval/corners.py:561"],
     "regex": r"^\s+fold (?P<fold>\d+) epoch (?P<x>\d+) \((?P<s>\S+) s\): (?P<miss>\S+) px corner miss",
     "series": [("val.corner_miss_px", "miss"), ("epoch_s", "s")]},
    {"kind": "cbis", "by_path": [("mammo", "mammo")],
     "source": ["modalities/mammo/eval/cbis.py:566", "modalities/mammo/eval/mammo.py:1556"],
     "regex": r"^fold (?P<fold>\d+) epoch (?P<x>\d+)/\d+: loss (?P<loss>\S+), early-stop AUROC (?P<auroc>\S+)"
              r" \(best \S+\), (?P<s>\S+) s",
     "series": [("train.loss", "loss"), ("val.auroc", "auroc"), ("epoch_s", "s")]},
    {"kind": "axial_stenosis",
     "source": ["modalities/spine_mri/eval/axial_stenosis.py:565"],
     "regex": r"^\s+fold (?P<fold>\d+) epoch\s+(?P<x>\d+) loss (?P<loss>\S+) stop-set MAE (?P<mae>\S+) mm",
     "series": [("train.loss", "loss"), ("val.mae_mm", "mae")]},
    {"kind": "foramen",
     "source": ["modalities/spine_mri/eval/foramen.py:770"],
     "regex": r"^\s+fold (?P<fold>\d+) epoch\s+(?P<x>\d+) loss (?P<loss>\S+) stop-set QWK (?P<qwk>\S+)",
     "series": [("train.loss", "loss"), ("val.qwk", "qwk")]},
    {"kind": "segmenter",
     "source": ["modalities/ct/eval/segmenter.py:1506"],
     "regex": r"^\s+fold (?P<fold>\d+) step (?P<x>\d+) of \d+ \((?P<mm>\S+) mm\), loss (?P<loss>\S+)",
     "series": [("train.loss@step", "loss")]},
    {"kind": "segmenter",
     "source": ["modalities/ct/eval/segmenter.py:1532"],
     "regex": r"^\s+fold (?P<fold>\d+) step (?P<x>\d+) \((?P<mm>\S+) mm phase\): (?P<dice>\S+) mean Dice",
     "series": [("val.dice_{mm}mm@step", "dice")]},
]
for _spec in PARSERS:
    _spec["re"] = re.compile(_spec["regex"])


def denied(name):
    low = name.lower()
    return any(word in low for word in DENY)


def redact(text):
    text = REDACT_KV.sub(lambda m: m.group(1) + "=[redacted]", text)
    return REDACT_RUN.sub("[redacted]", text)


def version_from_path(rel):
    # The closest "-vN" in the path wins, so work/eval/xray/detector-v101/... gives 101.
    for part in reversed(rel.split("/")):
        found = VERSION_IN_PATH.search(part)
        if found:
            return int(found.group(1))
    return None


def classify(line, rel):
    low = rel.lower()
    for spec in PARSERS:
        m = spec["re"].match(line)
        if m:
            kind = spec["kind"]
            for word, alt in spec.get("by_path", ()):
                if word in low:
                    kind = alt
                    break
            return spec, kind, m
    return None, None, None


def run_label(kind, version, fold, idx):
    parts = [kind]
    if version is not None:
        parts.append("v%d" % version)
    if fold is not None:
        parts.append("fold %d" % fold)
    if idx:
        parts.append("(run %d)" % (idx + 1))
    return " ".join(parts)


def parse_file(path, rel):
    version = version_from_path(rel)
    fold = None
    at = None
    runs = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for n, raw in enumerate(fh):
            line = raw.rstrip("\r\n")
            if at is None and n < 200:
                found = ISO.search(line)
                if found:
                    at = found.group(0).replace(" ", "T")
            head = HEADER.match(line)
            if head:
                version, fold = int(head.group(1)), None
                continue
            start = FOLD_LINE.match(line)
            if start:
                fold = int(start.group(1))
                continue
            spec, kind, m = classify(line, rel)
            if spec is None:
                continue
            gd = m.groupdict()
            row_fold = int(gd["fold"]) if gd.get("fold") is not None else fold
            x = int(gd["x"])
            values = {}
            for name, group in spec["series"]:
                try:
                    v = float(gd[group])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(v):
                    values[name.format(**gd)] = v
            if not values:
                continue
            # A run is one fold of one version. An x that goes back, or a repeat of a
            # series already in the segment, starts a new run of the same fold.
            segs = runs.setdefault((kind, version, row_fold), [])
            if not segs or x < segs[-1]["last"] or (x == segs[-1]["last"] and set(values) & set(segs[-1]["series"])):
                segs.append({"last": x, "series": {}})
            seg = segs[-1]
            seg["last"] = x
            for name, v in values.items():
                seg["series"].setdefault(name, []).append([x, v])
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")
    rows = []
    for (kind, version_, fold_), segs in runs.items():
        for idx, seg in enumerate(segs):
            rows.append({"kind": kind, "run": run_label(kind, version_, fold_, idx), "version": version_,
                         "fold": fold_, "source": redact(rel), "at": at or mtime, "series": seg["series"]})
    return rows


def log_paths(work):
    for root, dirs, files in os.walk(work):
        dirs[:] = [d for d in dirs if not denied(d)]
        for name in files:
            if name.lower().endswith((".log", ".out")) and not denied(name):
                yield os.path.join(root, name)


def backfill(work, out_dir):
    kinds = {}
    for path in log_paths(work):
        rel = os.path.relpath(path, work).replace(os.sep, "/")
        try:
            rows = parse_file(path, rel)
        except Exception:
            # One unreadable log drops only itself.
            continue
        for row in rows:
            kinds.setdefault(row["kind"], []).append(row)
    os.makedirs(out_dir, exist_ok=True)
    counts = {}
    for kind, rows in sorted(kinds.items()):
        rows.sort(key=lambda r: (r["at"], r["source"], r["run"]))
        target = os.path.join(out_dir, kind + ".jsonl.gz")
        with gzip.open(target, "wt", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        counts[kind] = len(rows)
    return counts


def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "work")
        out = os.path.join(tmp, "curves")
        os.makedirs(os.path.join(work, "eval", "detector-v7"))
        os.makedirs(os.path.join(work, "final"))
        lines = [
            "== v7: version 1's recipe, seed 1 10:00:00",
            "fold 0: train 100, early-stop 20, predict 30 images (pos_weight 0.7)",
            "  epoch  1  loss 0.5000  val auroc 0.8000  99 s",
            "  epoch  2  loss 0.4000  val auroc 0.9000  20 s",
            "fold 0: resumed mid-fold at epoch 1 of 2",
            "  epoch  1  loss 0.3500  val auroc 0.8500  20 s",
            "fold 1: train 100, early-stop 20, predict 30 images (pos_weight 0.7)",
            "  epoch  1  loss 0.3000  val auroc 0.7000  21 s",
            "trained: x",
        ]
        with open(os.path.join(work, "eval", "detector-v7", "run.log"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        with open(os.path.join(work, "final", "run.log"), "w", encoding="utf-8") as fh:
            fh.write("  epoch  1  loss 9.0000  val auroc 0.1000  99 s\n")
        counts = backfill(work, out)
        assert counts == {"detector": 3}, counts
        with gzip.open(os.path.join(out, "detector.jsonl.gz"), "rt", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        assert all(r["version"] == 7 and r["at"] for r in rows), rows
        assert not any("final" in r["source"] for r in rows), rows
        by_run = {r["run"]: r for r in rows}
        assert by_run["detector v7 fold 0"]["series"]["train.loss"] == [[1, 0.5], [2, 0.4]], rows
        assert by_run["detector v7 fold 0 (run 2)"]["series"]["val.auroc"] == [[1, 0.85]], rows
        assert by_run["detector v7 fold 1"]["fold"] == 1, rows
        print("selftest ok: detector backfill rows %d, runs %s" % (len(rows), sorted(by_run)))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Backfill training curves from old logs (format 2).")
    parser.add_argument("--work", default=os.path.join(REPO, "work"), help="folder to read logs from")
    parser.add_argument("--out", default=os.path.join(REPO, "records", "curves"), help="folder to write kind files to")
    parser.add_argument("--selftest", action="store_true", help="run on made-up logs in a temp folder")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    counts = backfill(args.work, args.out)
    for kind, n in sorted(counts.items()):
        print("%s: %d run(s)" % (kind, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
