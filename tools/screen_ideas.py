"""Screen stage: a cheap test in front of a full fleet run, for one modality at a time (mammography CMMD first).

Idea (owner, 2026-11-08): test many tiny ideas cheaply, and send only the ones that show a real gain to a full run.
Two rungs:
  1. probe: the kept model's per-picture scores on the DEVELOPMENT pictures, saved ONCE to a JSON file by the fleet's
     feature pass. An idea about a head, a loss, a blend, calibration, a threshold or test-time handling is then scored
     on CPU in seconds against the control, paired on the same pictures. Delta = AUC(candidate) - AUC(control),
     interval = paired bootstrap over pictures. PASS only when the interval's low end is above 0 (the same bar the
     full runs use: "the pass needs the CI low end above 0").
  2. small run: an idea that changes training gets a fixed cheap recipe (a slice of development data, low resolution,
     one fold, one small GPU, a few minutes), always paired with the control trained the same cheap way and the same
     seed. recipe() below only writes the pair of specs; running them is a fleet job and is not done here.

Stdlib only (no numpy here). Dev pictures only: a features file whose name holds a test-set word is refused.

A features file is JSON: {"modality": "mammo", "labels": [0,1,...], "pictures": ["id", ...],
  "scores": {"control": [..], "<variant>": [..], ...}}; every list has one value per picture, in the same order.

How a new idea is screened in one command (rung 1):
  python tools/screen_ideas.py probe --features work/screen/mammo/dev_features.json --idea 201 \
      --candidate <variant key in scores> [--control control] [--how probe]
  It prints the verdict and appends a line to data/screen/results.jsonl. It never writes the idea rows; the GPU
  runner's record (tools/screen_record.py) takes the pass/fail marks once it lands. The variant key must already be in the features file (the fleet's feature pass writes
  the scores for it); a variant that needs training goes to rung 2 instead: python tools/screen_ideas.py recipe --idea N.

  python tools/screen_ideas.py calibrate         rebuild data/screen/calibration.json from the ledger's full verdicts
                                                 and the screen rows already written, and print the summary
  python tools/screen_ideas.py selftest          the checks, on made-up data

Usage details are in the functions below.
"""
import argparse
import datetime
import io
import json
import math
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDEAS = os.path.join(ROOT, "records", "ideas", "ideas.jsonl")
RESULTS = os.path.join(ROOT, "data", "screen", "results.jsonl")
CALIBRATION = os.path.join(ROOT, "data", "screen", "calibration.json")
TEST_WORDS_RE = re.compile(r"test|look|lungx|final|holdout", re.I)
MODALITY = "mammo"
BOOT = 2000
PASS_LOW = 0.0


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def auc(labels, scores):
    """Mann-Whitney AUC with average ranks for ties. Needs both classes present."""
    pairs = sorted(zip(scores, labels))
    n = len(pairs)
    pos = sum(1 for _, y in pairs if y == 1)
    neg = n - pos
    if pos == 0 or neg == 0:
        raise ValueError("both classes must be present in the development pictures")
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        rank_sum += avg * sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def paired_delta(labels, control, candidate, boot=BOOT, seed=0):
    """AUC(candidate) - AUC(control) on the same pictures, with a paired bootstrap 80% interval."""
    if not (len(labels) == len(control) == len(candidate)) or not labels:
        raise ValueError("labels, control and candidate need one value per picture, and at least one")
    delta = auc(labels, candidate) - auc(labels, control)
    rng = random.Random(seed)
    n = len(labels)
    draws = []
    for _ in range(boot):
        idx = [rng.randrange(n) for _ in range(n)]
        lb = [labels[i] for i in idx]
        if 0 < sum(lb) < n:
            draws.append(auc(lb, [candidate[i] for i in idx]) - auc(lb, [control[i] for i in idx]))
    draws.sort()
    if not draws:
        return {"delta": delta, "lo": None, "hi": None, "verdict": "fail", "reason": "bootstrap had no two-class sample"}
    lo = draws[int(0.1 * (len(draws) - 1))]
    hi = draws[int(0.9 * (len(draws) - 1))]
    verdict = "pass" if lo > PASS_LOW else "fail"
    return {"delta": delta, "lo": lo, "hi": hi, "verdict": verdict}


def recipe(idea, variant, control_cfg, cand_cfg, seed=0):
    """Rung 2: the small-run pair. Both specs share everything but the one changed setting, and the same seed."""
    base = {"modality": MODALITY, "idea": idea, "folds": [0], "seed": seed, "slice": "dev-slice-20pct",
            "resolution": "low", "gpu": "one small", "minutes": 5}
    ctrl = dict(base, role="control", change=control_cfg)
    cand = dict(base, role="candidate", change=cand_cfg, variant=variant)
    return [ctrl, cand]


def append_result(rec, path=RESULTS):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_features(path):
    if TEST_WORDS_RE.search(os.path.basename(path)):
        raise SystemExit("refused: %s names a test set; the screen reads development pictures only" % path)
    with io.open(path, encoding="utf-8") as f:
        d = json.load(f)
    n = len(d["labels"])
    for k, v in d["scores"].items():
        if len(v) != n:
            raise SystemExit("scores[%s] has %d values for %d pictures" % (k, len(v), n))
    return d


def cmd_probe(a):
    d = load_features(a.features)
    if a.candidate not in d["scores"] or a.control not in d["scores"]:
        raise SystemExit("keys %s and %s must be in the features file: %s" % (a.control, a.candidate, sorted(d["scores"])))
    t0 = datetime.datetime.now()
    r = paired_delta(d["labels"], d["scores"][a.control], d["scores"][a.candidate], seed=a.seed)
    secs = (datetime.datetime.now() - t0).total_seconds()
    screen = {"verdict": r["verdict"], "delta": round(r["delta"], 4),
              "lo": None if r["lo"] is None else round(r["lo"], 4),
              "hi": None if r["hi"] is None else round(r["hi"], 4),
              "how": "probe", "at": now(), "variant": a.candidate, "control": a.control,
              "pictures": len(d["labels"]), "seconds": round(secs, 3), "usd": 0.0}
    # no write to the idea rows: the GPU runner's record (tools/screen_record.py, when it lands) takes the pass/fail marks
    append_result(dict(screen, idea=str(a.idea)))
    print(json.dumps(screen))
    return 0


def cmd_recipe(a):
    pair = recipe(str(a.idea), a.variant, a.control_change, a.change, seed=a.seed)
    print(json.dumps(pair, indent=1))
    return 0


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (vx * vy) if vx and vy else None


def summarise(entries, min_entries=8):
    both = [e for e in entries if e["screen_verdict"] in ("pass", "fail") and e["full_verdict"] in ("kept", "not_kept")]
    # Only ideas the screen actually judged count: an unscreened winner is not a winner the screen missed.
    kept = [e for e in both if e["full_verdict"] == "kept"]
    lost = [e for e in both if e["full_verdict"] == "not_kept"]
    winners_passed = sum(1 for e in kept if e["screen_verdict"] == "pass")
    losers_cut = sum(1 for e in lost if e["screen_verdict"] == "fail")
    usd = [e["full_usd"] for e in lost if e["screen_verdict"] == "fail" and e.get("full_usd") is not None]
    rho = None
    pts = [e for e in both if e.get("screen_delta") is not None and e.get("full_delta") is not None]
    if len(pts) >= 3:
        rho = spearman([e["full_delta"] for e in pts], [e["screen_delta"] for e in pts])
    summary = {"n": len(both), "winners_passed": winners_passed, "winners": len(kept),
               "losers_cut": losers_cut, "losers": len(lost),
               "rank_agreement": None if rho is None else round(rho, 3),
               "full_usd_saved": round(sum(usd), 2) if usd else None}
    reasons = []
    if len(both) < min_entries:
        reasons.append("only %d ideas with both verdicts (need %d)" % (len(both), min_entries))
    if not kept or winners_passed < 0.8 * len(kept):
        reasons.append("passes %d of %d full-run winners (need 80%%)" % (winners_passed, len(kept)))
    if not lost or losers_cut < 0.8 * len(lost):
        reasons.append("cuts %d of %d full-run losers (need 80%%)" % (losers_cut, len(lost)))
    if rho is None or rho < 0.6:
        reasons.append("rank agreement %s (need 0.6)" % summary["rank_agreement"])
    summary["trusted"] = not reasons
    summary["reason"] = "; ".join(reasons) if reasons else "meets the bar on the calibration set"
    return summary


def full_entry(row):
    r = row.get("result") or {}
    v = row.get("verdict")
    return {"id": str(row["id"]), "title": (row.get("title") or "")[:120],
            "full_verdict": v, "full_delta": r.get("value"),
            "full_lo": r.get("lo"), "full_hi": r.get("hi"),
            "full_usd": None, "full_usd_note": "not in the ledger rows; card_s only",
            "card_s": row.get("card_s"),
            "screen_verdict": None, "screen_delta": None, "screen_lo": None, "screen_hi": None,
            "screen_seconds": None, "screen_usd": None, "screen_how": None}


def cmd_calibrate(a):
    with io.open(IDEAS, encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    screened = {}
    if os.path.exists(RESULTS):
        with io.open(RESULTS, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    screened[rec["idea"]] = rec
    entries = []
    for row in rows:
        if row.get("modality") != MODALITY or row.get("verdict") not in ("kept", "not_kept"):
            continue
        if (row.get("result") or {}).get("value") is None:
            continue
        e = full_entry(row)
        s = screened.get(e["id"])
        if s:
            e.update(screen_verdict=s["verdict"], screen_delta=s["delta"], screen_lo=s["lo"], screen_hi=s["hi"],
                     screen_seconds=s["seconds"], screen_usd=s["usd"], screen_how=s["how"])
        entries.append(e)
    summary = summarise(entries)
    out = {"modality": MODALITY, "built": now(), "ideas": entries, "summary": summary,
           "holdout": "none held out yet: the screen has no rung-1 scores for these ideas (the feature pass is not run)"}
    os.makedirs(os.path.dirname(CALIBRATION), exist_ok=True)
    with io.open(CALIBRATION, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(summary))
    print("%d ideas -> %s" % (len(entries), CALIBRATION))
    return 0


def selftest():
    import tempfile
    # AUC on a hand-checked case: perfect separation gives 1, reversed gives 0, all ties give 0.5
    assert abs(auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-12
    assert abs(auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) - 0.0) < 1e-12
    assert abs(auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-12
    # a candidate that adds real signal passes; a candidate equal to the control fails (interval spans 0)
    rng = random.Random(1)
    labels = [i % 2 for i in range(400)]
    control = [y * 0.6 + rng.gauss(0, 1) for y in labels]
    better = [c + 0.8 * y for c, y in zip(control, labels)]
    assert paired_delta(labels, control, better, boot=300)["verdict"] == "pass"
    assert paired_delta(labels, control, list(control), boot=300)["verdict"] == "fail"
    # a feature file named like a test set is refused
    tmp = tempfile.mkdtemp(prefix="screen_selftest_")
    bad = os.path.join(tmp, "test_features.json")
    with io.open(bad, "w", encoding="utf-8") as f:
        json.dump({"labels": [0, 1], "scores": {"control": [0.1, 0.2]}}, f)
    try:
        load_features(bad)
        raise AssertionError("a test-set file name was not refused")
    except SystemExit:
        pass
    # calibration summary: 2 winners (1 passed), 2 losers (1 cut), ranks agree
    es = [{"full_verdict": "kept", "screen_verdict": "pass", "full_delta": 0.02, "screen_delta": 0.03, "full_usd": 5},
          {"full_verdict": "kept", "screen_verdict": "fail", "full_delta": 0.01, "screen_delta": -0.01, "full_usd": 5},
          {"full_verdict": "not_kept", "screen_verdict": "fail", "full_delta": -0.02, "screen_delta": -0.02, "full_usd": 7},
          {"full_verdict": "not_kept", "screen_verdict": "pass", "full_delta": -0.03, "screen_delta": 0.01, "full_usd": 3}]
    s = summarise(es, min_entries=4)
    assert s["winners_passed"] == 1 and s["losers_cut"] == 1 and s["full_usd_saved"] == 7 and s["trusted"] is False
    print("selftest ok")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="rung 1: score a saved candidate against the control on dev pictures")
    p.add_argument("--features", required=True)
    p.add_argument("--idea", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--control", default="control")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_probe)
    r = sub.add_parser("recipe", help="rung 2: write the paired small-run specs (control and candidate)")
    r.add_argument("--idea", required=True)
    r.add_argument("--variant", required=True)
    r.add_argument("--change", required=True, help="the candidate's changed setting, as text")
    r.add_argument("--control-change", default="control (as the kept recipe)")
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(fn=cmd_recipe)
    c = sub.add_parser("calibrate", help="rebuild data/screen/calibration.json and print its summary")
    c.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=lambda a: selftest())
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
