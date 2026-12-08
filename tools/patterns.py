"""Mine the records for patterns and write a markdown report with plain-English suggestions.

Reads what the other records builders write: ledger/*.jsonl rows (numbers, series, settings, invocation, failure),
records/ideas/ideas.jsonl, records/incidents/incidents.jsonl, records/curves/*.jsonl.gz, records/cases/summary.json and
records/cases/<set>.jsonl. The CT section reads work/cases/ct.npz and the TotalSegmentator meta.csv (its path comes from
modalities/ct/eval/datasets.py); every meta.csv row whose split is test is skipped before any other field is read.
Section 9 reads the CT per-case files (segmenter-vN/oof_fold<k>.csv) for reference voxel counts, section 10 the
chest_reader matrices and the NIH index (only the pictures in those matrices are kept), section 11 the axial_stenosis
out-of-fold files. The paths come from case_ledger and the datasets modules, whose walks prune the test-named files.
Every input may be missing: section 0 says what it lacked. Nothing here reads a test set or a
checkpoint: any path with a segment or name containing test, look, lungx, final or holdout is skipped (so
ledger/final_eval.jsonl is never read). Text from the rows is redacted before it is printed.

Sections: 1 ideas, 2 time, 3 incidents, 4 curves, 5 cases, 6 coverage, 7 forecast calibration, 8 CT difficulty by study
type, 9 CT error by reference structure size, 10 NIH chest X-ray hard share by follow-up and view, 11 axial stenosis
uncapped millimetre error, 12 suggestions. Each suggestion line says the rule that produced it and the
numbers it used. Rules need at least 5 items (MIN_N) before they speak.

Usage: python tools/patterns.py [--since 2026-10-13] [--write FILE] [--json]
       python tools/patterns.py --selftest
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ideas_register import DECIDED  # noqa: E402  (the one owner of which verdicts are decided)

DENY =("test", "look", "lungx", "final", "holdout")
SECRET = re.compile(r"(key|token|secret|password|passwd|auth)\s*[=:]\s*\S+", re.I)
LONG_HEX_B64 = re.compile(r"[A-Za-z0-9+/]{32,}={0,2}")
IDEA_REF = re.compile(r"\bidea[s]?\s+(\d+[a-z]?)\b", re.I)
LOWER_IS_BETTER = re.compile(r"loss|err|mae|rmse|cost", re.I)
SURVIVED = ("kept", "not_kept", "passed_stage1")
MIN_N = 5          # a rule needs at least this many items before it speaks
CAPTURE = "2026-10-14"  # ledger rows carry telemetry, invocation and failure records from this day on (records 10x)
MIN_EPOCHS = 5     # a run needs at least this many validation points to be scored


def redact(text):
    text = SECRET.sub(lambda m: m.group(1) + "=<redacted>", str(text))
    return LONG_HEX_B64.sub("<redacted>", text)


def denied(root, path):
    # The test-set rule: no segment (folder or file name) may contain one of DENY. Checked relative to the repo root
    # so a parent folder with such a word elsewhere on disk does not block everything.
    rel = os.path.relpath(path, root).replace("\\", "/").lower()
    return any(tok in seg for seg in rel.split("/") for tok in DENY)


def num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(x) else None


def sub(d, key):
    v = d.get(key) if isinstance(d, dict) else None
    return v if isinstance(v, dict) else {}


def numbers_of(row):
    return sub(row, "numbers")


def metric(row, key):
    entry = numbers_of(row).get(key)
    return num(entry.get("value")) if isinstance(entry, dict) else num(entry)


def card_seconds(row):
    # Card seconds are the run's seconds minus the time it waited for the card (contract: card_wait_s).
    secs = num(row.get("seconds"))
    if secs is None:
        return None, 0.0
    wait = metric(row, "card_wait_s") or 0.0
    return max(0.0, secs - wait), wait


def series_names(row):
    s = row.get("series")
    return sorted(s) if isinstance(s, dict) else []


def points(row, name):
    raw = sub(row, "series").get(name)
    out = []
    if isinstance(raw, list):
        for p in raw:
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                out.append((x, y))
    return sorted(out)


class Inputs:
    """Reads the record files and keeps a note of each one it could not use."""

    def __init__(self, root):
        self.root = root
        self.notes = []

    def rel(self, path):
        return os.path.relpath(path, self.root).replace("\\", "/")

    def read_jsonl(self, rel):
        path = os.path.join(self.root, rel)
        if denied(self.root, path):
            self.notes.append(f"{rel}: skipped by the test-set rule")
            return None
        if not os.path.exists(path):
            self.notes.append(f"{rel}: missing")
            return None
        opener = gzip.open if path.endswith(".gz") else open
        rows, bad = [], 0
        try:
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        bad += 1
        except (OSError, ValueError) as err:
            self.notes.append(f"{rel}: unreadable ({type(err).__name__})")
            return None
        if bad:
            self.notes.append(f"{rel}: {bad} unparseable lines skipped")
        return [r for r in rows if isinstance(r, dict)]

    def read_json(self, rel):
        path = os.path.join(self.root, rel)
        if denied(self.root, path):
            self.notes.append(f"{rel}: skipped by the test-set rule")
            return None
        if not os.path.exists(path):
            self.notes.append(f"{rel}: missing")
            return None
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError) as err:
            self.notes.append(f"{rel}: unreadable ({type(err).__name__})")
            return None

    def ledger_rows(self):
        rows = []
        for path in sorted(glob.glob(os.path.join(self.root, "ledger", "*.jsonl"))):
            stem = os.path.basename(path)[:-len(".jsonl")]
            for row in self.read_jsonl(self.rel(path)) or []:
                row = dict(row)
                row.setdefault("kind", stem)
                rows.append(row)
        return rows

    def curve_rows(self):
        rows = []
        for path in sorted(glob.glob(os.path.join(self.root, "records", "curves", "*.jsonl.gz"))):
            rows += self.read_jsonl(self.rel(path)) or []
        return rows


# ---------- section 1: ideas ----------

def kept(idea):
    return idea.get("verdict") == "kept"


def categories_of(idea):
    cats = idea.get("categories")
    return [str(c) for c in cats] if isinstance(cats, list) and cats else ["uncategorised"]


def modality_of(idea):
    return [str(idea.get("modality") or "unknown")]


def moonshot_of(idea):
    flag = idea.get("moonshot")
    return ["moonshot" if flag is True else "not moonshot" if flag is False else "unknown"]


def tally(ideas, keys_of):
    groups = defaultdict(lambda: [0, 0])
    for idea in ideas:
        for key in keys_of(idea):
            groups[key][0] += kept(idea)
            groups[key][1] += 1
    return {k: {"kept": a, "decided": n, "rate": round(a / n, 3)} for k, (a, n) in sorted(groups.items())}


def calibration(ideas, decided):
    # `chance` is read as the forecast chance the idea is kept (0 to 1, or 0 to 100 which is divided by 100).
    pairs = []
    for idea in decided:
        p = num(sub(idea, "predicted").get("chance"))
        if p is None:
            continue
        if p > 1:
            p /= 100.0
        if 0 <= p <= 1:
            pairs.append((p, 1.0 if kept(idea) else 0.0))
    out = {"n": len(pairs), "base_rate": None, "brier": None, "brier_if_base_rate": None}
    if pairs:
        base = sum(o for _, o in pairs) / len(pairs)
        out.update(base_rate=round(base, 3),
                   brier=round(sum((p - o) ** 2 for p, o in pairs) / len(pairs), 4),
                   brier_if_base_rate=round(base * (1 - base), 4))
    # Point error is predicted minus result (positive means the forecast ran high). The 80% range is lo..hi.
    signed, inside, actual = [], [], []
    for idea in ideas:
        pred, res = sub(idea, "predicted"), sub(idea, "result")
        value, point = num(res.get("value")), num(pred.get("point"))
        if value is None or point is None:
            continue
        signed.append(point - value)
        actual.append(abs(value))
        lo, hi = num(pred.get("lo")), num(pred.get("hi"))
        if lo is not None and hi is not None:
            inside.append(lo <= value <= hi)
    out.update(point_n=len(signed),
               mean_signed_error=round(statistics.mean(signed), 4) if signed else None,
               mean_abs_result=round(statistics.mean(actual), 4) if actual else None,
               inside_range_n=len(inside),
               inside_range_share=round(sum(inside) / len(inside), 3) if inside else None)
    return out


def stage_section(ideas):
    killed = sum(i.get("verdict") == "killed_stage1" for i in ideas)
    survivors = [i for i in ideas if i.get("verdict") in SURVIVED]
    reached = killed + len(survivors)
    stage2 = [i for i in ideas if i.get("verdict") in ("kept", "not_kept")]
    return {"reached_stage1": reached, "killed": killed,
            "passed_stage1_pending": sum(i.get("verdict") == "passed_stage1" for i in ideas),
            "stage1_pass_rate": round(len(survivors) / reached, 3) if reached else None,
            "stage2_decided": len(stage2),
            "stage2_kept_rate": round(sum(kept(i) for i in stage2) / len(stage2), 3) if stage2 else None}


def ideas_section(ideas):
    decided = [i for i in ideas if i.get("verdict") in DECIDED]
    kept_n = sum(kept(i) for i in decided)
    kept_ideas = [i for i in ideas if kept(i)]
    known = [c for c in (num(i.get("card_s")) for i in kept_ideas) if c is not None]
    return {
        "ideas": len(ideas),
        "decided": len(decided),
        "kept": kept_n,
        "kept_rate": round(kept_n / len(decided), 3) if decided else None,
        "by_category": tally(decided, categories_of),
        "by_modality": tally(decided, modality_of),
        "by_moonshot": tally(decided, moonshot_of),
        "calibration": calibration(ideas, decided),
        "stage1": stage_section(ideas),
        "card_hours_per_kept": round(sum(known) / 3600 / len(known), 3) if known else None,
        "kept_without_card_s": len(kept_ideas) - len(known),
    }


# ---------- section 2: time ----------

def hours(d):
    return {k: round(v / 3600, 3) for k, v in sorted(d.items(), key=lambda kv: -kv[1])}


def time_section(ledger, ideas_by_id):
    by_kind, by_idea, by_line = defaultdict(float), defaultdict(float), defaultdict(float)
    total_card = total_wait = 0.0
    slow, waits = [], []
    for row in ledger:
        card, wait = card_seconds(row)
        if card is None:
            continue
        kind, name = str(row.get("kind")), redact(row.get("name", ""))
        total_card += card
        total_wait += wait
        by_kind[kind] += card
        ref = IDEA_REF.search(f"{row.get('name', '')} {row.get('note', '')}")
        if ref:
            key = ref.group(1).lower()
            by_idea[key] += card
            by_line[(sub(ideas_by_id, key) or {}).get("line") or "unlisted"] += card
        else:
            by_line["no idea named"] += card
        slow.append({"seconds": num(row.get("seconds")), "kind": kind, "name": name, "ok": row.get("ok")})
        if wait > 0:
            waits.append({"wait_s": round(wait, 1), "kind": kind, "name": name})
    grand = total_card + total_wait
    return {
        "card_hours": round(total_card / 3600, 2),
        "wait_hours": round(total_wait / 3600, 2),
        "wait_share": round(total_wait / grand, 3) if grand else None,
        "by_kind_hours": hours(by_kind),
        "by_idea_hours": hours(by_idea),
        "by_line_hours": hours(by_line),
        "slowest": sorted(slow, key=lambda s: -(s["seconds"] or 0))[:10],
        "longest_waits": sorted(waits, key=lambda w: -w["wait_s"])[:10],
    }


# ---------- section 3: incidents ----------

def incidents_section(rows):
    rows = rows or []

    def brief(r):
        return {"signature": redact(r.get("signature", "")), "cause": r.get("cause"),
                "count": num(r.get("count")), "minutes_lost": num(r.get("minutes_lost"))}

    by_cause = defaultdict(float)
    for r in rows:
        by_cause[str(r.get("cause"))] += num(r.get("minutes_lost")) or 0.0
    return {
        "signatures": len(rows),
        "top_by_minutes": [brief(r) for r in sorted(rows, key=lambda r: -(num(r.get("minutes_lost")) or 0))[:10]],
        "top_by_count": [brief(r) for r in sorted(rows, key=lambda r: -(num(r.get("count")) or 0))[:10]],
        "minutes_by_cause": {k: round(v, 1) for k, v in sorted(by_cause.items(), key=lambda kv: -kv[1])},
    }


# ---------- section 4: curves ----------

def run_summary(kind, run, row):
    # One primary validation series per run: the non-loss val.* series with the most points (else a val loss).
    names = [n for n in series_names(row) if n.startswith("val.") and "@step" not in n]
    candidates = [n for n in names if not n.endswith("loss")] or names
    best = max(candidates, key=lambda n: len(points(row, n)), default=None)
    if best is None:
        return None
    pts = points(row, best)
    if len(pts) < MIN_EPOCHS:
        return None
    lower = bool(LOWER_IS_BETTER.search(best))
    values = [y for _, y in pts]
    idx = values.index(min(values) if lower else max(values))
    best_x = pts[idx][0]
    done = (idx + 1) / len(pts)          # share of the run's epochs used up to the best one
    train = points(row, "train.loss")
    falling = None
    if len(train) >= 2:
        at_best = min(train, key=lambda p: abs(p[0] - best_x))[1]
        falling = train[-1][1] < at_best  # train loss at the end is below its value at the best epoch
    return {"kind": kind, "run": redact(run), "metric": best, "epochs": len(pts), "best_epoch": best_x,
            "done_share": round(done, 3), "still_improving": done > 0.9,
            "overfit": bool(done < 0.6 and falling)}


def curves_section(ledger, curve_rows):
    runs = []
    for row in ledger:
        found = run_summary(str(row.get("kind")), str(row.get("name", "")), row)
        if found:
            runs.append(found)
    for row in curve_rows:
        found = run_summary(str(row.get("kind")), str(row.get("run", "")), row)
        if found:
            runs.append(found)
    grouped = defaultdict(list)
    for r in runs:
        grouped[r["kind"]].append(r)
    by_kind = {}
    for kind, group in sorted(grouped.items()):
        by_kind[kind] = {"runs": len(group),
                         "median_best_epoch": statistics.median(r["best_epoch"] for r in group),
                         "still_improving": sum(r["still_improving"] for r in group),
                         "overfit": sum(r["overfit"] for r in group)}
    return {"scored_runs": len(runs), "curve_rows": len(curve_rows),
            "still_improving": sum(r["still_improving"] for r in runs),
            "overfit": sum(r["overfit"] for r in runs),
            "examples_still_improving": [r["run"] for r in runs if r["still_improving"]][:5],
            "by_kind": by_kind}


# ---------- section 5: cases ----------

def cases_section(inputs, root):
    summary = inputs.read_json("records/cases/summary.json")
    sets = {}
    if isinstance(summary, dict):
        for name, info in summary.items():
            if isinstance(info, dict):
                sets[name] = {k: info.get(k) for k in ("runs", "cases", "hard", "flipping")}
    tops = {}
    for path in sorted(glob.glob(os.path.join(root, "records", "cases", "*.jsonl"))):
        name = os.path.basename(path)[:-len(".jsonl")]
        rows = inputs.read_jsonl(inputs.rel(path)) or []
        sets.setdefault(name, {"runs": None, "cases": len(rows), "hard": None, "flipping": None})
        tops[name] = [{"case": redact(r.get("case", "")), "mean_error": num(r.get("mean_error")), "runs": r.get("runs")}
                      for r in sorted(rows, key=lambda r: -(num(r.get("mean_error")) or 0))[:5]]
    return {"sets": sets, "top_ids": tops,
            "note": "hard and flipping are None where no summary.json entry exists for the set"}


# ---------- section 6: coverage ----------

def share(rows, pred):
    hit = sum(1 for r in rows if pred(r))
    return {"count": hit, "of": len(rows), "share": round(hit / len(rows), 3) if rows else None}


def coverage_section(ledger, since, curve_rows):
    recent = [r for r in ledger if str(r.get("at", ""))[:10] >= since]
    captured = [r for r in ledger if str(r.get("at", ""))[:10] >= CAPTURE]
    failed = [r for r in captured if num(r.get("ok")) == 0]
    return {
        "since": since,
        "rows": len(recent),
        "with_curve": share(recent, lambda r: any(len(points(r, s)) >= 2 for s in series_names(r))),
        "capture_since": CAPTURE,
        "rows_since_capture": len(captured),
        "with_sys": share(captured, lambda r: any(s.startswith("sys.") for s in series_names(r))
                          or any(k.startswith("sys.") for k in numbers_of(r))),
        "with_invocation": share(captured, lambda r: isinstance(r.get("invocation"), dict)),
        "failed_rows": len(failed),
        "failed_with_failure": share(failed, lambda r: isinstance(r.get("failure"), dict)),
        "curve_rows_total": len(curve_rows),
    }


# ---------- section 7: suggestions ----------

def suggestions(rep):
    out = []
    ideas = rep["1_ideas"]
    overall = ideas["kept_rate"]
    if overall:
        for cat, g in ideas["by_category"].items():
            if g["decided"] < MIN_N:
                continue
            numbers = f"kept {g['kept']} of {g['decided']} ({g['rate']:.2f}) against {overall:.2f} overall"
            if g["rate"] >= 2 * overall - 1e-9:
                out.append(f"Ideas tagged {cat} are kept far more often than the rest, so keep trying this kind "
                           f"({numbers}; rule: category with at least {MIN_N} decided ideas and a kept rate at "
                           f"least 2x the overall rate)")
            elif g["rate"] <= 0.5 * overall:
                out.append(f"Ideas tagged {cat} are rarely kept, so check them at stage 1 before card time goes in "
                           f"({numbers}; rule: category with at least {MIN_N} decided ideas and a kept rate at most "
                           f"half the overall rate)")
    cal = ideas["calibration"]
    if cal["n"] >= MIN_N and cal["brier"] is not None and cal["brier"] > cal["brier_if_base_rate"]:
        out.append(f"The predicted chances are no better than always guessing the base rate, so the forecast needs "
                   f"recalibrating (Brier {cal['brier']:.3f} against {cal['brier_if_base_rate']:.3f} for always "
                   f"guessing {cal['base_rate']:.2f}; rule: Brier of chance worse than base rate x (1 - base rate) "
                   f"over at least {MIN_N} decided ideas)")
    if cal["point_n"] >= MIN_N and cal["mean_abs_result"]:
        bias = cal["mean_signed_error"]
        if abs(bias) > 0.1 * cal["mean_abs_result"]:
            direction = "high" if bias > 0 else "low"
            out.append(f"Point predictions run {direction}: mean signed error (predicted minus result) is {bias:+.3g} "
                       f"against a mean absolute result of {cal['mean_abs_result']:.3g} (rule: absolute mean error "
                       f"above 10% of the mean absolute result, over at least {MIN_N} ideas)")
    if cal["inside_range_n"] >= MIN_N and cal["inside_range_share"] is not None and cal["inside_range_share"] < 0.6:
        out.append(f"Only {cal['inside_range_share']:.0%} of results land in the predicted 80% range, so the ranges "
                   f"are too narrow (rule: share inside lo..hi below 60% against the 80% target, over {cal['inside_range_n']} "
                   f"ideas with a range)")
    st = ideas["stage1"]
    if st["reached_stage1"] >= MIN_N and st["killed"] / st["reached_stage1"] >= 0.7:
        out.append(f"Stage 1 stops {st['killed']} of {st['reached_stage1']} ideas ({st['killed'] / st['reached_stage1']:.0%}"
                   f"), so most ideas die before stage 2 and a cheaper pre-check may save card time (rule: stage-1 "
                   f"kill share at least 70% over at least {MIN_N} ideas that reached stage 1)")
    t = rep["2_time"]
    if t["wait_share"] is not None and t["wait_share"] >= 0.15:
        out.append(f"Card waits are {t['wait_share']:.0%} of the ledger's seconds ({t['wait_hours']} h waited), so queue "
                   f"the next job before the current one ends (rule: card_wait_s at least 15% of seconds)")
    kinds = t["by_kind_hours"]
    if kinds and sum(kinds.values()) > 0:
        top, hrs = next(iter(kinds.items()))
        if hrs / sum(kinds.values()) >= 0.5:
            out.append(f"Kind {top} takes {hrs / sum(kinds.values()):.0%} of card hours ({hrs} h), so it is the first "
                       f"place to speed up (rule: one kind at least half of card hours)")
    inc = rep["3_incidents"]["top_by_minutes"]
    if inc and (inc[0]["minutes_lost"] or 0) >= 60:
        top = inc[0]
        out.append(f"The biggest loss is {top['cause']} ({top['signature']}: {top['minutes_lost']:.0f} min over "
                   f"{top['count']} occurrences; rule: top signature by minutes lost, at least 60 min)")
    for kind, g in rep["4_curves"]["by_kind"].items():
        if g["runs"] < 3:
            continue
        if g["still_improving"] / g["runs"] >= 0.5:
            out.append(f"Runs of {kind} were still improving in the last tenth of their epochs in {g['still_improving']} "
                       f"of {g['runs']}, so train longer (rule: best validation in the last 10% of epochs for at least "
                       f"half of at least 3 runs)")
        if g["overfit"] / g["runs"] >= 0.4:
            out.append(f"Runs of {kind} peaked before 60% of their epochs while train loss kept falling in {g['overfit']} "
                       f"of {g['runs']}, so stop earlier or regularise more (rule: best validation before 60% of epochs "
                       f"and last train loss below its value at that epoch, for at least 40% of at least 3 runs)")
    # one line for every set with hard cases, the largest share first, rather than a line per set
    hard_sets = []
    for name, s in rep["5_cases"]["sets"].items():
        hard, cases = num(s.get("hard")), num(s.get("cases"))
        if hard is not None and hard >= 10 and cases:
            hard_sets.append((hard / cases, name, hard, cases))
    if hard_sets:
        hard_sets.sort(reverse=True)
        top = "; ".join(f"{name} {hard:.0f} of {cases:.0f} ({part:.0%})" for part, name, hard, cases in hard_sets[:6])
        out.append(f"{len(hard_sets)} sets have hard cases; the largest shares are {top}. Start a set's error search "
                   f"with its top ids in records/cases/<set>.jsonl (rule: at least 10 hard cases in a set, ranked by "
                   f"hard share)")
    cov = rep["6_coverage"]
    part = cov["with_curve"]
    if part["of"] >= MIN_N and part["share"] < 0.5:
        out.append(f"Only {part['share']:.0%} of ledger rows since {cov['since']} record a curve ({part['count']} of "
                   f"{part['of']}): make the trainer call led.point at each epoch end (rule: share below 50% over at "
                   f"least {MIN_N} rows)")
    # telemetry, invocation and failure records exist from CAPTURE on: older rows cannot have them
    fixes = (("with_sys", "sys telemetry", "check the telemetry sampler is on (RAIDIOLOGY_LEDGER_SAMPLE_S above 0)"),
             ("with_invocation", "an invocation", "check Run writes the invocation block"))
    for key, label, fix in fixes:
        part = cov[key]
        if part["of"] >= MIN_N and part["share"] < 0.5:
            out.append(f"Only {part['share']:.0%} of ledger rows since {CAPTURE} have {label} ({part['count']} of "
                       f"{part['of']}): {fix} (rule: share below 50% over at least {MIN_N} rows)")
    fw = cov["failed_with_failure"]
    if fw["of"] >= MIN_N and fw["share"] < 0.9:
        out.append(f"{fw['of'] - fw['count']} of {fw['of']} failed rows since {CAPTURE} have no failure record, "
                   f"so the cause cannot be mined (rule: share of failed rows with failure below 90% over at least "
                   f"{MIN_N} failed rows)")
    fs = forecast_suggestion(rep["7_forecast"])
    if fs:
        out.append(fs)
    cs = ct_suggestion(rep["8_ct"])
    if cs:
        out.append(cs)
    cz = ct_size_suggestion(rep["9_ct_size"])
    if cz:
        out.append(cz)
    if not out:
        out.append("No rule fired. Either the inputs are thin (section 0 says what is missing) or nothing stands out.")
    return out


# ---------- section 7: forecast calibration ----------

FORECAST_MIN_N = 30     # the correction speaks only from this many decided ideas with a stated chance
FORECAST_BAND = 0.03    # and only when the fitted kept rate at 0.45 differs from 0.45 by more than this
BINS = ("<=0.33", "0.34-0.5", "0.51-0.69", ">=0.7")


def chance_bin(p):
    # The bins cut the stated chance at 0.33, 0.5 and 0.7, so each label holds the chances up to its own top edge.
    if p <= 0.33:
        return BINS[0]
    if p <= 0.5:
        return BINS[1]
    if p < 0.7:
        return BINS[2]
    return BINS[3]


def forecast_pairs(ideas):
    # (stated chance, 1 if kept else 0) for each decided idea whose chance is a number. Killed at stage 1 counts as not kept.
    # A chance above 1 is read as a percent.
    pairs = []
    for idea in ideas:
        if idea.get("verdict") not in DECIDED:
            continue
        p = num(sub(idea, "predicted").get("chance"))
        if p is None:
            continue
        if p > 1:
            p /= 100.0
        if 0 <= p <= 1:
            pairs.append((p, 1.0 if kept(idea) else 0.0))
    return pairs


def forecast_section(pairs):
    n = len(pairs)
    if not n:
        return {"n": 0, "note": "no decided ideas with a stated chance"}
    xs = [p for p, _ in pairs]
    ys = [o for _, o in pairs]
    mean_x, rate = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (o - rate) for x, o in pairs)
    counts = {label: [0, 0] for label in BINS}
    for p, o in pairs:
        cell = counts[chance_bin(p)]
        cell[0] += 1
        cell[1] += o
    out = {"n": n, "mean_stated": round(mean_x, 3), "kept_rate": round(rate, 3),
           "bins": {label: {"n": c[0], "kept_rate": round(c[1] / c[0], 3) if c[0] else None}
                    for label, c in counts.items()},
           "brier": {"chance": round(statistics.mean((p - o) ** 2 for p, o in pairs), 4),
                     "always_0.5": round(statistics.mean((0.5 - o) ** 2 for o in ys), 4),
                     "always_base_rate": round(statistics.mean((rate - o) ** 2 for o in ys), 4)},
           "line": None, "correction_at_0.45": None}
    if sxx > 0:
        slope = sxy / sxx
        icept = rate - slope * mean_x
        a, b = round(icept, 3), round(slope, 3)
        out["line"] = {"a": a, "b": b, "text": f"kept = {a:.3f} {'-' if b < 0 else '+'} {abs(b):.3f} x stated"}
        out["correction_at_0.45"] = round(icept + slope * 0.45 - 0.45, 3)
    return out


def forecast_suggestion(fc):
    corr = fc.get("correction_at_0.45")
    if fc.get("n", 0) < FORECAST_MIN_N or corr is None or abs(corr) <= FORECAST_BAND:
        return None
    return (f"Stated chances run {'low' if corr > 0 else 'high'} by {abs(corr):.2f} between 0.3 and 0.6; correct a new "
            f"chance with {fc['line']['text']} (rule: fitted kept rate minus 0.45 at 0.45 is more than {FORECAST_BAND} "
            f"over at least {FORECAST_MIN_N} decided ideas with a stated chance)")


# ---------- section 8: CT difficulty by study type ----------

CT_HARD = 0.5       # a case is hard when its mean error is at least this
CT_MIN_SCANS = 5    # a study type is listed only with at least this many scans
CT_MIN_RUNS = 3     # a case counts only when it was scored in at least this many runs


def ct_paths():
    # The CT matrices (written by tools/case_ledger.py) and the published metadata, found through the modules that own
    # them. Only the paths and the column names are taken from datasets; no row of the metadata is read here.
    repo_path()
    import case_ledger
    from modalities.ct.eval import datasets
    name, encoding, sep = datasets.SET["index"]
    return (case_ledger.matrix_path(case_ledger.CASES, "ct"), os.path.join(datasets.root(), name),
            encoding, sep, datasets.SET["key"])


def read_ct_cases(path):
    # One (scan, mean_error) per case the matrices scored in at least CT_MIN_RUNS runs. A case_id is 'scan|structure'.
    import numpy as np
    with np.load(path) as z:
        ids, runs, err = z["case_id"], z["runs"], z["mean_error"]
    out = []
    for cid, r, e in zip(ids, runs, err):
        e = float(e)
        if "|" in str(cid) and int(r) >= CT_MIN_RUNS and math.isfinite(e):
            out.append((str(cid).split("|", 1)[0].strip(), e))
    return out


def read_study_types(path, encoding, sep, key):
    # scan -> study type from the published metadata. A row whose split is test is skipped before any other field is read.
    types = {}
    with open(path, encoding=encoding, newline="") as fh:
        for row in csv.DictReader(fh, delimiter=sep):
            if str(row.get("split") or "").strip().lower() == "test":
                continue
            scan = str(row.get(key) or "").strip()
            if scan:
                types[scan] = " ".join(str(row.get("study_type") or "").lower().split()) or "unlabelled"
    return types


def ct_section(npz, meta, encoding="utf-8-sig", sep=";", key="image_id"):
    if not os.path.exists(npz):
        return {"note": "the CT case matrices are missing (tools/case_ledger.py writes them), so this section is skipped"}
    if not os.path.exists(meta):
        return {"note": "the TotalSegmentator metadata is missing, so the study-type table is skipped"}
    types = read_study_types(meta, encoding, sep, key)
    cases = read_ct_cases(npz)
    matched = [(scan, e) for scan, e in cases if scan in types]
    unmatched = {scan for scan, _ in cases if scan not in types}
    hard_all = sum(e >= CT_HARD for _, e in matched)
    overall = {"scans": len({s for s, _ in matched}), "cases": len(matched),
               "hard_share": round(hard_all / len(matched), 3) if matched else None}
    by_type = defaultdict(list)
    for scan, e in matched:
        by_type[types[scan]].append((scan, e))
    rows = []
    for st, items in by_type.items():
        scans = len({s for s, _ in items})
        if scans < CT_MIN_SCANS:
            continue
        rows.append({"study_type": st, "scans": scans, "cases": len(items),
                     "mean_error": round(statistics.mean(e for _, e in items), 3),
                     "hard_share": round(sum(e >= CT_HARD for _, e in items) / len(items), 3)})
    rows.sort(key=lambda r: (-r["hard_share"], -r["mean_error"], r["study_type"]))
    return {"overall": overall, "by_study_type": rows, "scans_without_a_metadata_row": len(unmatched),
            "note": f"cases scored in at least {CT_MIN_RUNS} runs; hard means mean error at least {CT_HARD}; "
                    f"scans with no non-test metadata row are left out"}


def ct_suggestion(ct):
    rows, overall = ct.get("by_study_type") or [], ct.get("overall") or {}
    if not rows or overall.get("hard_share") is None:
        return None
    named = ", ".join(f"{r['study_type']} {r['hard_share']:.1%}" for r in rows[:3])
    return (f"CT cases are hardest in {named}, against an overall {overall['hard_share']:.1%} over "
            f"{overall['scans']} scans (rule: study types with at least {CT_MIN_SCANS} scans, ranked by the share of "
            f"cases with mean error at least {CT_HARD}, cases scored in at least {CT_MIN_RUNS} runs)")


# ---------- section 9: CT error by reference structure size ----------

CT_BANDS = (("<100", 0, 100), ("100-1k", 100, 1000), ("1k-10k", 1000, 10000), ("10k-100k", 10000, 100000),
            (">=100k", 100000, math.inf))
CT_DICE_VOXELS = 1000   # the Dice over structures this big is the figure the suggestion asks to report beside the headline
CT_SIZE_MIN_N = 100     # the size suggestion needs at least this many cases in each of the two groups it compares
CT_SIZE_RATIO = 3       # and the hard share under 1k voxels must be over this many times the share at 1k-10k


def repo_path():
    for p in (ROOT, os.path.join(ROOT, "tools")):
        if p not in sys.path:
            sys.path.insert(0, p)


def number(x):
    # A CSV cell as a finite float, or None when it is empty or not a number.
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def band_of(voxels):
    for label, lo, hi in CT_BANDS:
        if lo <= voxels < hi:
            return label
    return None


def hard_summary(errs):
    n = len(errs)
    return {"cases": n, "mean_error": round(statistics.mean(errs), 3) if n else None,
            "hard_share": round(sum(e >= CT_HARD for e in errs) / n, 3) if n else None}


def read_ct_reference(paths):
    # The reference voxel count of each scan|structure (the median truth_voxels over its in-scope rows in the per-case
    # files), and the invention count: the in-scope rows with truth_voxels 0, and how many of them predict some voxels.
    truth = defaultdict(list)
    empty = invented = 0
    for path in paths:
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("in_scope") or "").strip().lower() not in ("1", "true"):
                    continue
                t, p = number(row.get("truth_voxels")), number(row.get("pred_voxels"))
                if t is None or p is None:
                    continue
                truth[f"{row.get('scan')}|{row.get('structure')}"].append(t)
                if t == 0:
                    empty += 1
                    if p > 0:
                        invented += 1
    ref = {key: statistics.median(vals) for key, vals in truth.items()}
    return ref, {"rows": empty, "invented": invented, "share": round(invented / empty, 3) if empty else None}


def ct_size_section(npz, paths):
    if not os.path.exists(npz):
        return {"note": "the CT case matrices are missing (tools/case_ledger.py writes them), so this section is skipped"}
    if not paths:
        return {"note": "no CT per-case files were found (segmenter-vN/oof_fold<k>.csv), so the size bands are skipped"}
    import numpy as np
    with np.load(npz) as z:
        ids, runs, err = z["case_id"], z["runs"], z["mean_error"]
    cases = [(str(cid), float(e)) for cid, r, e in zip(ids, runs, err) if int(r) >= CT_MIN_RUNS and math.isfinite(float(e))]
    ref, invention = read_ct_reference(paths)
    groups = defaultdict(list)
    absent, big, unmatched = [], [], 0
    for cid, e in cases:
        voxels = ref.get(re.sub(r"#\d+$", "", cid))
        if voxels is None:
            unmatched += 1
            continue
        if voxels == 0:
            # no reference voxels: a size band has no size for it, and its errors are the invented voxels (see invention)
            absent.append(e)
            continue
        groups[band_of(voxels)].append(e)
        if voxels >= CT_DICE_VOXELS:
            big.append(e)
    all_errs = [e for _, e in cases]
    small = groups["<100"] + groups["100-1k"]
    return {"bands": {label: hard_summary(groups[label]) for label, _, _ in CT_BANDS},
            "absent_from_reference": hard_summary(absent),
            "under_1k": hard_summary(small), "at_1k_to_10k": hard_summary(groups["1k-10k"]),
            "mean_dice_1k_plus": {"cases": len(big), "mean_dice": round(1 - statistics.mean(big), 3) if big else None},
            "mean_dice_all": {"cases": len(all_errs),
                              "mean_dice": round(1 - statistics.mean(all_errs), 3) if all_errs else None},
            "invention": invention, "cases_without_reference": unmatched,
            "note": f"cases scored in at least {CT_MIN_RUNS} runs; reference voxels are the median truth_voxels of the "
                    f"scan|structure over the in-scope rows of {len(paths)} CT per-case files (segmenter-vN/oof_fold<k>.csv); "
                    f"cases whose reference is 0 voxels sit in absent_from_reference, not in a band; the invention rate "
                    f"counts the in-scope rows with truth_voxels 0 in those same files and the share with pred_voxels "
                    f"above 0; mean Dice is 1 minus the mean error"}


def ct_size_suggestion(sec):
    small, mid = sec.get("under_1k") or {}, sec.get("at_1k_to_10k") or {}
    if small.get("cases", 0) < CT_SIZE_MIN_N or mid.get("cases", 0) < CT_SIZE_MIN_N:
        return None
    if small["hard_share"] is None or mid["hard_share"] is None or small["hard_share"] <= CT_SIZE_RATIO * mid["hard_share"]:
        return None
    return (f"Small structures are the hard CT cases: {small['hard_share']:.1%} of cases under 1,000 reference voxels are "
            f"hard against {mid['hard_share']:.1%} at 1k-10k, so report CT Dice over structures with at least 1,000 "
            f"reference voxels beside the headline (rule: hard share under 1k voxels over {CT_SIZE_RATIO} times the share "
            f"at 1k-10k, with at least {CT_SIZE_MIN_N} cases in each)")


# ---------- section 10: NIH chest X-ray hard share by follow-up and view ----------

FU_BINS = ("0", "1", "2-5", "6+")
CHEST_FINDINGS = ("Pneumonia", "Infiltration")  # shown apart; every finding is pooled into all_findings
NIH_INDEX = "Data_Entry_2017_v2020.csv"


def fu_bin(n):
    if n <= 1:
        return str(n)
    return "2-5" if n <= 5 else "6+"


def read_nih_index(path, wanted):
    # image -> (follow-up number, view position), for the pictures in wanted only: any other row is never kept.
    index = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            image = str(row.get("Image Index") or "").strip()
            if image not in wanted:
                continue
            try:
                follow_up = int(str(row.get("Follow-up #") or "").strip())
            except ValueError:
                continue
            index[image] = (follow_up, str(row.get("View Position") or "").strip().upper())
    return index


def chest_group(rows):
    # rows: (follow-up band, view, mean error) for each case; the hard share in each follow-up band and in PA and AP
    return {"cases": len(rows),
            "by_follow_up": {b: hard_summary([e for f, _, e in rows if f == b]) for b in FU_BINS},
            "by_view": {v: hard_summary([e for _, view, e in rows if view == v]) for v in ("PA", "AP")},
            "other_view_cases": sum(1 for _, view, _ in rows if view not in ("PA", "AP"))}


def chest_section(findings, index_path):
    if not findings:
        return {"note": "the chest_reader case matrices are missing (tools/case_ledger.py writes them), so this section is skipped"}
    if not os.path.exists(index_path):
        return {"note": f"the NIH index {NIH_INDEX} is missing, so the follow-up and view tables are skipped"}
    import numpy as np
    cases = {}
    for name, path in sorted(findings.items()):
        with np.load(path) as z:
            ids, runs, err = z["case_id"], z["runs"], z["mean_error"]
        cases[name] = [(re.sub(r"#\d+$", "", str(cid)), float(e)) for cid, r, e in zip(ids, runs, err)
                       if int(r) >= CT_MIN_RUNS and math.isfinite(float(e))]
    wanted = {cid for rows in cases.values() for cid, _ in rows}
    index = read_nih_index(index_path, wanted)
    out, pooled, missing = {}, [], 0
    for name in sorted(cases):
        rows = []
        for image, e in cases[name]:
            meta = index.get(image)
            if meta is None:
                missing += 1
                continue
            rows.append((fu_bin(meta[0]), meta[1], e))
        pooled += rows
        if name in CHEST_FINDINGS:
            out[name] = chest_group(rows)
    out["all_findings"] = chest_group(pooled)
    out["note"] = (f"cases scored in at least {CT_MIN_RUNS} runs in the chest_reader matrices of {len(cases)} findings; a "
                   f"case is a picture once per finding; hard means mean error at least {CT_HARD}; only the pictures in "
                   f"those matrices are read from {NIH_INDEX}; {missing} cases have no index row")
    return out


def chest_paths():
    # The chest_reader matrices, one per finding, and the NIH index. The folder comes from case_ledger, the dataset root
    # from modalities/chest_xray/eval/datasets.py; a file whose name holds a test-set word is skipped.
    repo_path()
    import case_ledger
    from modalities.chest_xray.eval import datasets
    findings = {}
    if os.path.isdir(case_ledger.CASES):
        for name in sorted(os.listdir(case_ledger.CASES)):
            m = re.fullmatch(r"chest_reader\.(.+)\.npz", name)
            path = os.path.join(case_ledger.CASES, name)
            if m and not denied(case_ledger.CASES, path):
                findings[m.group(1)] = path
    return findings, os.path.join(datasets.ROOT, NIH_INDEX)


# ---------- section 11: axial stenosis, the uncapped millimetre error ----------

AXIAL_CAP_MM = 2.0   # case_ledger.read_axial scores min(1, error / 2), so its error reaches the cap at 2 mm


def mm_summary(errs):
    import numpy as np
    arr = np.asarray(errs, float)
    return {"rows": len(errs), "median_mm": round(float(np.median(arr)), 3),
            "p90_mm": round(float(np.percentile(arr, 90)), 3), "mean_mm": round(float(arr.mean()), 3),
            "at_cap_share": round(float((arr >= AXIAL_CAP_MM).mean()), 3)}


def axial_section(paths):
    if not paths:
        return {"note": "no axial stenosis out-of-fold files were found (axial_stenosis/vN/oof.csv), so this section is skipped"}
    rows = []
    for path in paths:
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                y, p, grade = number(row.get("y_mm")), number(row.get("p_mm")), number(row.get("y_grade"))
                if y is None or p is None or grade is None:
                    continue
                rows.append((str(int(grade)), str(row.get("structure") or "").strip(), abs(y - p)))
    if not rows:
        return {"files": len(paths), "rows": 0, "note": "the files hold no row with a millimetre truth and prediction"}
    by_grade, by_structure = defaultdict(list), defaultdict(list)
    for grade, structure, err in rows:
        by_grade[grade].append(err)
        by_structure[structure].append(err)
    return {"files": len(paths), "rows": len(rows),
            "by_grade": {g: mm_summary(by_grade[g]) for g in sorted(by_grade)},
            "by_structure": {s: mm_summary(by_structure[s]) for s in sorted(by_structure)},
            "note": f"uncapped error is |y_mm - p_mm| for each row of {len(paths)} axial_stenosis out-of-fold files (every "
                    f"version counts); at_cap_share is the share at or above {AXIAL_CAP_MM:g} mm, where the capped error "
                    f"in case_ledger reaches 1"}


def eval_paths():
    # The per-case files case_ledger reads: the CT folds (segmenter-vN/oof_fold<k>.csv, every fold file beside
    # oof_fold0.csv, the same names read_ct takes) and the axial stenosis files (axial_stenosis/vN/oof.csv). Its walk
    # prunes the test-named folders and files before a path is listed.
    repo_path()
    import case_ledger
    ct, axial = [], []
    for rel, path in case_ledger.walk(case_ledger.WORK_EVAL):
        if re.search(r"(?:^|/)segmenter-v(\d+)/oof_fold0\.csv$", rel):
            folder = os.path.dirname(path)
            ct += [os.path.join(folder, n) for n in sorted(os.listdir(folder))
                   if re.fullmatch(r"oof_fold\d\.csv", n) and not case_ledger.denied(n)]
        elif re.search(r"(?:^|/)axial_stenosis/v(\d+)/oof\.csv$", rel):
            axial.append(path)
    return ct, axial


def real_sources():
    # Every input the sections read, found through the modules that own them. No data file is opened here.
    ct_npz, meta, encoding, sep, key = ct_paths()
    ct_files, axial_files = eval_paths()
    findings, index = chest_paths()
    return {"ct": (ct_npz, meta, encoding, sep, key), "ct_files": ct_files, "axial_files": axial_files,
            "chest_findings": findings, "nih_index": index}


# ---------- report ----------

def build(root, since, sources=None):
    # sources lets the selftest point the sections at made-up files; the real run finds them through real_sources().
    src = sources or real_sources()
    inputs = Inputs(root)
    ledger = inputs.ledger_rows()
    ideas = inputs.read_jsonl("records/ideas/ideas.jsonl") or []
    ideas_by_id = {str(i.get("id")).lower(): i for i in ideas if i.get("id") is not None}
    incidents = inputs.read_jsonl("records/incidents/incidents.jsonl")
    curve_rows = inputs.curve_rows()
    rep = {
        "0_inputs": [f"ledger rows read: {len(ledger)}; ideas: {len(ideas)}; "
                     f"incident signatures: {'missing' if incidents is None else len(incidents)}; "
                     f"curve rows: {len(curve_rows)}"] + inputs.notes,
        "1_ideas": ideas_section(ideas),
        "2_time": time_section(ledger, ideas_by_id),
        "3_incidents": incidents_section(incidents),
        "4_curves": curves_section(ledger, curve_rows),
        "5_cases": cases_section(inputs, root),
        "6_coverage": coverage_section(ledger, since, curve_rows),
        "7_forecast": forecast_section(forecast_pairs(ideas)),
        "8_ct": ct_section(*src["ct"]),
        "9_ct_size": ct_size_section(src["ct"][0], src["ct_files"]),
        "10_chest_xray": chest_section(src["chest_findings"], src["nih_index"]),
        "11_axial_mm": axial_section(src["axial_files"]),
    }
    rep["12_suggestions"] = suggestions(rep)
    return rep


def bullets(value, depth=0):
    pad = "  " * depth
    lines = []
    if isinstance(value, dict):
        for key, sub_value in value.items():
            if isinstance(sub_value, (dict, list)) and sub_value:
                lines.append(f"{pad}- {key}:")
                lines += bullets(sub_value, depth + 1)
            else:
                lines.append(f"{pad}- {key}: {sub_value}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                lines.append(pad + "- " + ", ".join(f"{k} {v}" for k, v in item.items()))
            else:
                lines.append(f"{pad}- {item}")
    return lines


TITLES = [("0_inputs", "0. Inputs"), ("1_ideas", "1. Ideas"), ("2_time", "2. Time"), ("3_incidents", "3. Incidents"),
          ("4_curves", "4. Curves"), ("5_cases", "5. Cases"), ("6_coverage", "6. Coverage"),
          ("7_forecast", "7. Forecast calibration"), ("8_ct", "8. CT difficulty by study type"),
          ("9_ct_size", "9. CT error by reference structure size"),
          ("10_chest_xray", "10. NIH chest X-ray hard share by follow-up and view"),
          ("11_axial_mm", "11. Axial stenosis uncapped millimetre error"), ("12_suggestions", "12. Suggestions")]


def render(rep):
    out = ["# Records patterns", ""]
    for key, title in TITLES:
        out += [f"## {title}", ""]
        body = rep[key]
        out += bullets(body) if body else ["- nothing to show"]
        out.append("")
    return "\n".join(out)


def selftest():
    root = tempfile.mkdtemp(prefix="patterns-selftest-")
    try:
        def put(rel, rows, gz=False):
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            text = "".join(json.dumps(r) + "\n" for r in rows)
            if gz:
                with gzip.open(path, "wt", encoding="utf-8") as fh:
                    fh.write(text)
            else:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text)

        def series(early):
            val = [0.5, 0.9] + [0.8 - 0.01 * i for i in range(8)] if early else [0.5 + 0.04 * i for i in range(10)]
            return {"val.auroc": [[i + 1, v] for i, v in enumerate(val)],
                    "train.loss": [[i + 1, 1.0 - 0.05 * i] for i in range(10)]}

        rows = []
        for k in range(6):
            name = f"train fold {k} v1 idea 152" + (" token=abc123" if k == 0 else "")
            rows.append({"at": "2026-10-13T10:00:00", "kind": "detector", "name": name, "note": "", "ok": 1,
                         "seconds": 100.0, "numbers": {"card_wait_s": {"unit": "s", "value": 10.0}},
                         "series": series(early=k >= 3)})
        put("ledger/detector.jsonl", rows)
        # Denied by the test-set rule: its 99,999 s must never reach the time section.
        put("ledger/final_eval.jsonl", [{"at": "2026-10-13T11:00:00", "kind": "final_eval", "name": "held",
                                         "note": "", "ok": 1, "seconds": 99999.0}])
        ideas = []
        for i in range(1, 11):
            verdict = "kept" if i <= 3 else "not_kept" if i <= 5 else "killed_stage1"
            ideas.append({"id": str(i), "modality": "xray", "categories": ["data" if i <= 5 else "loss"],
                          "moonshot": i == 1, "verdict": verdict,
                          "predicted": {"point": 1.0, "lo": 0.5, "hi": 1.5, "chance": 0.8 if verdict == "kept" else 0.2},
                          "result": {"value": 1.0} if verdict == "kept" else {}, "card_s": 3600.0})
        put("records/ideas/ideas.jsonl", ideas)
        put("records/curves/detector.jsonl.gz", [], gz=True)
        os.makedirs(os.path.join(root, "records", "cases"), exist_ok=True)
        with open(os.path.join(root, "records", "cases", "summary.json"), "w", encoding="utf-8") as fh:
            json.dump({"chest": {"runs": 3, "cases": 40, "hard": 12, "flipping": 2}}, fh)

        # No real files here: the real matrices, datasets and walks must not be read by the selftest.
        sources = {"ct": (os.path.join(root, "no-ct.npz"), os.path.join(root, "no-meta.csv"), "utf-8-sig", ";", "image_id"),
                   "ct_files": [], "axial_files": [], "chest_findings": {},
                   "nih_index": os.path.join(root, "no-nih.csv")}
        rep = build(root, "2026-10-01", sources=sources)
        md = render(rep)
        assert "note" in rep["9_ct_size"] and "note" in rep["10_chest_xray"] and "note" in rep["11_axial_mm"], rep
        assert rep["7_forecast"]["n"] == 10, rep["7_forecast"]
        assert "note" in rep["8_ct"] and "by_study_type" not in rep["8_ct"], rep["8_ct"]
        assert rep["1_ideas"]["kept_rate"] == 0.3, rep["1_ideas"]["kept_rate"]
        assert rep["2_time"]["card_hours"] < 1, "final_eval rows leaked into the time section"
        assert rep["4_curves"]["by_kind"]["detector"]["still_improving"] == 3
        assert rep["4_curves"]["by_kind"]["detector"]["overfit"] == 3
        assert any("still improving" in s for s in rep["12_suggestions"])
        assert sum("hard cases" in s for s in rep["12_suggestions"]) == 1
        # rows from before the capture day cannot carry telemetry, so no rule asks for it
        assert not any("sys telemetry" in s for s in rep["12_suggestions"]), rep["12_suggestions"]
        assert "abc123" not in md, "a secret value reached the report"
        assert "## 12. Suggestions" in md and "## 9. CT error by reference structure size" in md
        assert "## 10. NIH chest X-ray" in md and "## 11. Axial stenosis uncapped" in md
        assert "## 7. Forecast calibration" in md and "## 8. CT difficulty by study type" in md

        # Forecast: 20 ideas stated at 0.2 with 8 kept, 20 at 0.8 with 16 kept. Five undecided ideas must not count.
        fc_ideas = [{"verdict": "kept" if j < 8 else "not_kept" if j < 14 else "killed_stage1",
                     "predicted": {"chance": 0.2}} for j in range(20)]
        fc_ideas += [{"verdict": "kept" if j < 16 else "not_kept", "predicted": {"chance": 0.8}} for j in range(20)]
        fc_ideas += [{"verdict": v, "predicted": {"chance": 0.5}} for v in ("queued", "untested", "measured", "other", "passed_stage1")]
        fc = forecast_section(forecast_pairs(fc_ideas))
        assert fc["n"] == 40 and fc["mean_stated"] == 0.5 and fc["kept_rate"] == 0.6, fc
        assert abs(fc["line"]["a"] - 0.267) < 1e-9 and abs(fc["line"]["b"] - 0.667) < 1e-9, fc["line"]
        assert fc["bins"]["<=0.33"] == {"n": 20, "kept_rate": 0.4}, fc["bins"]
        assert fc["bins"][">=0.7"] == {"n": 20, "kept_rate": 0.8}, fc["bins"]
        assert fc["bins"]["0.34-0.5"]["n"] == 0 and fc["bins"]["0.51-0.69"]["n"] == 0, fc["bins"]
        assert abs(fc["brier"]["chance"] - 0.22) < 1e-9 and abs(fc["brier"]["always_0.5"] - 0.25) < 1e-9, fc["brier"]
        assert abs(fc["brier"]["always_base_rate"] - 0.24) < 1e-9, fc["brier"]
        fs = forecast_suggestion(fc)
        assert fs and "run low by 0.12" in fs and "kept = 0.267 + 0.667 x stated" in fs, fs
        assert forecast_suggestion(forecast_section(forecast_pairs(fc_ideas[:10]))) is None  # n below 30: silent

        # CT: made-up matrices and metadata. Test-split scan x1 has hard cases and must never be counted; u1 has no
        # metadata row; operation has only 4 scans so it is left out of the table but still in the overall count.
        import numpy as np
        ids, runs, errs = [], [], []

        def case(scan, struct, err, n):
            ids.append(f"{scan}|{struct}")
            runs.append(n)
            errs.append(err)

        for i in range(1, 6):
            case(f"s{i}", "a", 0.6, 3)
            case(f"s{i}", "b", 0.2, 3)
            case(f"t{i}", "a", 0.1, 3)
            case(f"t{i}", "b", 0.3, 3)
        case("s1", "c", 0.9, 2)  # scored in too few runs
        for i in range(1, 5):
            case(f"o{i}", "a", 0.7, 3)
            case(f"o{i}", "b", 0.7, 3)
        case("x1", "a", 0.9, 5)
        case("u1", "a", 0.9, 4)
        npz = os.path.join(root, "ct.npz")
        np.savez(npz, case_id=np.array(ids, dtype=str), runs=np.array(runs, dtype=np.int32),
                 mean_error=np.array(errs, dtype=np.float32))
        meta = os.path.join(root, "meta.csv")
        rows = ["image_id;split;study_type"]
        rows += [f"s{i};train;CT upper leg left" for i in range(1, 6)]
        rows += [f"t{i};validation;Thorax-Abdomen-Pelvis" for i in range(1, 6)]
        rows += [f"o{i};train;CT operation" for i in range(1, 5)]
        rows += ["x1;test;CT upper leg left"]
        with open(meta, "w", encoding="utf-8-sig", newline="\n") as fh:
            fh.write("\n".join(rows) + "\n")
        ct = ct_section(npz, meta, "utf-8-sig", ";", "image_id")
        top = ct["by_study_type"]
        assert [r["study_type"] for r in top] == ["ct upper leg left", "thorax-abdomen-pelvis"], top
        assert top[0]["scans"] == 5 and top[0]["cases"] == 10 and top[0]["hard_share"] == 0.5, top[0]
        assert abs(top[0]["mean_error"] - 0.4) < 1e-3 and top[1]["hard_share"] == 0.0, top
        assert ct["overall"]["scans"] == 14 and ct["overall"]["cases"] == 28, ct["overall"]
        assert ct["overall"]["hard_share"] == round(13 / 28, 3), ct["overall"]
        assert ct["scans_without_a_metadata_row"] == 2, ct
        cs = ct_suggestion(ct)
        assert cs and "ct upper leg left 50.0%" in cs and "over 14 scans" in cs, cs
        assert "note" in ct_section(os.path.join(root, "no.npz"), meta, "utf-8-sig", ";", "image_id")

        # Section 10: 120 structures of 500 voxels (hard in 60 of them), 120 of 5,000 (hard in 6), 30 of 50,000, one of
        # 200,000. Out of the reference: a case whose row is out of scope, a case scored in 2 runs. Invention: 3 empty rows.
        ct_dir = os.path.join(root, "ct", "segmenter-v9")
        os.makedirs(ct_dir, exist_ok=True)
        ct_lines = ["method,split,fold,scan,structure,in_scope,drop_reason,truth_voxels,pred_voxels,both_voxels"]
        ct_lines += [f"segmenter,dev,0,a{i:03d},liver,1,,500,400,300" for i in range(1, 121)]
        ct_lines += [f"segmenter,dev,0,b{i:03d},liver,1,,5000,4000,3000" for i in range(1, 121)]
        ct_lines += [f"segmenter,dev,0,c{i:03d},liver,1,,50000,40000,30000" for i in range(1, 31)]
        ct_lines += ["segmenter,dev,0,d2,liver,1,,200000,1,1", "segmenter,dev,0,z1,liver,0,,500,400,300",
                     "segmenter,dev,0,e1,liver,1,,0,7,0", "segmenter,dev,0,e2,liver,1,,0,0,0",
                     "segmenter,dev,0,e3,liver,1,,0,3,0"]
        ct_file = os.path.join(ct_dir, "oof_fold0.csv")
        with open(ct_file, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(ct_lines) + "\n")
        ct_err = [0.6] * 60 + [0.1] * 60 + [0.6] * 6 + [0.1] * 114 + [0.1] * 30 + [0.2, 0.9, 1.0, 0.9]
        ct_ids = ([f"a{i:03d}|liver" for i in range(1, 121)] + [f"b{i:03d}|liver" for i in range(1, 121)]
                  + [f"c{i:03d}|liver" for i in range(1, 31)] + ["d2|liver", "z1|liver", "e1|liver", "d1|liver"])
        ct_runs = [3] * (len(ct_ids) - 1) + [2]
        np.savez(os.path.join(root, "ct_size.npz"), case_id=np.array(ct_ids, dtype=str),
                 runs=np.array(ct_runs, dtype=np.int32), mean_error=np.array(ct_err, dtype=np.float32))
        cz = ct_size_section(os.path.join(root, "ct_size.npz"), [ct_file])
        assert cz["under_1k"] == {"cases": 120, "mean_error": 0.35, "hard_share": 0.5}, cz["under_1k"]
        assert cz["at_1k_to_10k"]["cases"] == 120 and cz["at_1k_to_10k"]["hard_share"] == 0.05, cz["at_1k_to_10k"]
        assert cz["bands"]["10k-100k"]["cases"] == 30 and cz["bands"][">=100k"]["cases"] == 1, cz["bands"]
        assert cz["bands"]["<100"]["cases"] == 0 and cz["bands"]["100-1k"]["cases"] == 120, cz["bands"]
        assert cz["cases_without_reference"] == 1, cz
        assert cz["absent_from_reference"] == {"cases": 1, "mean_error": 1.0, "hard_share": 1.0}, cz["absent_from_reference"]
        assert cz["invention"] == {"rows": 3, "invented": 2, "share": 0.667}, cz["invention"]
        big = [0.6] * 6 + [0.1] * 114 + [0.1] * 30 + [0.2]
        assert cz["mean_dice_1k_plus"] == {"cases": 151, "mean_dice": round(1 - statistics.mean(big), 3)}, cz
        assert cz["mean_dice_all"]["cases"] == 273, cz["mean_dice_all"]
        s10 = ct_size_suggestion(cz)
        assert s10 and "50.0% of cases under 1,000" in s10 and "1,000 reference voxels" in s10, s10
        assert ct_size_suggestion({"under_1k": {"cases": 100, "hard_share": 0.2},
                                   "at_1k_to_10k": {"cases": 100, "hard_share": 0.1}}) is None  # 2x, not over 3x
        assert ct_size_suggestion({"under_1k": {"cases": 99, "hard_share": 0.5},
                                   "at_1k_to_10k": {"cases": 100, "hard_share": 0.05}}) is None  # too few cases
        assert "note" in ct_size_section(os.path.join(root, "missing.npz"), [ct_file])

        # Section 11: made-up chest matrices and index. p26 is scored in 2 runs and p27 has no index row; t9 is in the index
        # but in no matrix, so it must never be counted.
        ch_rows = {"Pneumonia": [], "Infiltration": []}
        ch_meta = []

        def chest_add(name, img, fu, view, err, runs=3):
            ch_rows[name].append((img, runs, err))
            if fu is not None:
                ch_meta.append(f"{img},{fu},{view}")

        for i in range(1, 11):
            chest_add("Pneumonia", f"p{i:02d}.png", 0, "PA", 0.1)
            chest_add("Pneumonia", f"p{i + 10:02d}.png", 6, "AP", 0.7)
        for i in range(21, 26):
            chest_add("Pneumonia", f"p{i:02d}.png", 3, "PA", 0.6)
        chest_add("Pneumonia", "p26.png", 0, "PA", 0.9, runs=2)
        chest_add("Pneumonia", "p27.png", None, None, 0.9)
        for i in range(1, 5):
            chest_add("Infiltration", f"i{i}.png", 1, "AP", 0.2)
        ch_meta.append("t9.png,9,PA")
        ch_index = os.path.join(root, "nih.csv")
        with open(ch_index, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("Image Index,Follow-up #,View Position\n" + "\n".join(ch_meta) + "\n")
        findings = {}
        for name, rows in ch_rows.items():
            findings[name] = os.path.join(root, f"chest_{name}.npz")
            np.savez(findings[name], case_id=np.array([r[0] for r in rows], dtype=str),
                     runs=np.array([r[1] for r in rows], dtype=np.int32),
                     mean_error=np.array([r[2] for r in rows], dtype=np.float32))
        ch = chest_section(findings, ch_index)
        pn = ch["Pneumonia"]
        assert pn["cases"] == 25 and pn["other_view_cases"] == 0, pn
        assert pn["by_follow_up"]["0"] == {"cases": 10, "mean_error": 0.1, "hard_share": 0.0}, pn["by_follow_up"]["0"]
        assert pn["by_follow_up"]["2-5"]["hard_share"] == 1.0 and pn["by_follow_up"]["6+"]["hard_share"] == 1.0, pn
        assert pn["by_follow_up"]["1"] == {"cases": 0, "mean_error": None, "hard_share": None}, pn["by_follow_up"]["1"]
        assert pn["by_view"]["PA"]["hard_share"] == round(5 / 15, 3) and pn["by_view"]["AP"]["cases"] == 10, pn["by_view"]
        assert ch["Infiltration"]["cases"] == 4 and ch["Infiltration"]["by_follow_up"]["1"]["hard_share"] == 0.0
        assert ch["all_findings"]["cases"] == 29 and ch["all_findings"]["by_follow_up"]["1"]["cases"] == 4, ch["all_findings"]
        assert "note" in chest_section({}, ch_index) and "note" in chest_section(findings, os.path.join(root, "none.csv"))

        # Section 12: made-up axial files. Grade 1 has uncapped errors 0.5 (eight), 2.5 and 3.0; grade 2 has 1, 1, 1, 4.
        # The row with no millimetre truth is left out.
        ax_file = os.path.join(root, "axial_stenosis", "v1", "oof.csv")
        os.makedirs(os.path.dirname(ax_file), exist_ok=True)
        ax_lines = ["row,patient,structure,level,fold,y_mm,p_mm,y_grade,p_grade"]
        ax_lines += [f"{i},p{i},A,L1,0,5.0,{5.0 + e},1,1" for i, e in enumerate([0.5] * 8 + [2.5, 3.0])]
        ax_lines += [f"{i},q{i},B,L2,0,8.0,{8.0 - e},2,2" for i, e in enumerate([1.0, 1.0, 1.0, 4.0])]
        ax_lines += ["99,r,B,L2,0,,8.0,2,2"]
        with open(ax_file, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(ax_lines) + "\n")
        ax = axial_section([ax_file])
        assert ax["files"] == 1 and ax["rows"] == 14, ax
        g1, g2 = ax["by_grade"]["1"], ax["by_grade"]["2"]
        assert g1 == {"rows": 10, "median_mm": 0.5, "p90_mm": 2.55, "mean_mm": 0.95, "at_cap_share": 0.2}, g1
        assert g2 == {"rows": 4, "median_mm": 1.0, "p90_mm": 3.1, "mean_mm": 1.75, "at_cap_share": 0.25}, g2
        assert ax["by_structure"]["A"]["rows"] == 10 and ax["by_structure"]["B"]["rows"] == 4, ax["by_structure"]
        assert "note" in axial_section([])
        print("selftest ok")
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mine the records for patterns and write a markdown report.")
    parser.add_argument("--since", default="2026-10-13",
                        help="ledger rows dated on or after this day count for the coverage section")
    parser.add_argument("--write", metavar="FILE", help="write the report here instead of printing it")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    parser.add_argument("--selftest", action="store_true", help="run on made-up inputs in a temp folder and exit")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    rep = build(ROOT, args.since)
    text = json.dumps(rep, indent=2, default=str) if args.json else render(rep)
    if args.write:
        folder = os.path.dirname(os.path.abspath(args.write))
        os.makedirs(folder, exist_ok=True)
        with open(args.write, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {args.write}")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
