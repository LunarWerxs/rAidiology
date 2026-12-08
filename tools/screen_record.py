"""The screen record: the only reader and writer of an idea's cheap screen result and its calibration.

Owner, 2026-11-08: every rAidiology idea passes a cheap screen first (cached frozen-backbone features, or a short
small one-fold run), and only a screen winner gets a full GPU fleet run. A screen is trusted only after it is
calibrated against the ideas already scored at full price for that model. About 20 ideas went straight to full runs
in two days and 5 were kept, so fleet.py refuses a full run for an idea with no recorded screen pass from a
calibrated screen (fleet.check_screen). ideas_register.py reads the same record for its stage.

Two files, one row per result, appended (records/ideas/):
  screens.jsonl            idea, model, verdict (pass|fail), measure, value, baseline, calibration, commit, at, source
  screen_calibrations.jsonl  id (the calibration's own name, e.g. "lung-frozen-v1": one screen of one model checked
                             against that model's ideas already scored at full price), model, screen (what the screen
                             is), agree (its agreement with the full-run verdicts), n (scored ideas it was checked on), ok,
                             commit, at, source
A calibration is the screen's, never an idea's: it is recorded first, and each screen row names it (calibration). Keyed
by idea, every idea that passed would carry a calibration of its own, and a pass could vouch for itself.
`model` is the modality key ideas.jsonl uses (lung, mammo, ct, chest_xray, spine_mri, spine_xray, xray).
Idea ids come from records/ideas/ideas.jsonl (ideas_check.modalities reads it).

screen_passed(idea) is true only when the idea's NEWEST screen row is a pass, the calibration it names exists with ok
true, and both name the same model as the idea's ideas.jsonl row.

The record folder is the repository's, unless SCREEN_RECORD_ROOT (or the root argument) points elsewhere; tests use a
scratch folder and never write to records/.

    python tools/screen_record.py --selftest
    python tools/screen_record.py --why IDEA      print whether IDEA may take a full run, and why
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ideas_check  # noqa: E402

ROOT = os.path.dirname(HERE)
ENV = "SCREEN_RECORD_ROOT"
MODELS = ("lung", "mammo", "ct", "chest_xray", "spine_mri", "spine_xray", "xray")
VERDICTS = ("pass", "fail")
SCREEN_FIELDS = ("idea", "model", "verdict", "measure", "value", "baseline", "calibration", "commit", "at", "source")
CAL_FIELDS = ("id", "model", "screen", "agree", "n", "ok", "commit", "at", "source")


def root(r=None):
    return r or os.environ.get(ENV) or ROOT


def paths(r=None):
    """(ideas.jsonl, screens.jsonl, screen_calibrations.jsonl) under the record root."""
    base = os.path.join(root(r), "records", "ideas")
    return (os.path.join(base, "ideas.jsonl"), os.path.join(base, "screens.jsonl"),
            os.path.join(base, "screen_calibrations.jsonl"))


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def idea_models(r=None):
    """{idea id: modality} from the ideas register (ideas_check.modalities)."""
    with open(paths(r)[0], encoding="utf-8") as fh:
        return ideas_check.modalities(fh.read().splitlines())


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def calibration(cid, cals):
    """The newest calibration row named cid, or None."""
    return newest([c for c in cals if str(c.get("id")) == str(cid)])


def screen_problem(row, models, cals):
    missing = [k for k in SCREEN_FIELDS if row.get(k) in (None, "")]
    if missing:
        return "missing field(s) %s" % ", ".join(missing)
    if str(row["idea"]) not in models:
        return "unknown idea id %r (not in ideas.jsonl)" % row["idea"]
    if row["verdict"] not in VERDICTS:
        return "verdict %r is not pass or fail" % row["verdict"]
    if row["model"] not in MODELS or row["model"] != models[str(row["idea"])]:
        return "model mismatch: %r, but idea %s is %r" % (row["model"], row["idea"], models[str(row["idea"])])
    for k in ("value", "baseline"):
        if not is_number(row[k]):
            return "%s %r is not a number" % (k, row[k])
    cal = calibration(row["calibration"], cals)
    if cal is None:
        return "unknown calibration %r (record the screen's calibration first, with append_calibration)" % row["calibration"]
    if cal.get("model") != row["model"]:
        return "calibration %r is for model %r, not %r" % (row["calibration"], cal.get("model"), row["model"])
    return None


def calibration_problem(row, cals):
    missing = [k for k in CAL_FIELDS if row.get(k) in (None, "")]
    if missing:
        return "missing field(s) %s" % ", ".join(missing)
    if row["model"] not in MODELS:
        return "model %r is not one of %s" % (row["model"], ", ".join(MODELS))
    old = calibration(row["id"], cals)
    if old is not None and old.get("model") != row["model"]:
        return "calibration %r already names model %r, not %r" % (row["id"], old.get("model"), row["model"])
    if not is_number(row["agree"]):
        return "agree %r is not a number" % row["agree"]
    if not isinstance(row["n"], int) or isinstance(row["n"], bool) or row["n"] < 1:
        return "n %r is not a count of scored ideas" % row["n"]
    if not isinstance(row["ok"], bool):
        return "ok %r is not true or false" % row["ok"]
    return None


def append_screen(row, r=None):
    """Append one screen result. Refuses (ValueError) a row with a missing field, an unknown idea, a model that is not
    the idea's own, or a calibration that is not recorded for that model."""
    problem = screen_problem(row, idea_models(r), read_rows(paths(r)[2]))
    if problem:
        raise ValueError("screen row refused: %s" % problem)
    row = dict(row, idea=str(row["idea"]))
    with open(paths(r)[1], "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def append_calibration(row, r=None):
    """Append one screen calibration. Refuses (ValueError) a row with a missing field, an unknown model, or an id
    already recorded for another model."""
    problem = calibration_problem(row, read_rows(paths(r)[2]))
    if problem:
        raise ValueError("calibration row refused: %s" % problem)
    row = dict(row, id=str(row["id"]))
    with open(paths(r)[2], "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def newest(rows):
    """The row with the latest 'at'; a tie goes to the row written later (the file is appended in order)."""
    best = None
    for i, row in enumerate(rows):
        key = (str(row.get("at") or ""), i)
        if best is None or key > best[0]:
            best = (key, row)
    return best[1] if best else None


def newest_screens(r=None):
    """{idea id: its newest screen row} for every idea with a screen row (ideas_register reads it)."""
    by = {}
    for row in read_rows(paths(r)[1]):
        by.setdefault(str(row.get("idea")), []).append(row)
    return {i: newest(rows) for i, rows in by.items()}


def screen_passed(idea, r=None):
    """(ok, why): True only for an idea whose newest screen is a pass, with a calibration row (ok true) and the same
    model as its ideas.jsonl row."""
    idea = str(idea).strip()
    models = idea_models(r)
    if idea not in models:
        return False, "idea %s is not in records/ideas/ideas.jsonl" % idea
    model = models[idea]
    screens = [row for row in read_rows(paths(r)[1]) if str(row.get("idea")) == idea]
    if not screens:
        return False, "no screen is recorded for idea %s" % idea
    top = newest(screens)
    if top["verdict"] != "pass":
        return False, "idea %s's newest screen (at %s) is %s" % (idea, top.get("at"), top["verdict"])
    if top.get("model") != model:
        return False, "idea %s's screen names model %r, but the idea is %r" % (idea, top.get("model"), model)
    cal = calibration(top.get("calibration"), read_rows(paths(r)[2]))
    if cal is None:
        return False, ("idea %s has a passed screen but no calibration %r is recorded"
                       % (idea, top.get("calibration")))
    if cal.get("model") != model:
        return False, "idea %s's calibration names model %r, but the idea is %r" % (idea, cal.get("model"), model)
    if cal.get("ok") is not True:
        return False, ("idea %s's screen calibration is not ok (agree %s on %s scored ideas)"
                       % (idea, cal.get("agree"), cal.get("n")))
    return True, ("idea %s: screen pass at %s, calibration ok (agree %s on %s scored ideas)"
                  % (idea, top.get("at"), cal.get("agree"), cal.get("n")))


def selftest():
    """Scratch record: an ideas register with four ideas, then every refusal and the one pass."""
    tmp = tempfile.mkdtemp(prefix="screen_record_")
    try:
        ideas = os.path.join(tmp, "records", "ideas")
        os.makedirs(ideas)
        with open(os.path.join(ideas, "ideas.jsonl"), "w", encoding="utf-8") as fh:
            for i, m in (("901", "lung"), ("902", "mammo"), ("903", "lung"), ("904", "ct")):
                fh.write(json.dumps({"id": i, "modality": m, "title": "scratch " + i}) + "\n")
        now = "2026-11-08T10:00:00Z"
        base = {"measure": "AUC", "value": 0.9, "baseline": 0.88, "commit": "abc1234", "at": now, "source": "selftest"}

        def refused(fn, row):
            try:
                fn(row, tmp)
            except ValueError as e:
                return str(e)
            return None

        cal = {"id": "lung-frozen-v1", "model": "lung", "screen": "frozen features, one fold", "agree": 0.9, "n": 12,
               "ok": True, "commit": "abc1234", "at": now, "source": "selftest"}
        bad_cal = dict(cal, id="ct-frozen-v1", model="ct", ok=False, n=3)
        scr = dict(base, idea="901", model="lung", verdict="pass", calibration="lung-frozen-v1")

        def says(idea, word):
            ok, why = screen_passed(idea, tmp)
            assert not ok and word in why, (idea, ok, why)

        # before any calibration: a screen row must name a recorded one; a calibration needs a known model and its fields
        assert "unknown calibration" in refused(append_screen, scr), "a screen with no recorded calibration accepted"
        assert "is not one of" in refused(append_calibration, dict(cal, model="kidney")), "calibration model not checked"
        assert "missing field" in refused(append_calibration, {k: v for k, v in cal.items() if k != "agree"})
        assert not os.path.exists(paths(tmp)[1]) and not os.path.exists(paths(tmp)[2]), "a refused row was written"
        assert refused(append_calibration, cal) is None and refused(append_calibration, bad_cal) is None
        assert "already names model" in refused(append_calibration, dict(cal, model="ct")), "a calibration changed model"
        # screen refusals: a wrong model, a missing field, an unknown idea, a calibration of another model, all named
        assert "model mismatch" in refused(append_screen, dict(scr, model="mammo")), "screen model not checked"
        assert "missing field" in refused(append_screen, {k: v for k, v in scr.items() if k != "measure"}), "no missing"
        assert "unknown idea" in refused(append_screen, dict(scr, idea="999")), "unknown screen idea accepted"
        assert "is for model" in refused(append_screen, dict(scr, idea="904", model="ct")), "a lung calibration on ct"
        assert not os.path.exists(paths(tmp)[1]), "a refused row was written"
        # a pass with an ok calibration passes; an idea with no screen is refused
        assert refused(append_screen, scr) is None
        assert screen_passed("901", tmp)[0] is True, screen_passed("901", tmp)
        says("902", "no screen")                                # 902 is a real idea with no screen yet
        assert screen_passed("999", tmp)[0] is False
        # newest fail is refused, even after an older pass
        append_screen(dict(scr, idea="903", at="2026-11-07T10:00:00Z"), tmp)
        append_screen(dict(scr, idea="903", verdict="fail", at="2026-11-08T11:00:00Z"), tmp)
        says("903", "newest screen")
        assert newest_screens(tmp)["903"]["verdict"] == "fail" and newest_screens(tmp)["901"]["verdict"] == "pass"
        # a pass under an ok-false calibration is refused
        append_screen(dict(scr, idea="904", model="ct", calibration="ct-frozen-v1"), tmp)
        says("904", "not ok")
        # a hand-written pass naming a calibration never recorded is refused by the gate
        with open(paths(tmp)[1], "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(dict(scr, idea="902", model="mammo", calibration="gone")) + "\n")
        says("902", "no calibration")
        assert len(read_rows(paths(tmp)[1])) == 5, "rows written: %d" % len(read_rows(paths(tmp)[1]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("screen_record selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--why", metavar="IDEA", help="print whether IDEA may take a full run, and why")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.why:
        ok, why = screen_passed(a.why)
        print(("PASS " if ok else "NO PASS ") + why)
        return 0 if ok else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
