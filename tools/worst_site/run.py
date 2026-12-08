"""Every reader's worst site, from out-of-fold development rows only.

Runs the six modality modules beside this file (chest, ct, mammo, spine_mri, spine_xray, xray), each in its own
process because two of them import a different `datasets` module under the same name. Each module's rows() gives a
line's overall number and the same number on each site or subgroup (collection, view, body part, age band, scanner
cohort, level), with a 95% interval from 1,000 resamples of patients. For each line this prints the site where the
reader is weakest among those with at least 30 units; a smaller subgroup is listed in the JSON, never chosen, and so
is a kappa subgroup a module marks narrow (its grades spread too little for kappa to rank it). No test
row is read by any module. Every row goes to work/eval/worst_site.json, the source of VS_DOCTORS' "Worst site" section.

Usage: python tools/worst_site/run.py [--only chest ct ...]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODULES = ("chest", "ct", "mammo", "spine_mri", "spine_xray", "xray")
SMALL = 30
OUT = os.path.join(ROOT, "work", "eval", "worst_site.json")
# A module prints its own progress, so the child sends that to stderr and writes its rows to a file.
CHILD = ("import contextlib, json, sys; sys.path.insert(0, %r)\n"
         "with contextlib.redirect_stdout(sys.stderr):\n"
         "    import %s as m\n"
         "    rows = m.rows()\n"
         "with open(%r, 'w', encoding='utf-8') as f:\n"
         "    json.dump(rows, f, default=lambda o: o.item() if hasattr(o, 'item') else str(o))\n")


def run_all(names):
    """Each module's rows, keyed by module, from processes run side by side (each takes three to six minutes)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    part = {n: OUT[:-len(".json")] + ".%s.part.json" % n for n in names}
    procs = {n: subprocess.Popen([sys.executable, "-I", "-c", CHILD % (HERE, n, part[n])], cwd=ROOT,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=flags)
             for n in names}
    got = {}
    for n, p in procs.items():
        _, err = p.communicate()
        if p.returncode:
            raise SystemExit("%s.py failed:\n%s" % (n, err.decode("utf-8", "replace")[-2000:]))
        with open(part[n], encoding="utf-8") as f:
            got[n] = json.load(f)
        os.remove(part[n])
    return got


def is_all(r):
    return r.get("site_key") == "all" or str(r.get("site", "")).startswith("all")


def is_small(r):
    """A module marks a small subgroup with a `small` field or by "(small)" in its site name (spine_mri.py counts
    patients, not rows: Siemens 3T's 30 discs are 5 patients)."""
    return bool(r.get("small")) or "(small)" in str(r.get("site", "")) or int(r.get("n") or 0) < SMALL


def worst(rows):
    """Per (reader, line, metric): the overall row and the weakest site with at least SMALL units (None when the
    line has no site split)."""
    lines = {}
    for r in rows:
        lines.setdefault((r["reader"], r["line"], r["metric"]), []).append(r)
    out = []
    for key, rs in lines.items():
        sites = [r for r in rs if not is_all(r) and not is_small(r) and not r.get("narrow")]
        pick = None
        if sites:
            sign = 1 if rs[0].get("higher_is_better", True) else -1
            pick = min(sites, key=lambda r: sign * float(r["value"]))
        out.append({"reader": key[0], "line": key[1], "metric": key[2], "overall": rs[0]["overall"],
                    "worst": pick, "sites": len(sites), "small_sites": sum(1 for r in rs if is_small(r) and not is_all(r)),
                    "narrow_sites": sum(1 for r in rs if r.get("narrow") and not is_small(r) and not is_all(r))})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=MODULES)
    a = ap.parse_args()
    t0 = time.time()
    got = run_all(a.only or MODULES)
    rows = [dict(r, module=n) for n, rs in got.items() for r in rs]
    table = worst(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "small_below": SMALL, "lines": table, "rows": rows}, f,
                  indent=1)
    for t in table:
        w = t["worst"]
        tail = ("worst %s: %.4g (95%% %.4g to %.4g, n=%d)" % (w["site"], w["value"], w["lo"], w["hi"], w["n"])
                if w else "no site split")
        print("%s | %s [%s]: overall %.4g; %s" % (t["reader"][:40], t["line"][:70], t["metric"], t["overall"], tail))
    print("%d rows, %d lines, written to %s in %.0f s" % (len(rows), len(table), OUT, time.time() - t0))


if __name__ == "__main__":
    main()
