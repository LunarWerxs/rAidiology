"""Refuse a download plan that would bring a CT test scan, or any scan outside development, to the machine.

CT test scans never go to a rented box (docs/REMOTE.md). The plan (`tools/cloud_store.py presign`, made at home with
the test scans excluded) is the only thing that decides what a box downloads, so the box checks it against the
committed split before pulling a byte (tools/remote/aws/v3cache.sh): every member must belong to a development
scan or be the dataset's meta.csv, and with --complete every development scan must be there with as many members
as the first one has.

Usage: python plan_check.py PLAN.json [--complete]     (exit 0 only when the plan is clean)
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import split as split_mod  # noqa: E402


def check(plan, split, complete):
    """Return (ok, lines): what the plan holds and every reason it is refused."""
    dev = set(split["dev_folds"])
    test = set(split["test"])
    lines, bad = [], []
    if plan.get("kind") == "zip":
        names = [r["p"] for r in plan["files"]]
    else:
        names = [r["p"] for s in plan.get("shards", []) for r in s["files"]]
    per = collections.Counter()
    meta = 0
    for p in names:
        parts = p.split("/")
        if len(parts) == 2 and parts[1] == "meta.csv":
            meta += 1
        elif len(parts) > 2 and parts[1] in dev:
            per[parts[1]] += 1
        else:
            bad.append(p)
    lines.append("%d members: %d development scans, meta.csv %d" % (len(names), len(per), meta))
    if bad:
        tests = [p for p in bad if len(p.split("/")) > 2 and p.split("/")[1] in test]
        lines.append("REFUSED: %d member(s) outside development, %d of a test scan, e.g. %s"
                     % (len(bad), len(tests), ", ".join(bad[:3])))
    if complete:
        missing = sorted(dev - set(per))
        sizes = collections.Counter(per.values())
        if missing:
            lines.append("REFUSED: %d development scan(s) missing, e.g. %s" % (len(missing), ", ".join(missing[:5])))
        if len(sizes) > 1:
            lines.append("REFUSED: development scans differ in member count %s" % dict(sizes))
        if meta != 1:
            lines.append("REFUSED: meta.csv %d times" % meta)
    return not any(x.startswith("REFUSED") for x in lines), lines


def selftest():
    """A clean plan passes; a test scan's member, an unknown scan, a missing or short scan and a second
    meta.csv are each refused."""
    root = "Totalsegmentator_dataset_v300"
    split = {"dev_folds": {"s0001": 0, "s0002": 1}, "test": ["s0009"]}

    def zplan(*names):
        return {"kind": "zip", "files": [{"p": "%s/%s" % (root, n)} for n in names]}
    whole = ["meta.csv", "s0001/ct.nii.gz", "s0001/segmentations/a.nii.gz",
             "s0002/ct.nii.gz", "s0002/segmentations/a.nii.gz"]
    cases = [
        ("clean", zplan(*whole), True, True),
        ("a test scan's member", zplan(*whole, "s0009/ct.nii.gz"), True, False),
        ("a test scan, not checked whole", zplan("s0001/ct.nii.gz", "s0009/ct.nii.gz"), False, False),
        ("an unknown scan", zplan(*whole, "s0003/ct.nii.gz"), True, False),
        ("a loose file", zplan(*whole, "readme.txt"), True, False),
        ("a missing scan", zplan(*whole[:3]), True, False),
        ("a short scan", zplan(*whole[:-1]), True, False),
        ("two meta.csv", zplan(*whole, "meta.csv"), True, False),
        ("part of the set, not checked whole", zplan("s0001/ct.nii.gz"), False, True),
        ("a shard plan with a test scan", {"shards": [{"files": [{"p": "%s/s0009/ct.nii.gz" % root}]}]}, False, False),
    ]
    failed = 0
    for name, plan, complete, want in cases:
        ok, lines = check(plan, split, complete)
        if ok != want:
            failed += 1
            print("FAIL %s: %s, %s" % (name, ok, lines))
    print("plan_check selftest: %d of %d cases right" % (len(cases) - failed, len(cases)))
    return failed == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--complete", action="store_true", help="also require every development scan, whole")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.plan:
        ap.error("a plan is needed")
    plan = json.load(open(a.plan, encoding="utf-8"))
    split = json.load(open(split_mod.PATH, encoding="utf-8"))
    ok, lines = check(plan, split, a.complete)
    print("\n".join(lines))
    print("plan clean" if ok else "plan refused")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
