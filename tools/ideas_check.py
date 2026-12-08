"""Refuse two idea rows with the same id in records/ideas/ideas.jsonl, and give the next free id.

Found 2026-11-07: four workers ran at once, each took "the next number" from the file as it read it at its start, and two
pairs landed the same id (184 for CT's 96,000-step v148 and spine X-ray's Honduran repeat; 186 for mammography's
higher resolution and lung's cross-fitted heat). A verdict written "to idea 184" could then land on the other line's row.
They were renumbered to 188 and 189. cycle.py runs this on every land that changes the file (.claude/cycle.json, unit
"ideas"), so a clash is refused before it is pushed; a worker takes its number with --next just before it appends.

    python tools/ideas_check.py              exit 1 and a line per id used twice
    python tools/ideas_check.py --next       print the next free id (one more than the highest number used)
    python tools/ideas_check.py --selftest
"""
import json
import os
import re
import sys

LEDGER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "records", "ideas", "ideas.jsonl")


def ids(lines):
    """[(line number, id)] for every row of the ledger's text lines."""
    out = []
    for n, ln in enumerate(lines, 1):
        if ln.strip():
            out.append((n, str(json.loads(ln)["id"])))
    return out


def modalities(lines):
    """{id: modality} for every row of the ledger's text lines (the screen record checks an idea's model with it)."""
    out = {}
    for ln in lines:
        if ln.strip():
            r = json.loads(ln)
            out[str(r["id"])] = r.get("modality")
    return out


def clashes(rows):
    """{id: [line numbers]} for every id on more than one row."""
    seen = {}
    for n, i in rows:
        seen.setdefault(i, []).append(n)
    return {i: ns for i, ns in seen.items() if len(ns) > 1}


def next_free(rows):
    """One past the largest number any id starts with, so 152b (the variant of 152) counts as 152."""
    nums = [int(m.group()) for _, i in rows for m in [re.match(r"\d+", i)] if m]
    return max(nums + [0]) + 1


# The fleet queue names each line's results cite (lung186-score, mammo2-hires, ct5, spine177, fx164, chest156; a rival
# read, rival*, may sit on any line). While two rows shared id 186, the mammography and the lung workers each wrote their
# result onto both, and after the renumbering mammography's 1536 x 960 row carried the lung cross-fit's CPM (found
# 2026-11-07 in the fleet audit; restored from 0f87853). A row citing another line's queue is refused.
QUEUE_OF = {"xray": "fx", "spine_mri": "spine", "spine_xray": "spine", "lung": "lung", "mammo": "mammo",
            "chest_xray": "chest", "ct": "ct"}


def foreign_queues(lines):
    """[(line number, id, modality, queue prefix)] for every result text that cites another line's fleet queue."""
    out = []
    for n, ln in enumerate(lines, 1):
        if not ln.strip():
            continue
        r = json.loads(ln)
        own = QUEUE_OF.get(r.get("modality"))
        res = r.get("result")
        text = res.get("text") if isinstance(res, dict) else None
        if not own or not text:
            continue
        for q in sorted(set(re.findall(r"\b(lung|mammo|ct|spine|fx|chest)(?=\d)", text))):
            if q != own:
                out.append((n, str(r["id"]), r.get("modality"), q))
    return out


def selftest():
    rows = ids(['{"id": "1"}', '', '{"id": "2"}', '{"id": "2"}', '{"id": "x9"}'])
    assert clashes(rows) == {"2": [3, 4]}, clashes(rows)
    assert next_free(rows) == 3
    assert clashes(ids(['{"id": "1"}', '{"id": "2"}'])) == {}
    mixed = ['{"id": "186", "modality": "mammo", "result": {"text": "lung186-score on the AWS fleet"}}',
             '{"id": "187", "modality": "mammo", "result": {"text": "fleet queue mammo2-pair; rivalmammo2 read"}}',
             '{"id": "9", "modality": "other", "result": {"text": "lung1"}}']
    assert foreign_queues(mixed) == [(1, "186", "mammo", "lung")], foreign_queues(mixed)
    print("ideas_check selftest ok")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    with open(LEDGER, encoding="utf-8") as f:
        rows = ids(f.read().splitlines())
    if "--next" in sys.argv:
        print(next_free(rows))
        return
    bad = clashes(rows)
    for i, ns in sorted(bad.items(), key=lambda x: x[1][0]):
        print("%s: idea %s is on lines %s; give the later row the next free id (%d)"
              % (os.path.relpath(LEDGER), i, ", ".join(map(str, ns)), next_free(rows)))
    with open(LEDGER, encoding="utf-8") as f:
        foreign = foreign_queues(f.read().splitlines())
    for n, i, mod, q in foreign:
        print("%s:%d: idea %s is a %s row but its result cites a %s* fleet queue: another line's result written onto it"
              % (os.path.relpath(LEDGER), n, i, mod, q))
    sys.exit(1 if bad or foreign else 0)


if __name__ == "__main__":
    main()
