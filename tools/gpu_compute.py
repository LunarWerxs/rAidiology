"""Graphics-card time and compute per kind of scan: the one owner of that count (the scoreboard only draws it).

The owner (2026-11-07): "actual hours spent. On GPU per model", then "Are they multiplied.. The cloud ones", then "keep
those separate.. Or actually. Maybe we keep a like... Running total of some kind of standardized ... Gpu compute. Like..
Terraflpps ... standardize the time and.. Also track actual time?"

Three numbers per kind of scan, kept apart:
  clock_hours   how long work for it was running, on any card (overlaps counted once).
  card_hours    graphics-card time it got. A card shared by several jobs at once gives each job an equal share of
                each moment, so the owner's one card and a rented pod running four jobs are never counted four times;
                an AWS fleet box runs one job and gives it its whole life (launch to end, as the bill counts it).
  std_hours     card_hours in the owner's card's terms: each card's share times its rated single-precision speed
                (maker's spec, TFLOPS below) divided by the RTX 4070 Ti's. pflop_hours is the same work in petaFLOP-hours
                (1e15 calculations a second for an hour), at rated peak; real jobs reach far less (an H100 measured about
                2.6x the 4070 Ti on the CT fold, rated 1.7x: memory raidiology-h100-vs-4070ti-measured-v121-ct-fold).

Sources: ledger/*.jsonl (each run's seconds less numbers.card_wait_s, written when it ends; training and model reads;
judge-only and on-a-processor rows apart, tools/ideas_register.py run_class plus the names below) and the AWS fleet's
machine ledger (~/.hydra-gpu/ledger.jsonl, one row per machine: card, launch, end, dollars). Rows the fleet boxes wrote
to the run ledger are skipped (the machine ledger has them whole); rows a pod wrote twice count once.
Rated FP32 TFLOPS: RTX 4070 Ti 40.1, H100 SXM 80 GB 67 (NVIDIA H100 page), RTX PRO 6000 Blackwell Server 120 (NVIDIA
datasheet). The rented pods of 8 Oct (hosts b3bd88c1b0c0, 643a490679c4) ran H100 80GB HBM3 (their logs say so).

Run: python tools/gpu_compute.py [--write]   (--write puts it in records/scoreboard.json; then python tools/scoreboard.py)
"""
import argparse
import collections
import datetime as dt
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from ideas_register import run_class  # noqa: E402

TFLOPS = {"RTX 4070 Ti": 40.1, "H100": 67.0, "RTX PRO 6000 Blackwell": 120.0}
BASE = "RTX 4070 Ti"
POD_CARD = {"b3bd88c1b0c0": "H100", "643a490679c4": "H100"}
HOME_HOST = "MPC-HELL"

AREA_RULES = [  # (area key, run-ledger kind regex, name regex); kinds first, then names; first match wins
    ("mammography", r"^(cbis)$", r"mammo|cbis|cmmd|vindr-mammo|breast|omama"),
    ("lung-ct", r"^(nodule|nodule-det)$", r"lung|nodule|malignan|lidc|luna|nlst|candidates_oof|stage \d|fpr"),
    ("spine-mri", r"^(grader|foramen|axial_stenosis)$", r"^spine recipe|^spine speed|foramen|stenosis|herniation|"
                                                       r"disc|pfirrmann|spider|grader|spine mri"),
    ("chest-xray", r"^(reader|final_eval|chest_.*)$", r"taix|chest|nih|cxr|padchest|chexpert|^mae pretrain"),
    ("lumbar-xray", r"^(corners|corners_refine)$", r"spine xray|corners|landmark|slips|lumbar x|cobb"),
    ("fracture-xray", r"^(detector)$", r"xray|x-ray|fracture|frac|grazped|mura|orthofrac|visits|mae |hotcell"),
    ("ct", r"^(segmenter|baselines)$", r"\bct\b|genesis|segment|structure|totalseg|v1[2-4]\d"),
]
FLEET_RULES = [  # AWS fleet job name -> area; rival reads are their own bucket
    ("rival", r"^rival"),
    ("ct", r"^(ctfine|ctpush|v1[234]\d|v3|drill|ab163)"),
    ("mammography", r"^mammo"), ("lung-ct", r"^lung"), ("chest-xray", r"^chest"),
    ("spine-mri", r"^spine"), ("fracture-xray", r"^(fx|frac)"), ("lumbar-xray", r"^lumbar"),
]
PROC_RE = re.compile(r"on a processor|\bcpu\b|processor", re.I)
TRAINISH_RE = re.compile(r"pretrain|finetune|\bseed \d|^grader v|^foramen v|^axial_stenosis v|^nodule v\d+ \d+-fold|"
                         r"^refine |^coarse v|\btrain\b", re.I)
READISH_RE = re.compile(r"^predict |^nodule fpr|^mammo read|^xray visits|^stage \d|reading v\d|^ct reading", re.I)
NOT_MODEL_KINDS = {"architect", "check", "score", "board", "cost", "visitors", "prepare", "measurement"}


def card_of(name):
    for k in TFLOPS:
        if k.lower() in (name or "").lower():
            return k
    return None


def area_of(kind, name):
    for area, kre, _ in AREA_RULES:
        if re.search(kre, kind):
            return area
    for area, _, nre in AREA_RULES:
        if re.search(nre, name.lower()):
            return area
    return None


def when(s):
    d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return (d if d.tzinfo else d.astimezone()).astimezone(dt.timezone.utc)


def union_hours(spans):
    total, cs, ce = 0.0, None, None
    for s, e in sorted(spans):
        if ce is None or s > ce:
            if ce is not None:
                total += (ce - cs).total_seconds()
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None:
        total += (ce - cs).total_seconds()
    return total / 3600


def shares(jobs):
    """jobs: [(start, end, area)] on ONE card -> {area: hours}, each moment split equally among the jobs then running.
    A job with no length is dropped: its end sorts before its start and would leave it 'running' for good."""
    jobs = [j for j in jobs if j[1] > j[0]]
    ev = sorted([(s, 1, a) for s, e, a in jobs] + [(e, -1, a) for s, e, a in jobs], key=lambda x: (x[0], x[1]))
    out, live, t = collections.Counter(), collections.Counter(), None
    for at, k, a in ev:
        n = sum(live.values())
        if t is not None and n:
            dt_h = (at - t).total_seconds() / 3600
            for area, m in live.items():
                out[area] += dt_h * m / n
        live[a] += k
        if live[a] <= 0:
            del live[a]
        t = at
    return out


def most_cards_at_once(spans):
    """spans: [(start, end, card)] -> the most distinct cards busy at the same moment."""
    spans = [x for x in spans if x[1] > x[0]]
    ev = sorted([(s, 1, c) for s, e, c in spans] + [(e, -1, c) for s, e, c in spans], key=lambda x: (x[0], x[1]))
    live, best = collections.Counter(), 0
    for _, k, c in ev:
        live[c] += k
        if live[c] <= 0:
            del live[c]
        best = max(best, len(live))
    return best


def collect(root, fleet_ledger):
    seen, jobs = set(), collections.defaultdict(list)   # card id -> [(start, end, area)]
    model = {}                                          # card id -> card model
    for f in sorted(glob.glob(os.path.join(root, "ledger", "*.jsonl"))):
        for ln in open(f, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            key = (r.get("host"), r.get("name"), r.get("at"), r.get("seconds"))
            if key in seen:
                continue
            seen.add(key)
            kind, name, host = r.get("kind") or "", r.get("name") or "", r.get("host") or ""
            if kind in NOT_MODEL_KINDS or host.startswith("ip-") or not isinstance(r.get("seconds"), (int, float)):
                continue
            if PROC_RE.search(name):
                continue
            cls = run_class(name)
            if cls == "judge" and not TRAINISH_RE.search(name) and not READISH_RE.search(name):
                continue
            area = area_of(kind, name)
            if area is None:
                continue
            w = (r.get("numbers") or {}).get("card_wait_s")
            w = w.get("value") if isinstance(w, dict) else w
            net = max(0.0, r["seconds"] - (w if isinstance(w, (int, float)) else 0.0))
            end = when(r["at"])
            if host == HOME_HOST:
                cid, card = "pc", BASE
            elif host in POD_CARD:
                cid, card = "pod:" + host, POD_CARD[host]
            else:
                continue
            jobs[cid].append((end - dt.timedelta(seconds=net), end, area))
            model[cid] = card
    usd = collections.Counter()
    if os.path.exists(fleet_ledger):
        for ln in open(fleet_ledger, encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            card = card_of(d.get("gpu"))
            if not d.get("endedAt") or not card:
                continue
            area = next((a for a, rx in FLEET_RULES if re.search(rx, d.get("job") or "")), None)
            if area is None:
                continue
            cid = "aws:" + d["id"]
            jobs[cid].append((when(d["launchedAt"]), when(d["endedAt"]), area))
            model[cid] = card
            usd[area] += d.get("costUSD", 0.0)
    return jobs, model, usd


def compute(root, fleet_ledger):
    jobs, model, usd = collect(root, fleet_ledger)
    per = collections.defaultdict(collections.Counter)
    spans = collections.defaultdict(list)
    for cid, js in jobs.items():
        for area, h in shares(js).items():
            where = "pc" if cid == "pc" else "cloud"
            per[area]["card_hours_" + where] += h
            per[area]["card_hours"] += h
            per[area]["tflop_hours"] += h * TFLOPS[model[cid]]
        for s, e, a in js:
            spans[a].append((s, e, cid))
    out = {}
    for area, c in per.items():
        sp = spans[area]
        out[area] = {
            "clock_hours": round(union_hours([(s, e) for s, e, _ in sp]), 1),
            "card_hours": round(c["card_hours"], 1),
            "card_hours_pc": round(c["card_hours_pc"], 1),
            "card_hours_cloud": round(c["card_hours_cloud"], 1),
            "std_hours": round(c["tflop_hours"] / TFLOPS[BASE], 1),
            "pflop_hours": round(c["tflop_hours"] / 1000, 2),
            "cards_at_once": most_cards_at_once(sp),
            "cloud_usd": round(usd.get(area, 0.0), 2),
            "card_first": min(s for s, _, _ in sp).date().isoformat(),
            "card_last": max(e for _, e, _ in sp).date().isoformat(),
        }
    pc = jobs.get("pc", [])
    every = [(s, e) for js in jobs.values() for s, e, _ in js]
    model_areas = {k: v for k, v in out.items() if k != "rival"}
    totals = {
        "clock_hours": round(union_hours(every), 1),
        "pc_card_hours": round(union_hours([(s, e) for s, e, _ in pc]), 1),
        "card_hours": round(sum(v["card_hours"] for v in model_areas.values()), 1),
        "pc_card_hours_shared": round(sum(v["card_hours_pc"] for v in model_areas.values()), 1),
        "cloud_card_hours": round(sum(v["card_hours_cloud"] for v in model_areas.values()), 1),
        "std_hours": round(sum(v["std_hours"] for v in model_areas.values()), 1),
        "pflop_hours": round(sum(v["pflop_hours"] for v in model_areas.values()), 2),
        "cloud_usd": round(sum(usd.values()), 2),
        "rival_card_hours": out.get("rival", {}).get("card_hours", 0.0),
        "as_of": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
    }
    return model_areas, totals


NOTE = ("Clock hours: how long work for a kind of scan was running on any card, overlaps once. Card hours: graphics-card "
        "time it got; a card running several jobs at once gives each an equal share, an AWS fleet box gives its one job "
        "its whole billed life. Standard hours: card hours in the owner's RTX 4070 Ti's terms, by each card's rated "
        "single-precision speed (4070 Ti 40.1 TFLOPS, H100 67, RTX PRO 6000 Blackwell 120); petaFLOP-hours is the same at "
        "rated peak. Rival reads are counted apart. Counted by tools/gpu_compute.py from ledger/*.jsonl and the AWS "
        "fleet's machine ledger.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="put the numbers in records/scoreboard.json")
    ap.add_argument("--fleet-ledger", default=os.path.expanduser("~/.hydra-gpu/ledger.jsonl"))
    a = ap.parse_args()
    areas, totals = compute(ROOT, a.fleet_ledger)
    for k, v in sorted(areas.items(), key=lambda kv: -kv[1]["card_hours"]):
        print("%-14s clock %6.1f  card %6.1f (pc %5.1f, cloud %5.1f)  std %6.1f  %6.2f PFLOP-h  %d cards at once  $%.2f"
              % (k, v["clock_hours"], v["card_hours"], v["card_hours_pc"], v["card_hours_cloud"], v["std_hours"],
                 v["pflop_hours"], v["cards_at_once"], v["cloud_usd"]))
    print("totals", json.dumps(totals))
    if a.write:
        path = os.path.join(ROOT, "records", "scoreboard.json")
        raw = open(path, encoding="utf-8").read()
        d = json.loads(raw)
        for k, v in areas.items():
            d.setdefault("effort", {}).setdefault(k, {})
            for old in ("card_hours_pc", "card_hours_cloud", "cloud_clock_hours", "cloud_most_at_once", "cloud_gpu_usd"):
                d["effort"][k].pop(old, None)
            d["effort"][k]["gpu"] = v
        for old in ("card_hours_pc_total", "card_hours_cloud_total", "cloud_clock_hours_total"):
            d.pop(old, None)
        d["gpu_totals"] = totals
        d["effort_note"] = NOTE
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(d, fh, indent=1, ensure_ascii="\\u" in raw)
        print("wrote", path)


if __name__ == "__main__":
    main()
