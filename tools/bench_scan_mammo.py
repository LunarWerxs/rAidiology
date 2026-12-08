"""Feature bench plug-in: mammography (CMMD). The cache is mammo.py's `features` pass over the development pictures
(work/eval/mammo/features-v30/ or wherever the fleet job's output was fetched): each picture's pooled embedding and last
feature map, read by the fold net that held the picture out. Scoring unit: the breast (patient + side), as the full runs do."""
import numpy as np
import screen_bench as sb

NAME = "mammo"
LINE = 0.8147          # the five-version read, per breast (release/cards/mammography.md); shown, never used to rank
COLS = {"y": "label", "patient": "patient", "view": "view", "fold": "fold"}


def load(cache):
    meta_cols = dict(COLS, unit="unit")
    import csv, os
    # the unit column is built here: a breast is a patient's side
    with open(os.path.join(cache, "meta.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ds = sb.load_cache_arrays(cache, dict(COLS, unit="patient"))
    ds["unit"] = np.array([r["patient"] + "|" + r["side"] for r in rows])
    return ds


def calibration():
    """Past mammo ideas the head-level bench can express (data/screen/calibration.json holds their full verdicts and deltas)."""
    import json, os
    cal = {i["id"]: i for i in json.load(open(os.path.join(sb.ROOT, "data", "screen", "calibration.json")))["ideas"]}

    def e(idea, control, cand, how, **kw):
        c = cal[str(idea)]
        return dict(idea=idea, title=c["title"][:100], full_verdict=c["full_verdict"], full_delta=c["full_delta"],
                    control=control, candidate=cand, how=how, **kw)
    return [
        e(187, {}, {}, "both views pooled per breast at the score vs each picture scored alone (picture level)",
          level="picture", broadcast_candidate=True),
        e(56, {}, {"pool": "attn"}, "gated attention pooling over the 160 cells (trained on frozen cells) vs mean pooling"),
        e(199, {}, {"view": "feat"}, "both views' vectors joined before the head, vs scores averaged after"),
        e(173, {}, {"wd": 0.1}, "loose: stronger weight decay on the head only (the full run regularised the whole net)"),
        e(198, {}, {"lr": 3e-3}, "loose: a lower head learning rate (the full run lowered the whole net's)"),
        e(201, {}, {"lr": 2e-2}, "loose: a doubled head learning rate (the full run doubled the whole net's, with batch 24)"),
        e(124, {}, {"epochs": 800}, "loose: the head trained four times as long (the full run trained the whole net 4x)"),
    ]
