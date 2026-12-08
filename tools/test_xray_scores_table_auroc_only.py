"""The X-ray scores table gives AUROC to a method that supplies only continuous scores.

A method with fracture_score but no fracture_pred has has_score true and scored false. AUROC needs
only the score, so its row must appear; the counting metrics need predictions and must not.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "modalities" / "xray" / "eval"))

import recompute  # noqa: E402


def test_score_only_method_gets_auroc_but_no_counting_rows():
    dataset = next(iter(recompute.STRATA))
    rows = pd.DataFrame({
        "in_scope": ["1"] * 4,
        "image": ["a", "b", "c", "d"],
        "patient": ["p1", "p2", "p3", "p4"],
        "truth": ["0", "1", "0", "1"],
        "fracture_pred": ["", "", "", ""],
        "fracture_score": ["0.1", "0.9", "0.2", "0.8"],
    })
    for stratum in recompute.STRATA[dataset]:
        rows["st_" + stratum] = "1"
    group = recompute.Group("only_scores", dataset, "test", rows)
    assert group.has_score and not group.scored

    table = recompute.scores_table({("only_scores", dataset, "test"): group})

    metrics = {key[3] for key in table}
    assert "auroc" in metrics
    assert metrics == {"auroc"}
