"""A development picture that is a copy of a test picture never trains a fold, and is still scored out of fold."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copies  # noqa: E402
import detector  # noqa: E402


def test_copies_never_train_but_are_scored(monkeypatch):
    n = 50
    df = pd.DataFrame({"dataset": "fracatlas", "image": ["%d.jpg" % i for i in range(n)], "patient": np.arange(n),
                       "fold": np.arange(n) % 5})
    pairs = [("fracatlas", "t1", "fracatlas", "7.jpg", 2, 1.0, 1.0, 1.0), ("fracatlas", "t2", "fracatlas", "11.jpg", 1, 1.0, 1.0, 1.0)]
    monkeypatch.setattr(copies, "find", lambda *a, **k: {"test": pairs, "cross_fold": []})
    plain = [detector.fold_rows(df, np.arange(n), k, 5, 0.2) for k in range(5)]
    assert detector.mark_test_copies(df) == copies.digest(pairs)
    for k in range(5):
        te, tr, val = detector.fold_rows(df, np.arange(n), k, 5, 0.2)
        assert not {7, 11} & (set(tr) | set(val))
        assert list(te) == list(plain[k][0]) and set(plain[k][1]) - {7, 11} == set(tr)
    assert 7 in detector.fold_rows(df, np.arange(n), 2, 5, 0.2)[0]
