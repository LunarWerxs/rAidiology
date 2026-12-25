"""Shared calibration and ensemble-uncertainty utilities for all rAidiology models.

Extracted from modalities/spine_mri/eval/grader.py so every model can expose:
- cross-fitted temperature scaling (binary/ordinal columns or multiclass logits)
- Expected Calibration Error (ECE)
- Youden's J operating threshold
- 5-fold ensemble uncertainty (mean, std, var, predictive entropy, BALD mutual info,
  95% spread interval, qualitative confidence tier, and abstention flag)

Run `python core/calibration.py --selftest` to verify.
"""
import argparse
import numpy as np


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _softmax(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _binary_entropy(p, eps=1e-12):
    p = np.clip(p, eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def _cat_entropy(p, axis=-1, eps=1e-12):
    p = np.clip(p, eps, 1.0)
    return -np.sum(p * np.log(p), axis=axis)


def apply_temperature(logits, T, mode="binary"):
    """Apply temperature scaling to binary/ordinal or multiclass logits."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(T, dtype=np.float64)
    if mode == "multiclass":
        t = float(np.squeeze(t))
        return _softmax(z / max(t, 1e-6), axis=-1)
    return _sigmoid(z / np.maximum(t, 1e-6))


def fit_temperature(z, y, mode="binary"):
    """Fit temperature(s) minimizing log loss on (logits, targets).

    - mode="binary": one temperature per output column on (N, C) logits and 0/1 targets.
      Matches grader.py's exact 121-point log-grid in [0.25, 4.0].
    - mode="multiclass": one scalar temperature on (N, C) logits and integer class targets (N,)
      or one-hot targets (N, C).
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y)
    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 121))
    if mode == "multiclass":
        idx = y.argmax(axis=-1) if y.ndim == 2 else y.astype(np.int64)
        best_t, best_loss = 1.0, np.inf
        for t in grid:
            p = np.clip(_softmax(z / t, axis=-1), 1e-12, 1.0)
            loss = -np.mean(np.log(p[np.arange(len(idx)), idx]))
            if loss < best_loss:
                best_loss, best_t = loss, float(t)
        return np.array(best_t, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
        y = y[:, None]
    y = y.astype(np.float64)
    T = np.ones(z.shape[1], dtype=np.float64)
    for j in range(z.shape[1]):
        losses = []
        for t in grid:
            p = np.clip(_sigmoid(z[:, j] / t), 1e-6, 1.0 - 1e-6)
            losses.append(-np.mean(y[:, j] * np.log(p) + (1.0 - y[:, j]) * np.log(1.0 - p)))
        T[j] = grid[int(np.argmin(losses))]
    return T


def youden(p, t):
    """Threshold maximising Youden's J (sensitivity + specificity - 1)."""
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    best, thr = -np.inf, 0.5
    for c in np.unique(p):
        y = p >= c
        if t.sum() == 0 or (1 - t).sum() == 0:
            break
        j = y[t == 1].mean() + (~y[t == 0]).mean() - 1.0
        if j > best + 1e-12:
            best, thr = j, float(c)
    return thr


def ece(p, t, bins=10):
    """Expected Calibration Error for binary probabilities p and 0/1 targets t."""
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    e, edges = 0.0, np.linspace(0.0, 1.0, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            e += m.mean() * abs(p[m].mean() - t[m].mean())
    return float(e)


def decode_ordinal(z, T):
    """Calibrated probabilities from logits: Pfirrmann grade and per-item probabilities.

    Matches grader.py:decode exactly for 11-column spine MRI disc logits
    (4 cumulative ordinal thresholds + 7 binary wear items).
    """
    p = apply_temperature(z, T, mode="binary")
    grade = 1 + (p[:, :4] > 0.5).sum(1)
    cls = np.c_[1 - p[:, 0], p[:, 0] - p[:, 1], p[:, 1] - p[:, 2], p[:, 2] - p[:, 3], p[:, 3]].clip(0, 1)
    denom = np.maximum(cls.sum(1, keepdims=True), 1e-12)
    return grade, p[:, 4:], cls / denom


def confidence_tier(entropy, max_std=0.0, high_ent=0.25, med_ent=0.50, high_std=0.10, med_std=0.20):
    """Map scalar entropy & fold spread into a plain qualitative confidence tier."""
    if entropy <= high_ent and max_std <= high_std:
        return "high"
    if entropy <= med_ent and max_std <= med_std:
        return "medium"
    return "low"


def ensemble_uncertainty(values, is_logits=True, mode="binary", T=None, abstain_entropy=0.55):
    """Compute ensemble uncertainty from fold predictions.

    Args:
        values: array of shape (K_folds, ...) holding fold logits or probabilities.
        is_logits: if True, convert logits to probabilities first (optionally dividing by T).
        mode: "binary" (independent sigmoid probabilities) or "multiclass" (softmax over last axis).
        T: optional temperature scalar/array applied when is_logits=True.
        abstain_entropy: scalar threshold above which abstain=True.

    Returns dict with keys: mean, std, var, entropy, bald, ci95, tier, abstain.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("ensemble_uncertainty expects at least (K_folds, ...) array")
    if is_logits:
        if T is not None:
            t = np.asarray(T, dtype=np.float64)
            arr = arr / np.maximum(t, 1e-6)
        probs = _softmax(arr, axis=-1) if mode == "multiclass" else _sigmoid(arr)
    else:
        probs = np.clip(arr, 1e-12, 1.0 - 1e-12) if mode == "binary" else np.clip(arr, 1e-12, 1.0)
        if mode == "multiclass":
            probs = probs / np.sum(probs, axis=-1, keepdims=True)

    mean = np.mean(probs, axis=0)
    var = np.var(probs, axis=0)
    std = np.sqrt(var)

    if mode == "multiclass":
        ent = _cat_entropy(mean, axis=-1)
        mean_fold_ent = np.mean(_cat_entropy(probs, axis=-1), axis=0)
        # Scalar summary for tier/abstain uses max entropy over normalized log(C)
        n_cls = probs.shape[-1]
        norm = max(np.log(max(n_cls, 2)), 1e-12)
        scalar_ent = float(np.mean(ent) / norm)
        scalar_std = float(np.max(std))
    else:
        ent = _binary_entropy(mean)
        mean_fold_ent = np.mean(_binary_entropy(probs), axis=0)
        scalar_ent = float(np.mean(ent))
        scalar_std = float(np.max(std))

    bald = np.maximum(ent - mean_fold_ent, 0.0)
    lo = np.clip(np.quantile(probs, 0.025, axis=0), 0.0, 1.0)
    hi = np.clip(np.quantile(probs, 0.975, axis=0), 0.0, 1.0)
    return {
        "mean": mean,
        "std": std,
        "var": var,
        "entropy": ent,
        "bald": bald,
        "ci95": [lo, hi],
        "tier": confidence_tier(scalar_ent, scalar_std),
        "abstain": bool(scalar_ent > abstain_entropy),
    }


def selftest():
    rng = np.random.default_rng(7)
    n = 400
    true_z = rng.normal(0, 1.5, size=(n, 3))
    true_p = _sigmoid(true_z)
    y = (rng.random((n, 3)) < true_p).astype(np.float64)
    # Overconfident logits (3x too sharp)
    bad_z = true_z * 3.0
    ece_before = np.mean([ece(_sigmoid(bad_z[:, j]), y[:, j]) for j in range(3)])
    T = fit_temperature(bad_z, y, mode="binary")
    cal_p = apply_temperature(bad_z, T, mode="binary")
    ece_after = np.mean([ece(cal_p[:, j], y[:, j]) for j in range(3)])
    assert ece_after < ece_before, f"expected ECE drop: {ece_before:.4f} -> {ece_after:.4f}"
    assert np.all((T > 1.5) & (T <= 4.01)), f"expected T > 1.5 for 3x sharp logits, got {T}"

    # Multiclass temperature scaling
    mc_z = rng.normal(0, 1.2, size=(n, 5))
    mc_p = _softmax(mc_z, axis=-1)
    mc_y = np.array([rng.choice(5, p=mc_p[i]) for i in range(n)])
    t_mc = fit_temperature(mc_z * 3.0, mc_y, mode="multiclass")
    assert 1.5 < float(t_mc) <= 4.01, f"unexpected multiclass T={t_mc}"

    # Ordinal decode check
    ord_z = rng.normal(0, 1.0, size=(20, 11))
    g, items, cls = decode_ordinal(ord_z, np.ones(11))
    assert g.shape == (20,) and items.shape == (20, 7) and cls.shape == (20, 5)
    assert np.allclose(cls.sum(1), 1.0, atol=1e-6)

    # Ensemble uncertainty (binary & multiclass)
    agree = np.array([[3.0, -3.0], [3.1, -2.9], [2.9, -3.1], [3.0, -3.0], [3.2, -3.2]])
    u_hi = ensemble_uncertainty(agree, is_logits=True, mode="binary")
    assert u_hi["tier"] == "high" and not u_hi["abstain"]
    assert u_hi["mean"].shape == (2,) and u_hi["bald"].shape == (2,)
    assert np.all(u_hi["ci95"][0] <= u_hi["mean"]) and np.all(u_hi["mean"] <= u_hi["ci95"][1])

    disagree = np.array([[4.0], [-4.0], [3.0], [-3.0], [0.0]])
    u_lo = ensemble_uncertainty(disagree, is_logits=True, mode="binary")
    assert u_lo["tier"] == "low" and u_lo["abstain"] and float(u_lo["bald"][0]) > 0.2

    mc_folds = rng.normal(0, 1.0, size=(5, 4))
    u_mc = ensemble_uncertainty(mc_folds, is_logits=True, mode="multiclass")
    assert u_mc["mean"].shape == (4,) and np.isclose(u_mc["mean"].sum(), 1.0, atol=1e-6)
    print(f"calibration selftest OK: binary ECE {ece_before:.4f} -> {ece_after:.4f} (T={np.round(T,2)}), mc T={float(t_mc):.2f}")


def main():
    ap = argparse.ArgumentParser(description="Shared calibration and ensemble uncertainty utilities.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("cmd", nargs="?", default="")
    args = ap.parse_args()
    if args.selftest or args.cmd == "selftest":
        selftest()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
