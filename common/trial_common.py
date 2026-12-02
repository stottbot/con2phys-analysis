"""Shared helpers for the trial-based questions (Q11-Q15): segment spike-count matrices, cross-validation folds,
cross-validated decoding and its metrics, and unit-count matching across areas. Read-only on data.

Segments: pre = trial_start -> stim_start, stim_outcome = stim_start -> outcome, post = outcome -> trial_end.
Inter-trial intervals are never used.
Fold types: "blocked" = contiguous blocks in trial order (default, guards against slow drift leaking between train and test);
"random" = stratified random folds (sensitivity). Both are always computed.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEGS = {"pre": ("trial_start", "stim_start"), "stim_outcome": ("stim_start", "outcome"), "post": ("outcome", "trial_end")}


def seg_times(tr, seg):
    a, b = SEGS[seg]
    return tr[a].to_numpy(), tr[b].to_numpy()


def count_matrix(spikes, ids, t0, t1):
    """trials x units spike counts in [t0, t1)."""
    return np.column_stack([np.searchsorted(spikes[int(i)], t1) - np.searchsorted(spikes[int(i)], t0) for i in ids]).astype(float)


def segment_rates(m, ids, segs, window_s=None, min_len_s=0.05):
    """Dict seg -> (trials x units) rates in Hz on a COMMON set of trials, plus the boolean keep-mask over m.trials.
    window_s: if given, use only the first window_s seconds of each segment and keep only trials whose segment is at least that long.
    Trials whose any requested segment is shorter than min_len_s (or window_s) are dropped from ALL segments (same y for every segment)."""
    tr = m.trials
    keep = np.ones(len(tr), bool)
    bounds = {}
    for s in segs:
        t0, t1 = seg_times(tr, s)
        if window_s:
            keep &= (t1 - t0) >= window_s - 1e-9
            t1 = t0 + window_s
        else:
            keep &= (t1 - t0) >= min_len_s
        bounds[s] = (t0, t1)
    out = {}
    for s in segs:
        t0, t1 = bounds[s]
        c = count_matrix(m.spikes, ids, t0[keep], t1[keep])
        out[s] = c / (t1[keep] - t0[keep])[:, None]
    return out, keep


def make_folds(y, k, kind, rng):
    n = len(y)
    if kind == "blocked":
        e = np.linspace(0, n, k + 1).astype(int)
        return [np.arange(e[i], e[i + 1]) for i in range(k)]
    if kind != "random":
        raise ValueError(f"make_folds: cv kind must be 'blocked' or 'random', got {kind!r}")
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return [np.sort(np.array(f, dtype=int)) for f in folds]


def fit_predict_proba(Xtr, ytr, Xte, classes, C=1.0):
    """L2 logistic regression on standardised rates, balanced class weights. Returns n_test x len(classes) (NaN if a class is absent in training)."""
    if len(np.unique(ytr)) < len(classes):
        return np.full((Xte.shape[0], len(classes)), np.nan)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(sc.transform(Xtr), ytr)
    p = clf.predict_proba(sc.transform(Xte))
    out = np.full((Xte.shape[0], len(classes)), np.nan)
    for j, c in enumerate(clf.classes_):
        out[:, list(classes).index(c)] = p[:, j]
    return out


def oof_proba(X, y, folds, classes, C=1.0):
    P = np.full((len(y), len(classes)), np.nan)
    for te in folds:
        tr_idx = np.setdiff1d(np.arange(len(y)), te)
        P[te] = fit_predict_proba(X[tr_idx], y[tr_idx], X[te], classes, C)
    return P


def oof_centroid(X, y, folds, classes):
    """Second path: hand-written nearest-class-mean classifier on z-scored rates (no sklearn). Returns predicted labels (NaN-free where possible)."""
    pred = np.full(len(y), np.nan)
    for te in folds:
        tr_idx = np.setdiff1d(np.arange(len(y)), te)
        mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        cents = []
        for c in classes:
            sel = tr_idx[y[tr_idx] == c]
            if len(sel) == 0:
                cents = None
                break
            cents.append(Z[sel].mean(0))
        if cents is None:
            continue
        d = np.stack([((Z[te] - c) ** 2).sum(1) for c in cents], axis=1)
        pred[te] = np.asarray(classes)[np.argmin(d, axis=1)]
    return pred


def bal_acc(y, pred):
    ok = np.isfinite(pred)
    if ok.sum() == 0 or len(np.unique(y[ok])) < 2:
        return np.nan
    return float(balanced_accuracy_score(y[ok], pred[ok]))


def auc_manual(y_bin, score):
    """Mann-Whitney AUC by ranks (second path for sklearn roc_auc_score)."""
    r = rankdata(score)
    n1 = int(y_bin.sum())
    n0 = len(y_bin) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((r[y_bin == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mi_bits(y, pred):
    """Plug-in mutual information (bits) between labels and predictions."""
    ok = np.isfinite(pred)
    y, pred = y[ok], pred[ok]
    if len(y) == 0:
        return np.nan
    cy, cp = np.unique(y), np.unique(pred)
    J = np.array([[np.sum((y == a) & (pred == b)) for b in cp] for a in cy], float)
    J /= J.sum()
    py, pp = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = J * np.log2(J / (py * pp))
    return float(np.nansum(t))


def metrics(y, P, classes, rng, n_shuffle=20):
    """Pooled out-of-fold metrics: balanced accuracy, AUC (binary, or macro one-vs-rest), bias-corrected MI in bits
    (plug-in MI minus the mean plug-in MI after shuffling predictions against labels), and the manual-AUC discrepancy."""
    ok = np.isfinite(P).all(axis=1)
    if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
        return dict(bal_acc=np.nan, auc=np.nan, mi_bits=np.nan, mi_bits_signed=np.nan, auc_diff_manual=np.nan, n_scored=int(ok.sum()))
    yy, PP = y[ok], P[ok]
    pred = np.asarray(classes)[np.argmax(PP, axis=1)]
    ba = float(balanced_accuracy_score(yy, pred))
    if len(classes) == 2:
        yb = (yy == classes[1]).astype(int)
        auc = float(roc_auc_score(yb, PP[:, 1]))
        diff = abs(auc - auc_manual(yb, PP[:, 1]))
    else:
        auc = float(roc_auc_score(yy, PP / PP.sum(1, keepdims=True), multi_class="ovr", average="macro", labels=list(classes)))
        diff = np.nan
    raw = mi_bits(yy, pred)
    null = np.mean([mi_bits(yy, rng.permutation(pred)) for _ in range(n_shuffle)])
    # MI between labels and hard predictions is symmetric, so a decoder that is systematically WRONG (below chance) still earns positive bits.
    # mi_bits_signed carries the sign of (balanced accuracy - chance), so below-chance decoders show negative bits. mi_bits is unchanged.
    chance = 1.0 / len(classes)
    signed = (raw - float(null)) * (1.0 if ba >= chance else -1.0)
    return dict(bal_acc=ba, auc=auc, mi_bits=raw - float(null), mi_bits_signed=signed, auc_diff_manual=diff, n_scored=int(ok.sum()))


def match_units(m, k, rng):
    """{area: array of k unit ids} drawn at random without replacement (all units if the area has exactly k)."""
    out = {}
    for a in (1, 2, 3):
        ids = m.area_units(a)
        out[a] = ids if len(ids) == k else np.sort(rng.choice(ids, size=k, replace=False))
    return out
