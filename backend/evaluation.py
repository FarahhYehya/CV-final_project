"""
evaluation.py  -  Member 3: performance evaluation and ROC curves.

Everything is written from scratch in NumPy (no sklearn). Importing this
module has no side effects; `run_evaluation.py` is the driver script.

Conventions
-----------
* Metric functions take SCORES where HIGHER = MORE LIKELY POSITIVE.
  The recognizer gives Euclidean DISTANCES (smaller = more similar), so the
  experiments use  score = -distance.
* In the JSON produced by `evaluate()` recognition thresholds are given back
  in DISTANCE units: a pair / probe is accepted (predicted positive) when
  distance <= threshold. Detection thresholds are in detector-score units:
  a window is a face when score >= threshold.

Library functions
-----------------
roc_curve(scores, is_positive)          -> fpr, tpr, thresholds  (tie-aware)
auc(x, y)                               -> trapezoid area
auc_mann_whitney(scores, is_positive)   -> P(score_pos > score_neg) + 0.5 P(=)
eer(fpr, tpr, thresholds)               -> equal error rate + its threshold
binary_metrics(scores, is_positive, t)  -> TP/FP/TN/FN, accuracy, precision, recall, F1
confusion_matrix(y_true, y_pred, labels)
per_class_prf(cm)  / macro_prf(cm)      -> precision, recall, F1
cmc_curve(class_distances, true_index)  -> rank-k identification accuracy
dir_far_curve(dk, correct, du)          -> open-set DIR vs FAR curve
downsample_curve(...)                   -> <= N points for JSON / plots
resolve_dataset_path(stored, root)      -> local path of a dataset photo

Experiments (each returns a JSON-ready dict, plus raw arrays for plotting)
-----------
identification_analysis, verification_analysis, rejection_analysis,
open_set_analysis, per_k_analysis, detection_analysis, evaluate
"""

import os
import datetime
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(ROOT, "output", "pca", "recognition_results.npz")
DEFAULT_FACES = os.path.join(ROOT, "output", "faces_dataset.npz")
DEFAULT_DATASET = os.path.join(ROOT, "Georgia dataset")

MAX_POINTS = 400            # every curve in the JSON is downsampled to <= this
HIST_BINS = 40              # genuine / impostor histogram bins
JSON_DECIMALS = 6           # floats in curves are rounded to keep the JSON small

REJECT_RATES = (0.1, 0.25, 0.5)        # reject-option operating points
N_KNOWN = 40                           # open set: s01-s40 enrolled, rest unknown
REFERENCE_DISTANCE = 45.0              # open set: the README's example threshold
FAR_TARGETS = (0.01, 0.05, 0.1)        # open set: best DIR with FAR <= target

DETECTOR_THRESHOLD = 0.5    # detector.py's own min_score
NO_WINDOW_SCORE = -1.0      # score of an image where no window could be searched
BG_MARGIN = 0.3             # face box enlarged by 30 % to exclude hair / ears
BG_MIN_SIDE = 96            # px; thinner background strips are not used
DETECTION_SEED = 0
# Detector-score thresholds start at +inf ("accept nothing"); in the JSON that
# point is stored as the largest finite score plus this, so it stays finite.
SCORE_INF_OFFSET = 1e-3

DEFAULT_KS = (10, 25, 50, 100, 252, 499)
FIGURE_NAMES = ("roc_verification", "roc_open_set", "roc_per_k", "cmc",
                "confusion_matrix", "score_distributions", "accuracy_vs_rejection",
                "roc_detection", "det_curve")
DETECTION_FIGURES = ("roc_detection", "det_curve")


# ===========================================================================
# 1. Core metric functions
# ===========================================================================
def _as_binary(scores, is_positive):
    """Validate and flatten a (scores, labels) pair.

    Returns s (n,) float64 and y (n,) bool. Raises ValueError on a length
    mismatch or NaN scores (NaN would silently break the sort in roc_curve).
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(is_positive).ravel().astype(bool)
    if s.shape != y.shape:
        raise ValueError("scores and is_positive must have the same length")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    return s, y


def roc_curve(scores, is_positive, drop_intermediate=False):
    """ROC curve of a scoring classifier, rule "positive if score >= t".

    Every distinct score value is one threshold, swept from +inf down.

    1. sort the scores DESCENDING (stable, so the input order does not matter);
    2. running sums of positives / negatives are the TP / FP counts when the
       threshold sits at that score;
    3. TIES: equal scores are accepted or rejected together, so only the LAST
       index of every run of equal scores is kept -> a tie of a positive and a
       negative gives a diagonal segment, not an arbitrary staircase;
    4. prepend (0, 0) for t = +inf (nothing accepted);
    5. TPR = TP / P, FPR = FP / N.

    Args:
        scores: (n,) higher = more positive.
        is_positive: (n,) truth, anything castable to bool.
        drop_intermediate: drop points inside straight horizontal / vertical
            runs (same curve, fewer points; like sklearn's default).
    Returns:
        fpr, tpr, thresholds: (m,) each; thresholds[0] = +inf, then decreasing.
    """
    s, y = _as_binary(scores, is_positive)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need at least one positive and one negative sample")

    order = np.argsort(-s, kind="mergesort")                 # 1. descending, stable
    s, y = s[order], y[order]
    last_of_tie = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]   # 3. ties
    tps = np.cumsum(y)[last_of_tie].astype(np.float64)       # 2. cumulative TP
    fps = (last_of_tie + 1) - tps                            #    FP = accepted - TP
    thr = s[last_of_tie]

    if drop_intermediate and len(tps) > 2:
        # a point is redundant when both neighbouring slopes are equal
        keep = np.r_[True, np.logical_or(np.diff(fps, 2) != 0,
                                         np.diff(tps, 2) != 0), True]
        tps, fps, thr = tps[keep], fps[keep], thr[keep]

    tps = np.r_[0.0, tps]                                    # 4. (0, 0) at t = +inf
    fps = np.r_[0.0, fps]
    thr = np.r_[np.inf, thr]
    return fps / n_neg, tps / n_pos, thr                     # 5.


def auc(x, y):
    """Area under a curve by the trapezoid rule.

    Args:
        x, y: (m,) curve points; x must be monotonic (either direction).
    Returns:
        float, the (non-negative) area.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dx = np.diff(x)
    if np.any(dx < 0) and np.any(dx > 0):
        raise ValueError("x must be monotonic")
    area = float(np.sum(dx * (y[1:] + y[:-1]) / 2.0))
    return abs(area)


def auc_mann_whitney(scores, is_positive):
    """AUC as P(random positive scores higher than random negative), ties = 1/2.

    Computed as Mann-Whitney U / (P * N) from mid-ranks in O(n log n); an
    independent check of the trapezoid AUC of roc_curve() (they are equal).

    Args:
        scores: (n,) higher = more positive.  is_positive: (n,) truth.
    Returns:
        float in [0, 1].
    """
    s, y = _as_binary(scores, is_positive)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    # every run of equal scores gets the mean of the 1-based ranks it spans
    starts = np.r_[0, np.where(np.diff(sorted_s) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(sorted_s)]
    ranks = np.empty(len(s))
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    u = ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def eer(fpr, tpr, thresholds=None):
    """Equal error rate: where FPR (false accept) = FNR = 1 - TPR (false reject).

    The ROC is piecewise linear, so the crossing is found by linear
    interpolation on the segment where FNR - FPR changes sign; the threshold
    is interpolated the same way.

    Args:
        fpr, tpr: (m,) ROC from roc_curve (starts at (0, 0), ends at (1, 1)).
        thresholds: optional (m,) matching thresholds (thresholds[0] may be inf).
    Returns:
        (eer, threshold): threshold in the units of `thresholds`, or None.
    """
    fpr = np.asarray(fpr, dtype=np.float64)
    diff = (1.0 - np.asarray(tpr, dtype=np.float64)) - fpr  # +1 at (0,0) ... -1 at (1,1)
    crossed = diff <= 0
    if not crossed.any():
        raise ValueError("FNR never reaches FPR: not a complete ROC curve")
    i = int(np.argmax(crossed))                              # first point with FNR <= FPR
    a = 1.0 if i == 0 else diff[i - 1] / (diff[i - 1] - diff[i])   # fraction of segment
    e = fpr[0] if i == 0 else fpr[i - 1] + a * (fpr[i] - fpr[i - 1])
    if thresholds is None:
        return float(e), None
    thr = np.asarray(thresholds, dtype=np.float64)
    # +inf cannot be interpolated: fall back to the first finite threshold
    if i == 0 or not np.isfinite(thr[i - 1]):
        return float(e), float(thr[i])
    return float(e), float(thr[i - 1] + a * (thr[i] - thr[i - 1]))


def binary_metrics(scores, is_positive, threshold):
    """Confusion counts and rates for the rule  positive <=> score >= threshold.

    Returns:
        dict tp, fp, tn, fn, accuracy, precision, recall, f1, tpr, fpr
        (any 0 / 0 rate is reported as 0).
    """
    s, y = _as_binary(scores, is_positive)
    pred = s >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                accuracy=(tp + tn) / len(s), precision=prec, recall=rec, f1=f1,
                tpr=rec, fpr=fp / (fp + tn) if fp + tn else 0.0)


def confusion_matrix(y_true, y_pred, labels=None):
    """Multi-class confusion matrix, rows = TRUE class, columns = PREDICTED.

    Args:
        y_true, y_pred: (n,) integer labels.
        labels: (C,) label order; default = sorted union of both. Samples
            whose true or predicted label is not in `labels` are ignored.
    Returns:
        cm: (C, C) int64, cm[i, j] = samples of labels[i] predicted as labels[j].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(np.r_[y_true, y_pred]) if labels is None else np.asarray(labels)
    index = {int(lab): i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if int(t) in index and int(p) in index:
            cm[index[int(t)], index[int(p)]] += 1
    return cm


def per_class_prf(cm):
    """Per-class precision, recall, F1 from a confusion matrix (rows = true).

    0 / 0 (a class never predicted / never present) counts as 0, like
    sklearn's zero_division=0.

    Args:
        cm: (C, C) counts.
    Returns:
        precision, recall, f1: (C,) float64 each.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    pred_pos, true_pos = cm.sum(axis=0), cm.sum(axis=1)
    prec = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    rec = np.divide(tp, true_pos, out=np.zeros_like(tp), where=true_pos > 0)
    s = prec + rec
    f1 = np.divide(2 * prec * rec, s, out=np.zeros_like(tp), where=s > 0)
    return prec, rec, f1


def macro_prf(cm):
    """Unweighted mean over classes of precision, recall and F1 -> 3 floats."""
    p, r, f = per_class_prf(cm)
    return float(p.mean()), float(r.mean()), float(f.mean())


def cmc_curve(class_distances, true_index, max_rank=None):
    """Cumulative Match Characteristic.

    rank of a probe = 1 + classes strictly closer than the true class
    + classes at EXACTLY the same distance with a smaller index. The tie rule
    is the one np.argmin uses, so CMC(1) always equals the rank-1 accuracy of
    the argmin prediction.

    Args:
        class_distances: (n, C) distance of every probe to every class.
        true_index: (n,) column of the true class of every probe.
        max_rank: number of ranks R to report (default C).
    Returns:
        ranks (R,) 1..R, accuracy (R,) CMC(r), probe_rank (n,).
    """
    dist = np.asarray(class_distances, dtype=np.float64)
    ti = np.asarray(true_index, dtype=np.int64)
    d_true = dist[np.arange(len(ti)), ti][:, None]
    tie_before = (dist == d_true) & (np.arange(dist.shape[1])[None, :] < ti[:, None])
    probe_rank = 1 + np.sum(dist < d_true, axis=1) + np.sum(tie_before, axis=1)
    n_ranks = dist.shape[1] if max_rank is None else int(max_rank)
    ranks = np.arange(1, n_ranks + 1)
    acc = np.array([np.mean(probe_rank <= r) for r in ranks])
    return ranks, acc, probe_rank


def dir_far_curve(known_dist, known_correct, unknown_dist):
    """Open-set ROC (ISO/IEC 19795-1 style), rule "accept if distance <= t".

    DIR(t) = known probes accepted AND correctly identified / known probes
    FAR(t) = unknown probes accepted / unknown probes   (false positive
             identification rate)
    One point per distinct distance, plus (0, 0) at t = 0 ("accept nothing").

    Args:
        known_dist: (n_k,) nearest-neighbour distance of the known probes.
        known_correct: (n_k,) bool, nearest neighbour has the right identity.
        unknown_dist: (n_u,) nearest-neighbour distance of the unknown probes.
    Returns:
        far, dir, thresholds: (m,) each, thresholds increasing (distances).
    """
    dk = np.asarray(known_dist, dtype=np.float64)
    du = np.asarray(unknown_dist, dtype=np.float64)
    ok = np.asarray(known_correct, dtype=bool)
    t = np.unique(np.r_[dk, du])
    # searchsorted(side="right") on sorted distances = count of distances <= t
    dir_ = np.searchsorted(np.sort(dk[ok]), t, side="right") / len(dk)
    far = np.searchsorted(np.sort(du), t, side="right") / len(du)
    return np.r_[0.0, far], np.r_[0.0, dir_], np.r_[0.0, t]


def downsample_curve(x, y, *others, max_points=MAX_POINTS):
    """Keep at most max_points points of a curve, evenly spaced along its arc.

    Arc length is measured in (x, y) normalised to [0, 1] so steep and flat
    parts both keep their shape. The first and last points are always kept.

    Args:
        x, y: (n,) the curve.  *others: (n,) arrays sampled at the same indices.
    Returns:
        tuple (x, y, *others), each (<= max_points,).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    idx = np.arange(n) if n <= max_points else _arc_length_indices(x, y, max_points)
    return tuple([x[idx], y[idx]] + [np.asarray(o)[idx] for o in others])


def _arc_length_indices(x, y, max_points):
    """Indices of <= max_points points evenly spread along the curve's arc."""
    n = len(x)
    xs = (x - x.min()) / (np.ptp(x) or 1.0)
    ys = (y - y.min()) / (np.ptp(y) or 1.0)
    seg = np.hypot(np.diff(xs), np.diff(ys))
    # a tiny per-index slope keeps arc strictly increasing on repeated points
    arc = np.r_[0.0, np.cumsum(seg)] + np.arange(n) * 1e-9 * (seg.sum() or 1.0)
    m = max_points
    while True:
        # several targets can map to the same index; unique() then leaves fewer
        # than m, and forcing in the end points can leave more than max_points
        idx = np.unique(np.searchsorted(arc, np.linspace(0, arc[-1], m)))
        idx = np.unique(np.r_[0, np.clip(idx, 0, n - 1), n - 1])
        if len(idx) <= max_points or m <= 2:
            return idx
        m -= len(idx) - max_points


def histogram(values, bins):
    """np.histogram as a JSON dict: bins (len B+1 edges), counts (len B)."""
    counts, edges = np.histogram(np.asarray(values, dtype=np.float64), bins=bins)
    return dict(bins=_fl(edges), counts=[int(c) for c in counts])


# ---------------------------------------------------------------- JSON helpers
def _fl(a, nd=JSON_DECIMALS):
    """numpy array -> list of plain floats (rounded)."""
    return [round(float(v), nd) for v in np.asarray(a, dtype=np.float64).ravel()]


def _dist_thresholds(score_thr):
    """Score thresholds (score = -distance, first = +inf) -> distance thresholds.

    The +inf point ("accept nothing") becomes distance 0, which accepts
    nothing because every distance is > 0.
    """
    t = -np.asarray(score_thr, dtype=np.float64)
    t[~np.isfinite(t)] = 0.0
    return t


def _score_thresholds(score_thr):
    """Detector-score thresholds; the +inf point becomes max finite + offset."""
    t = np.asarray(score_thr, dtype=np.float64).copy()
    fin = np.isfinite(t)
    t[~fin] = (t[fin].max() if fin.any() else 0.0) + SCORE_INF_OFFSET
    return t


def roc_json(fpr, tpr, thr=None, max_points=MAX_POINTS):
    """Downsampled ROC as a JSON dict {fpr, tpr[, thresholds]}."""
    if thr is None:
        f, t = downsample_curve(fpr, tpr, max_points=max_points)
        return dict(fpr=_fl(f), tpr=_fl(t))
    f, t, th = downsample_curve(fpr, tpr, thr, max_points=max_points)
    return dict(fpr=_fl(f), tpr=_fl(t), thresholds=_fl(th))


# ===========================================================================
# 2. Experiments
# ===========================================================================
_IDENT_DESC = (
    "Closed-set identification: each of the test faces is given the "
    "label of the person whose closest training face is nearest in "
    "eigenface space. confusion_matrix[i][j] = test faces of person "
    "classes[i] predicted as classes[j] (labels are 0-based, "
    "class_names gives sXX). Macro precision / recall / F1 are "
    "unweighted means over the persons (0/0 counted as 0).")


def identification_analysis(class_distances, test_labels, classes):
    """Closed-set identification: the nearest class is the prediction.

    Args:
        class_distances: (n_test, C) distance to the closest training face of
            every class.  test_labels: (n_test,).  classes: (C,) column labels.
    Returns:
        (json dict, raw dict with pred, correct, cmc_ranks, cmc, cm, probe_rank).
    """
    dist = np.asarray(class_distances, dtype=np.float64)
    classes = np.asarray(classes)
    y_true = np.asarray(test_labels)
    column = {int(c): i for i, c in enumerate(classes)}
    true_index = np.array([column[int(lab)] for lab in y_true])
    pred = classes[dist.argmin(axis=1)]
    correct = pred == y_true
    ranks, cmc, probe_rank = cmc_curve(dist, true_index)
    cm = confusion_matrix(y_true, pred, classes)
    mp, mr, mf = macro_prf(cm)
    # per-person accuracy is the per-class recall (0 if a person has no test face)
    recall = per_class_prf(cm)[1]
    out = dict(
        rank1_accuracy=float(correct.mean()), n_correct=int(correct.sum()),
        cmc=dict(ranks=[int(r) for r in ranks], accuracy=_fl(cmc)),
        rank5_accuracy=float(cmc[min(4, len(cmc) - 1)]),
        per_class_accuracy={str(int(c)): float(r) for c, r in zip(classes, recall)},
        class_names=["s%02d" % (int(c) + 1) for c in classes],
        macro_precision=mp, macro_recall=mr, macro_f1=mf,
        confusion_matrix=cm.tolist(),
        description=_IDENT_DESC)
    raw = dict(pred=pred, correct=correct, cmc_ranks=ranks, cmc=cmc, cm=cm,
               probe_rank=probe_rank)
    return out, raw


_VERIF_DESC = (
    "One-vs-all verification ROC. For every test face and every "
    "enrolled person, the claim 'this face is person c' is accepted "
    "when the distance to the closest training face of c is <= "
    "threshold. Genuine pairs = true person (n_genuine), impostor "
    "pairs = all other persons (n_impostor). Thresholds and histogram "
    "bins are Euclidean DISTANCES in eigenface space (positive = "
    "distance <= threshold); score used for the ROC = -distance.")


def verification_analysis(class_distances, test_labels, classes, n_bins=HIST_BINS):
    """One-vs-all verification ("is this face person c?").

    genuine  = distance to the TRUE person     (n_test scores)
    impostor = distance to each OTHER person   (n_test * (C - 1) scores)
    ROC over score = -distance, i.e. accept when distance <= threshold.

    Args:
        class_distances: (n_test, C).  test_labels: (n_test,).  classes: (C,).
        n_bins: histogram bins of the two distance distributions.
    Returns:
        (json dict, raw dict with fpr, tpr, thr_dist, dist, y, eer, edges ...).
    """
    classes = np.asarray(classes)
    is_genuine = np.asarray(test_labels)[:, None] == classes[None, :]
    dist = np.asarray(class_distances, dtype=np.float64).ravel()
    y = is_genuine.ravel()
    fpr, tpr, thr = roc_curve(-dist, y)
    e, t_score = eer(fpr, tpr, thr)
    t_dist = -t_score
    edges = np.linspace(dist.min(), dist.max(), n_bins + 1)
    out = dict(
        roc=roc_json(fpr, tpr, _dist_thresholds(thr)),
        auc=auc(fpr, tpr), auc_mann_whitney=auc_mann_whitney(-dist, y),
        eer=e, eer_threshold=float(t_dist),
        n_genuine=int(y.sum()), n_impostor=int((~y).sum()),
        genuine_hist=histogram(dist[y], edges),
        impostor_hist=histogram(dist[~y], edges),
        at_eer_threshold=binary_metrics(-dist, y, -t_dist),
        genuine_mean_distance=float(dist[y].mean()),
        impostor_mean_distance=float(dist[~y].mean()),
        description=_VERIF_DESC)
    raw = dict(fpr=fpr, tpr=tpr, thr_dist=_dist_thresholds(thr), dist=dist, y=y,
               eer=e, eer_threshold=t_dist, edges=edges)
    return out, raw


_REJ_DESC = (
    "Closed-set reject option: the nearest-neighbour answer is "
    "accepted when its distance <= threshold (DISTANCE units). ROC "
    "positives = correctly identified test faces, negatives = wrongly "
    "identified ones. rejection_rate[i] / accuracy_accepted[i]: "
    "fraction of test faces rejected and rank-1 accuracy of the "
    "accepted ones when the rejection_distance_threshold[i] is used.")


def accuracy_vs_rejection(nn_dist, correct):
    """Accuracy of the accepted faces when the largest distances are rejected.

    Args:
        nn_dist: (n,) nearest-neighbour distances.  correct: (n,) bool.
    Returns:
        rejection_rate, accuracy_accepted, distance_threshold: (n,) each,
        ordered from "reject nothing" (rate 0) to "accept only the closest".
    """
    order = np.argsort(nn_dist, kind="mergesort")
    n = len(order)
    n_accepted = np.arange(1, n + 1)               # accept the n_accepted closest
    acc = np.cumsum(correct[order]) / n_accepted
    rej = 1.0 - n_accepted / n
    return rej[::-1], acc[::-1], nn_dist[order][::-1]


def rejection_analysis(nn_dist, correct):
    """Reject option of the closed-set classifier.

    The nearest-neighbour decision is accepted only if its distance <= t;
    positive = correct prediction, negative = wrong prediction. Also reports
    the accuracy of the accepted faces vs the fraction rejected.

    Args:
        nn_dist: (n,) nearest-neighbour distances.  correct: (n,) bool.
    Returns:
        (json dict, raw dict with fpr, tpr, rej, acc).
    """
    d = np.asarray(nn_dist, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    fpr, tpr, thr = roc_curve(-d, c)
    rej, acc, thr_rej = accuracy_vs_rejection(d, c)
    # this curve is already monotonic in rejection rate: even index steps suffice
    n = len(d)
    idx = (np.unique(np.round(np.linspace(0, n - 1, MAX_POINTS)).astype(int))
           if n > MAX_POINTS else np.arange(n))
    ops = {}
    for rate in REJECT_RATES:
        j = int(np.argmin(np.abs(rej - rate)))
        ops["reject_%d%%" % int(rate * 100)] = dict(
            rejection_rate=float(rej[j]), accuracy_accepted=float(acc[j]),
            distance_threshold=float(thr_rej[j]))
    out = dict(
        roc=roc_json(fpr, tpr, _dist_thresholds(thr)),
        auc=auc(fpr, tpr),
        rejection_rate=_fl(rej[idx]), accuracy_accepted=_fl(acc[idx]),
        rejection_distance_threshold=_fl(thr_rej[idx]),
        operating_points=ops,
        n_correct=int(c.sum()), n_wrong=int((~c).sum()),
        description=_REJ_DESC)
    raw = dict(fpr=fpr, tpr=tpr, rej=rej, acc=acc)
    return out, raw


# ------------------------------------------------------------------- open set
_OPEN_DESC = (
    "True open-set (watch-list) test: the eigenface recognizer is "
    "re-trained with the same k on the training faces of persons "
    "s01-s%02d only. Known probes = their test faces; unknown probes = "
    "all faces of s%02d-s%02d (never seen in training). A probe is "
    "accepted when its nearest-neighbour DISTANCE <= threshold. "
    "roc.tpr = detection-and-identification rate (accepted AND correct "
    "identity, over known probes), roc.fpr = false accept rate "
    "(accepted unknown probes); auc = area under this DIR-vs-FAR curve "
    "(at most dir_max, the rank-1 accuracy on the known persons). "
    "known_unknown_roc ignores identity: positive = known person.")


def open_set_split(labels, train_idx, test_idx, n_known=N_KNOWN):
    """Watch-list split: the first n_known persons are enrolled.

    Args:
        labels: (N,) label of every face.  train_idx, test_idx: closed-set split.
    Returns:
        dict known (persons), classes (all persons), train (enrolled training
        faces), known_probes (their test faces), unknown_probes (every
        train + test face of the other persons) - index arrays into labels.
    """
    classes = np.unique(labels)
    known = classes[:n_known]
    tr, te = np.asarray(train_idx), np.asarray(test_idx)
    all_used = np.sort(np.r_[tr, te])
    return dict(known=known, classes=classes,
                train=tr[np.isin(labels[tr], known)],
                known_probes=te[np.isin(labels[te], known)],
                unknown_probes=all_used[~np.isin(labels[all_used], known)])


def _open_set_point(t, dk, ok, du):
    """DIR / FAR / known-accept rate at one distance threshold t."""
    return dict(distance_threshold=float(t),
                dir=float(np.mean(ok & (dk <= t))),
                far=float(np.mean(du <= t)),
                known_accept_rate=float(np.mean(dk <= t)))


def _open_set_operating_points(far, thresholds, dk, ok, du, ref_threshold, eer_dist):
    """Reference / EER / best-DIR-at-FAR-target operating points."""
    ops = {"reference_threshold": _open_set_point(ref_threshold, dk, ok, du),
           "eer_threshold": _open_set_point(eer_dist, dk, ok, du)}
    for target in FAR_TARGETS:
        # far is non-decreasing in t: the largest t with FAR <= target has max DIR
        j = int(np.searchsorted(far, target, side="right") - 1)
        ops["far<=%g" % target] = _open_set_point(thresholds[j], dk, ok, du)
    return ops


def open_set_analysis(faces, labels, train_idx, test_idx, k, n_known=N_KNOWN,
                      ref_threshold=REFERENCE_DISTANCE):
    """True open-set (watch-list) experiment.

    The recognizer is re-trained, with the same k, on the training faces of
    the first n_known persons only (see open_set_split). A probe is accepted
    when its nearest-neighbour distance <= t; DIR vs FAR (dir_far_curve) is
    the open-set ROC, whose maximum is the rank-1 accuracy on the known
    persons, not 1. A second ROC (known vs unknown) ignores identity.

    Args:
        faces: (N, ...) face crops.  labels: (N,).  train_idx, test_idx: split.
        k: number of eigenfaces.  ref_threshold: distance of a reported point.
    Returns:
        (json dict, raw dict with far, dir, fpr_ku, tpr_ku, dk, du, ok, ops).
    """
    from pca_recognizer import EigenfaceRecognizer
    sp = open_set_split(labels, train_idx, test_idx, n_known)
    rec = EigenfaceRecognizer(n_components=int(k)).fit(faces[sp["train"]],
                                                       labels[sp["train"]])
    pk, dk = rec.predict(faces[sp["known_probes"]])
    _, du = rec.predict(faces[sp["unknown_probes"]])
    ok = pk == labels[sp["known_probes"]]
    far, dir_, t_all = dir_far_curve(dk, ok, du)

    y_known = np.r_[np.ones(len(dk), bool), np.zeros(len(du), bool)]
    fpr_ku, tpr_ku, thr_ku = roc_curve(-np.r_[dk, du], y_known)
    e_ku, t_ku = eer(fpr_ku, tpr_ku, thr_ku)
    ops = _open_set_operating_points(far, t_all, dk, ok, du, ref_threshold, -t_ku)

    n_known_p, n_all = len(sp["known"]), len(sp["classes"])
    f, t, th = downsample_curve(far, dir_, t_all)
    out = dict(
        roc=dict(fpr=_fl(f), tpr=_fl(t), thresholds=_fl(th)),
        auc=auc(far, dir_), dir_max=float(ok.mean()),
        known_unknown_roc=roc_json(fpr_ku, tpr_ku, _dist_thresholds(thr_ku)),
        known_unknown_auc=auc(fpr_ku, tpr_ku), known_unknown_eer=e_ku,
        known_unknown_eer_threshold=float(-t_ku),
        operating_points=ops,
        n_known_persons=int(n_known_p), n_unknown_persons=int(n_all - n_known_p),
        n_known_probes=int(len(dk)), n_unknown_probes=int(len(du)),
        n_train=int(len(sp["train"])), k=int(rec.k_),
        known_rank1_accuracy=float(ok.mean()),
        description=_OPEN_DESC % (n_known_p, n_known_p + 1, n_all))
    raw = dict(far=far, dir=dir_, fpr_ku=fpr_ku, tpr_ku=tpr_ku, dk=dk, du=du, ok=ok,
               ops=ops)
    return out, raw


def per_k_analysis(faces, labels, train_idx, test_idx, ks):
    """Verification AUC / EER and rank-1 accuracy for several k.

    One fit on the training split, then set_k(k) for each k (the projection
    is shared, only the number of components used changes).

    Args:
        faces: (N, ...).  labels: (N,).  train_idx, test_idx.  ks: list of k.
    Returns:
        (list of json dicts, list of raw dicts with k, fpr, tpr, auc, eer).
    """
    from pca_recognizer import EigenfaceRecognizer
    tr, te = np.asarray(train_idx), np.asarray(test_idx)
    rec = EigenfaceRecognizer(n_components=int(ks[0])).fit(faces[tr], labels[tr])
    out, raw = [], []
    for k in ks:
        rec.set_k(int(k))
        dist = rec.class_distances(faces[te])
        y = labels[te][:, None] == rec.classes_[None, :]
        fpr, tpr, thr = roc_curve(-dist.ravel(), y.ravel())
        e, _ = eer(fpr, tpr, thr)
        a = auc(fpr, tpr)
        r1 = float(np.mean(rec.classes_[dist.argmin(1)] == labels[te]))
        out.append(dict(k=int(rec.k_), auc=a, eer=e, rank1_accuracy=r1,
                        roc=roc_json(fpr, tpr)))
        raw.append(dict(k=int(rec.k_), fpr=fpr, tpr=tpr, auc=a, eer=e))
    return out, raw


# ------------------------------------------------------------------- detection
def resolve_dataset_path(stored_path, dataset_root=DEFAULT_DATASET):
    """Local path of a dataset photo whose stored path came from another machine.

    faces_dataset.npz keeps the absolute paths of the machine that built it
    (e.g. D:\\Kolya\\...\\Georgia dataset\\s01\\01.jpg). Only the last two
    parts, person folder and file name (sXX/NN.jpg), are kept and joined to
    the local dataset root. Works for both '\\' and '/' separators.

    Args:
        stored_path: path as stored in the npz.  dataset_root: local folder.
    Returns:
        str, existing local path.
    Raises:
        FileNotFoundError if the rebuilt path does not exist.
    """
    parts = str(stored_path).replace("\\", "/").split("/")
    local = os.path.join(dataset_root, parts[-2], parts[-1])
    if not os.path.isfile(local):
        raise FileNotFoundError("dataset photo not found: %s (stored as %s); is the "
                                "dataset in %s?" % (local, stored_path, dataset_root))
    return local


def background_crop(shape, box, rng, margin=BG_MARGIN, min_side=BG_MIN_SIDE):
    """A face-free rectangle of the photo, used as a detection negative.

    One of the 4 strips (left, right, above, below) outside the face box
    enlarged by `margin` on every side; strips whose shorter side is
    < min_side are not used, one of the rest is picked with `rng`.

    Args:
        shape: image shape (H, W[, 3]).  box: face box (x, y, w, h).
        rng: np.random.Generator.
    Returns:
        (x0, y0, x1, y1) or None if no strip is large enough.
    """
    H, W = shape[:2]
    x, y, w, h = box
    ex0 = max(0, int(x - margin * w))
    ex1 = min(W, int(np.ceil(x + w + margin * w)))
    ey0 = max(0, int(y - margin * h))
    ey1 = min(H, int(np.ceil(y + h + margin * h)))
    strips = [(0, 0, ex0, H), (ex1, 0, W, H), (0, 0, W, ey0), (0, ey1, W, H)]
    ok = [s for s in strips if min(s[2] - s[0], s[3] - s[1]) >= min_side]
    if not ok:
        return None
    return ok[int(rng.integers(len(ok)))]


def _image_score(img, det, detector_module):
    """(best-window score or NO_WINDOW_SCORE, detector's found flag) of one image."""
    r = detector_module.process_image(img, det)
    s = r["info"]["score"]
    return (NO_WINDOW_SCORE if s is None else float(s)), bool(r["found"])


def detection_scores(paths, boxes, dataset_root, step=1, seed=DETECTION_SEED,
                     verbose=True):
    """Run the real detector (detector.process_image, unchanged) on
      positives: the dataset photos (one face each)
      negatives: one face-free background strip of each photo.

    The score is the detector's best window score, so a negative's score is
    "how face-like is the most face-like window of a face-free image".

    Args:
        paths: (N,) stored photo paths.  boxes: (N, 4) face boxes (x, y, w, h).
        dataset_root: local dataset folder.  step: use every step-th photo.
    Returns:
        dict pos, pos_found, neg, neg_found, neg_rect (M, 5: photo, x0, y0,
        x1, y1), step, seed.
    """
    import detector as Dt
    det = Dt.FaceDetector()
    rng = np.random.default_rng(seed)
    pos, pos_found, neg, neg_found, neg_rect = [], [], [], [], []
    selected = np.arange(0, len(paths), step)
    for n, i in enumerate(selected):
        img = Dt.load_image(resolve_dataset_path(paths[i], dataset_root))
        s, found = _image_score(img, det, Dt)
        pos.append(s)
        pos_found.append(found)
        rect = background_crop(img.shape, boxes[i], rng)
        if rect is not None:
            x0, y0, x1, y1 = rect
            s, found = _image_score(img[y0:y1, x0:x1], det, Dt)
            neg.append(s)
            neg_found.append(found)
            neg_rect.append((int(i),) + tuple(int(v) for v in rect))
        if verbose and (n + 1) % 100 == 0:
            print("  detection: %d / %d photos" % (n + 1, len(selected)), flush=True)
    return dict(pos=np.array(pos), pos_found=np.array(pos_found),
                neg=np.array(neg), neg_found=np.array(neg_found),
                neg_rect=np.array(neg_rect, dtype=np.int64).reshape(-1, 5),
                step=step, seed=seed)


_DET_DESC = (
    "Image-level detection ROC of the unchanged detector "
    "(detector.process_image). Positives = Georgia Tech photos (one "
    "face each); negatives = one face-free strip per photo (left / "
    "right / above / below the detected face box enlarged by 30%%, "
    "shorter side >= 96 px, chosen at random with seed %d). Score = the "
    "detector's best-window score (edge NCC + 0.2 skin + 0.2 brightness "
    "NCC); thresholds are in detector-score units (face if score >= "
    "threshold), -1 = no candidate window. The detector itself uses "
    "0.5: detection_rate_at_0_5 / false_positive_rate_at_0_5 are the "
    "fractions of photos / strips where it reports a face. Positives "
    "are counted as detections without re-checking the box (the boxes "
    "were verified by eye, 750/750, see README).")


def detection_analysis(det_scores, min_score=DETECTOR_THRESHOLD):
    """Image-level detection ROC from detection_scores() output.

    Args:
        det_scores: dict from detection_scores (or its cached npz).
        min_score: the detector's own threshold, marked as an operating point.
    Returns:
        (json dict, raw dict with fpr, tpr, pos, neg, eer, eer_threshold).
    """
    pos, neg = det_scores["pos"], det_scores["neg"]
    s = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    fpr, tpr, thr = roc_curve(s, y)
    e, t = eer(fpr, tpr, thr)
    out = dict(
        roc=roc_json(fpr, tpr, _score_thresholds(thr)),
        auc=auc(fpr, tpr), eer=e, eer_threshold=float(t),
        detection_rate_at_0_5=float(np.mean(det_scores["pos_found"])),
        false_positive_rate_at_0_5=float(np.mean(det_scores["neg_found"])),
        detection_rate_score_ge_0_5=float(np.mean(pos >= min_score)),
        false_positive_rate_score_ge_0_5=float(np.mean(neg >= min_score)),
        n_positive=int(len(pos)), n_negative=int(len(neg)),
        positive_mean_score=float(pos.mean()), negative_mean_score=float(neg.mean()),
        photo_step=int(det_scores["step"]),
        description=_DET_DESC % det_scores["seed"])
    raw = dict(fpr=fpr, tpr=tpr, pos=pos, neg=neg, eer=e, eer_threshold=t)
    return out, raw


# ===========================================================================
# 3. Everything
# ===========================================================================
def _require_file(path, made_by):
    """Raise a FileNotFoundError that says which script creates `path`."""
    if not os.path.isfile(path):
        raise FileNotFoundError("%s not found - run `python %s` first" % (path, made_by))


def _detection_results(faces_npz, dataset_root, cache, redo, step, verbose, log):
    """Detector scores from the cache (same step) or by running the detector.

    Args:
        faces_npz: loaded faces_dataset.npz (paths, boxes).  cache: .npz path
        or None.  redo: ignore the cache.  step: photo step.
        verbose: print detector progress.  log: print-like logger.
    Returns:
        dict as returned by detection_scores.
    """
    if cache and os.path.isfile(cache) and not redo:
        c = np.load(cache)
        if int(c["step"]) == step:
            log("detection scores loaded from cache", cache)
            return {key: c[key] for key in c.files}
    log("detection: running the detector on photos and background strips ...")
    det = detection_scores(faces_npz["paths"], faces_npz["boxes"], dataset_root,
                           step=step, verbose=verbose)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez_compressed(cache, **det)
    return det


def _figure_paths(figures_dir_rel, with_detection):
    """{figure name: relative png path} for the figures that will be drawn."""
    names = [n for n in FIGURE_NAMES if with_detection or n not in DETECTION_FIGURES]
    return {n: "%s/%s.png" % (figures_dir_rel.rstrip("/"), n) for n in names}


def evaluate(results_path=DEFAULT_RESULTS, faces_path=DEFAULT_FACES,
             dataset_root=DEFAULT_DATASET, ks=DEFAULT_KS, n_known=N_KNOWN,
             run_detection=True, detection_cache=None, redo_detection=False,
             detection_step=1, figures_dir_rel="output/eval/figures",
             return_raw=False, verbose=True):
    """Run every analysis and return the metrics dict (the metrics.json schema).

    Args:
        results_path: run_pca.py output.  faces_path: run_detection.py output.
        detection_cache: .npz where the slow (~2-3 min) detector scores are
            stored / re-used.  return_raw: also return the full arrays.
    Returns:
        metrics dict, or (metrics, raw dict) when return_raw.
    Raises:
        FileNotFoundError if an input file is missing.
    """
    _require_file(results_path, "run_pca.py")
    _require_file(faces_path, "run_detection.py")
    log = print if verbose else (lambda *a, **kw: None)
    R = np.load(results_path)
    faces_npz = np.load(faces_path, allow_pickle=True)
    k, classes, yte = int(R["k"]), R["classes"], R["test_labels"]
    faces, labels = faces_npz["faces"], faces_npz["labels"]
    tr, te = R["train_idx"], R["test_idx"]

    log("identification / verification / rejection ...")
    ident, r_ident = identification_analysis(R["class_distances"], yte, classes)
    verif, r_verif = verification_analysis(R["class_distances"], yte, classes)
    rej, r_rej = rejection_analysis(R["nn_dist"], R["pred"] == yte)
    log("open-set experiment (re-training on %d persons) ..." % n_known)
    open_set, r_open = open_set_analysis(faces, labels, tr, te, k, n_known=n_known)
    log("ROC for k in %s ..." % (list(ks),))
    per_k, r_perk = per_k_analysis(faces, labels, tr, te, ks)

    detection, r_det = None, None
    if run_detection:
        det = _detection_results(faces_npz, dataset_root, detection_cache,
                                 redo_detection, detection_step, verbose, log)
        detection, r_det = detection_analysis(det)

    metrics = dict(
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        k=k, n_train=int(len(R["train_labels"])), n_test=int(len(yte)),
        n_classes=int(len(classes)),
        identification=ident, verification=verif, open_set=open_set,
        rejection=rej, per_k=per_k, detection=detection,
        figures=_figure_paths(figures_dir_rel, detection is not None),
        notes=("Recognition thresholds are Euclidean distances in eigenface space "
               "(accept / positive when distance <= threshold). Detection thresholds "
               "are detector scores (face when score >= threshold). Curves are "
               "downsampled to <= %d points." % MAX_POINTS))
    if not return_raw:
        return metrics
    raw = dict(ident=r_ident, verif=r_verif, rej=r_rej, open=r_open,
               perk=r_perk, det=r_det, classes=classes)
    return metrics, raw
