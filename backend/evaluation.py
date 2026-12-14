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
  distance <= threshold.

Library functions
-----------------
roc_curve(scores, is_positive)          -> fpr, tpr, thresholds  (tie-aware)
auc(x, y)                               -> trapezoid area
eer(fpr, tpr, thresholds)               -> equal error rate + its threshold
binary_metrics(scores, is_positive, t)  -> TP/FP/TN/FN, accuracy, precision, recall, F1
downsample_curve(...)                   -> <= N points for JSON / plots

Experiments (each returns a JSON-ready dict, plus raw arrays for plotting)
-----------
identification_analysis, verification_analysis, per_k_analysis, evaluate
"""

import os
import numpy as np

import detector as Dt
from pca_recognizer import EigenfaceRecognizer

ROOT = Dt.PROJECT_DIR
DEFAULT_RESULTS = os.path.join(ROOT, "output", "pca", "recognition_results.npz")
DETECTOR_FACES = os.path.join(ROOT, "output", "faces_dataset.npz")
ALIGNED_FACES = os.path.join(ROOT, "output", "pca", "faces_aligned.npz")


def default_faces_path():
    """The crops the eigenface model was trained on: the aligned crops written
    by run_pca.py, or the plain detector crops after `run_pca.py --no-align`."""
    return ALIGNED_FACES if os.path.isfile(ALIGNED_FACES) else DETECTOR_FACES


DEFAULT_FACES = None   # -> default_faces_path() at call time

MAX_POINTS = 400            # every curve in the JSON is downsampled to <= this
JSON_DECIMALS = 6           # floats in curves are rounded to keep the JSON small

DEFAULT_KS = (10, 25, 50, 100, 252, 499)
FIGURE_NAMES = ("roc_verification", "roc_per_k")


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


def roc_curve(scores, is_positive):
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


def eer(fpr, tpr, thresholds):
    """Equal error rate: where FPR (false accept) = FNR = 1 - TPR (false reject).

    The ROC is piecewise linear, so the crossing is found by linear
    interpolation on the segment where FNR - FPR changes sign; the threshold
    is interpolated the same way.

    Args:
        fpr, tpr: (m,) ROC from roc_curve (starts at (0, 0), ends at (1, 1)).
        thresholds: (m,) matching thresholds (thresholds[0] may be inf).
    Returns:
        (eer, threshold): threshold in the units of `thresholds`.
    """
    fpr = np.asarray(fpr, dtype=np.float64)
    diff = (1.0 - np.asarray(tpr, dtype=np.float64)) - fpr  # +1 at (0,0) ... -1 at (1,1)
    crossed = diff <= 0
    if not crossed.any():
        raise ValueError("FNR never reaches FPR: not a complete ROC curve")
    i = int(np.argmax(crossed))                              # first point with FNR <= FPR
    a = 1.0 if i == 0 else diff[i - 1] / (diff[i - 1] - diff[i])   # fraction of segment
    e = fpr[0] if i == 0 else fpr[i - 1] + a * (fpr[i] - fpr[i - 1])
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
    "eigenface space. rank1_accuracy = fraction of test faces whose "
    "predicted person is the true one.")


def identification_analysis(class_distances, test_labels, classes):
    """Closed-set identification: the nearest class is the prediction.

    Args:
        class_distances: (n_test, C) distance to the closest training face of
            every class.  test_labels: (n_test,).  classes: (C,) column labels.
    Returns:
        json dict with rank1_accuracy and n_correct.
    """
    # ---- Rank-1 accuracy (closed-set identification) ----------------------
    # Question answered: "If the system had to name WHO each test face is,
    # how often is its FIRST (best) guess correct?"
    #
    # dist[i, c] = Euclidean distance (in eigenface / PCA space) between
    #              test face i and the CLOSEST training face of person c.
    #              Shape (n_test, C): one row per test face, one column per person.
    dist = np.asarray(class_distances, dtype=np.float64)
    # Rank all persons by distance for each test face and keep only the #1
    # (smallest distance). argmin(axis=1) gives the column index of that
    # person; classes[...] turns the column index into the person's label.
    pred = np.asarray(classes)[dist.argmin(axis=1)]
    # Boolean array: True where the rank-1 (nearest) person is the true person.
    correct = pred == np.asarray(test_labels)
    # rank1_accuracy = (# test faces whose nearest person is correct) / n_test
    #   e.g. 92 correct out of 100 test faces -> 0.92 (92 %).
    # correct.mean() does exactly this (True=1, False=0).
    # n_correct = the raw count of correct predictions.
    # No threshold is involved: the nearest person is always chosen
    # ("closed-set" = every test person is assumed to be enrolled).
    return dict(rank1_accuracy=float(correct.mean()), n_correct=int(correct.sum()),
                description=_IDENT_DESC)


_VERIF_DESC = (
    "One-vs-all verification ROC. For every test face and every "
    "enrolled person, the claim 'this face is person c' is accepted "
    "when the distance to the closest training face of c is <= "
    "threshold. Genuine pairs = true person (n_genuine), impostor "
    "pairs = all other persons (n_impostor). Thresholds are Euclidean "
    "DISTANCES in eigenface space (positive = distance <= threshold); "
    "score used for the ROC = -distance. at_eer_threshold = accuracy, "
    "precision, recall and F1 at the EER threshold.")


def verification_analysis(class_distances, test_labels, classes):
    """One-vs-all verification ("is this face person c?").

    genuine  = distance to the TRUE person     (n_test scores)
    impostor = distance to each OTHER person   (n_test * (C - 1) scores)
    ROC over score = -distance, i.e. accept when distance <= threshold.

    Args:
        class_distances: (n_test, C).  test_labels: (n_test,).  classes: (C,).
    Returns:
        (json dict, raw dict with fpr, tpr).
    """
    classes = np.asarray(classes)
    is_genuine = np.asarray(test_labels)[:, None] == classes[None, :]
    dist = np.asarray(class_distances, dtype=np.float64).ravel()
    y = is_genuine.ravel()
    fpr, tpr, thr = roc_curve(-dist, y)
    e, t_score = eer(fpr, tpr, thr)
    out = dict(
        roc=roc_json(fpr, tpr, _dist_thresholds(thr)),
        auc=auc(fpr, tpr),
        eer=e, eer_threshold=float(-t_score),
        n_genuine=int(y.sum()), n_impostor=int((~y).sum()),
        at_eer_threshold=binary_metrics(-dist, y, t_score),
        description=_VERIF_DESC)
    raw = dict(fpr=fpr, tpr=tpr)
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
    tr, te = np.asarray(train_idx), np.asarray(test_idx)
    rec = EigenfaceRecognizer(n_components=int(ks[0])).fit(faces[tr], labels[tr])
    Xte, yte, classes = faces[te], labels[te], rec.classes_
    y = (yte[:, None] == classes[None, :]).ravel()
    out, raw = [], []
    for k in ks:
        rec.set_k(int(k))
        dist = rec.class_distances(Xte)
        fpr, tpr, thr = roc_curve(-dist.ravel(), y)
        e, _ = eer(fpr, tpr, thr)
        a = auc(fpr, tpr)
        # Rank-1 accuracy for this k (same formula as identification_analysis):
        # nearest person per test face -> compare with true label -> mean.
        # Shows how identification accuracy changes with the number of
        # eigenfaces k kept in the projection.
        r1 = float(np.mean(classes[dist.argmin(1)] == yte))
        out.append(dict(k=int(rec.k_), auc=a, eer=e, rank1_accuracy=r1,
                        roc=roc_json(fpr, tpr)))
        raw.append(dict(k=int(rec.k_), fpr=fpr, tpr=tpr, auc=a, eer=e))
    return out, raw


# ===========================================================================
# 3. Everything
# ===========================================================================
def _require_file(path, made_by):
    """Raise a FileNotFoundError that says which script creates `path`."""
    if not os.path.isfile(path):
        raise FileNotFoundError("%s not found - run `python %s` first" % (path, made_by))


def evaluate(results_path=DEFAULT_RESULTS, faces_path=DEFAULT_FACES, ks=DEFAULT_KS,
             figures_dir_rel="output/eval/figures", return_raw=False, verbose=True):
    """Run every analysis and return the metrics dict (the metrics.json schema).

    Args:
        results_path: run_pca.py output.  faces_path: crops the model was trained on
            (None -> output/pca/faces_aligned.npz if present, else output/faces_dataset.npz).
        ks: numbers of eigenfaces compared.  return_raw: also return the full arrays.
    Returns:
        metrics dict, or (metrics, raw dict) when return_raw.
    Raises:
        FileNotFoundError if an input file is missing.
    """
    _require_file(results_path, "run_pca.py")
    if faces_path is None:
        faces_path = default_faces_path()
    _require_file(faces_path, "run_detection.py / run_pca.py")
    log = print if verbose else (lambda *a, **kw: None)
    with np.load(results_path) as f:
        R = {key: f[key] for key in f.files}
    with np.load(faces_path) as f:
        faces, labels = f["faces"], f["labels"]
    k, classes, yte = int(R["k"]), R["classes"], R["test_labels"]
    tr, te = R["train_idx"], R["test_idx"]

    log("identification / verification ...")
    ident = identification_analysis(R["class_distances"], yte, classes)
    verif, r_verif = verification_analysis(R["class_distances"], yte, classes)
    log("ROC for k in %s ..." % (list(ks),))
    per_k, r_perk = per_k_analysis(faces, labels, tr, te, ks)

    metrics = dict(
        k=k, n_test=int(len(yte)),
        identification=ident, verification=verif, per_k=per_k,
        figures={n: "%s/%s.png" % (figures_dir_rel.rstrip("/"), n) for n in FIGURE_NAMES},
        notes=("Recognition thresholds are Euclidean distances in eigenface space "
               "(accept / positive when distance <= threshold). Curves are "
               "downsampled to <= %d points." % MAX_POINTS))
    if not return_raw:
        return metrics
    return metrics, dict(verif=r_verif, perk=r_perk)
