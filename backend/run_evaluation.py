"""
run_evaluation.py  -  Member 3 driver: performance report + ROC curves.

    python run_evaluation.py                   # everything (~3-4 min first time)
    python run_evaluation.py --no-detection    # skip the detector ROC (~10 s)
    python run_evaluation.py --redo-detection  # ignore the cached detector scores
    python run_evaluation.py --det-step 3      # detector ROC on every 3rd photo only

Input : output/pca/recognition_results.npz   (run_pca.py, Member 2)
        output/faces_dataset.npz              (run_detection.py, Member 1)
        Georgia dataset/                      (photos, for the detection ROC)
Output: output/eval/
          metrics.json            all numbers + downsampled curves (for the web app;
                                  $CV_METRICS_PATH overrides where it is written)
          summary.txt             the main numbers, human readable
          detection_scores.npz    cache of the detector scores (slow part)
          figures/*.png           ROC / CMC / confusion matrix / distributions ...
"""

import os
import sys
import json
import time
import argparse
from statistics import NormalDist

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import evaluation as E

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output", "eval")
FIG = os.path.join(OUT, "figures")
METRICS_PATH = os.environ.get("CV_METRICS_PATH") or os.path.join(OUT, "metrics.json")
FIG_REL = "output/eval/figures"
EXIT_MISSING_INPUT = 2      # an input .npz is missing (run the earlier stages)

# categorical palette (fixed order) and text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#dddddd"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 120, "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
})


def save(fig, name):
    """Save fig as FIG/<name>.png and close it (frees memory in long runs)."""
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


def chance(ax):
    """Dotted diagonal TPR = FPR (random classifier)."""
    ax.plot([0, 1], [0, 1], ls=":", color=INK2, lw=1, label="chance (AUC = 0.5)")


def roc_axes(ax, title):
    """Square [0, 1] x [0, 1] ROC axes with labels and title."""
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.set_aspect("equal")
    ax.set_xlabel("false positive rate (FPR)"); ax.set_ylabel("true positive rate (TPR)")
    ax.set_title(title)


# ---------------------------------------------------------------- figures
def fig_roc_verification(m, raw):
    """Verification ROC, linear and log-FPR axes, EER point marked."""
    v, rv = m["verification"], raw["verif"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, log in zip(ax, (False, True)):
        a.plot(rv["fpr"], rv["tpr"], color=C[0],
               label="one-vs-all verification, AUC = %.3f" % v["auc"])
        a.plot([v["eer"]], [1 - v["eer"]], "o", ms=8, color=C[1],
               label="EER = %.1f%% (distance %.1f)" % (100 * v["eer"], v["eer_threshold"]))
        if log:
            a.set_xscale("log"); a.set_xlim(1e-4, 1); a.set_ylim(0, 1.01)
            a.set_xlabel("false positive rate (log)"); a.set_ylabel("true positive rate")
            a.set_title("same ROC, log FPR axis")
        else:
            chance(a)
            roc_axes(a, "Verification ROC (k = %d, %d genuine / %d impostor)"
                     % (m["k"], v["n_genuine"], v["n_impostor"]))
        a.legend(loc="lower right", fontsize=9)
    save(fig, "roc_verification")


def fig_score_distributions(m, raw):
    """Genuine vs impostor distance histograms with the EER threshold."""
    v, rv = m["verification"], raw["verif"]
    d, y, edges = rv["dist"], rv["y"], rv["edges"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(d[~y], bins=edges, density=True, color=C[1], alpha=0.55,
            edgecolor="white", linewidth=0.5, label="impostor (n = %d)" % (~y).sum())
    ax.hist(d[y], bins=edges, density=True, color=C[0], alpha=0.65,
            edgecolor="white", linewidth=0.5, label="genuine (n = %d)" % y.sum())
    ax.axvline(v["eer_threshold"], color=INK, ls="--", lw=1.5,
               label="EER threshold = %.1f (EER %.1f%%)" % (v["eer_threshold"], 100 * v["eer"]))
    ax.set_xlabel("distance to the closest training face of the claimed person (eigenface space)")
    ax.set_ylabel("density")
    ax.set_title("Genuine vs impostor distance distributions (accept if distance <= threshold)")
    ax.legend()
    save(fig, "score_distributions")


def fig_det(m, raw):
    """DET curve: FNR vs FPR on normal-deviate (probit) axes."""
    nd = NormalDist()
    ticks = [0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
    lo, hi = 1e-4, 1 - 1e-4

    def probit(p):
        """Clipped probabilities -> standard-normal quantiles (DET axes)."""
        return np.array([nd.inv_cdf(float(min(max(q, lo), hi))) for q in p])

    fig, ax = plt.subplots(figsize=(6.2, 6))
    rv = raw["verif"]
    f, t = E.downsample_curve(rv["fpr"], rv["tpr"], max_points=2000)
    ax.plot(probit(f), probit(1 - t), color=C[0],
            label="recognition verification (EER %.1f%%)" % (100 * m["verification"]["eer"]))
    if raw.get("det") is not None:
        rd = raw["det"]
        ax.plot(probit(rd["fpr"]), probit(1 - rd["tpr"]), color=C[2],
                label="face detection (EER %.1f%%)" % (100 * m["detection"]["eer"]))
    ro = raw["open"]
    ax.plot(probit(ro["fpr_ku"]), probit(1 - ro["tpr_ku"]), color=C[1],
            label="open-set known vs unknown (EER %.1f%%)" % (100 * m["open_set"]["known_unknown_eer"]))
    ax.plot(probit([lo, hi]), probit([lo, hi]), ls=":", color=INK2, lw=1, label="FNR = FPR (EER line)")
    tk = probit(ticks)
    ax.set_xticks(tk); ax.set_xticklabels(["%g" % (100 * x) for x in ticks])
    ax.set_yticks(tk); ax.set_yticklabels(["%g" % (100 * x) for x in ticks])
    ax.set_xlim(probit([5e-4])[0], probit([0.9])[0]); ax.set_ylim(probit([5e-4])[0], probit([0.9])[0])
    ax.set_xlabel("false positive / false accept rate (%)")
    ax.set_ylabel("false negative / false reject rate (%)")
    ax.set_title("DET curves (normal-deviate axes)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "det_curve")


def fig_open_set(m, raw):
    """Reject-option ROC (left) and open-set DIR-vs-FAR + known/unknown ROC (right)."""
    o, ro, rj, rr = m["open_set"], raw["open"], m["rejection"], raw["rej"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
    a = ax[0]
    a.plot(rr["fpr"], rr["tpr"], color=C[0], label="AUC = %.3f" % rj["auc"])
    chance(a)
    roc_axes(a, "Closed-set reject option\n(positive = correct NN answer, %d vs %d wrong)"
             % (rj["n_correct"], rj["n_wrong"]))
    a.set_xlabel("FPR: wrong answers accepted"); a.set_ylabel("TPR: correct answers accepted")
    a.legend(loc="lower right")

    a = ax[1]
    a.plot(ro["fpr_ku"], ro["tpr_ku"], color=C[1],
           label="known vs unknown, AUC = %.3f" % o["known_unknown_auc"])
    a.plot(ro["far"], ro["dir"], color=C[0],
           label="DIR (accepted + correct id), AUC = %.3f" % o["auc"])
    a.axhline(o["dir_max"], color=C[0], ls="--", lw=1,
              label="DIR max = rank-1 of known = %.1f%%" % (100 * o["dir_max"]))
    op = o["operating_points"]["reference_threshold"]
    a.plot([op["far"]], [op["dir"]], "o", ms=8, color=INK,
           label="distance %g: DIR %.0f%%, FAR %.0f%%"
           % (op["distance_threshold"], 100 * op["dir"], 100 * op["far"]))
    chance(a)
    roc_axes(a, "Open set: %d known persons, %d unknown\n(%d known / %d unknown probes, k = %d)"
             % (o["n_known_persons"], o["n_unknown_persons"], o["n_known_probes"],
                o["n_unknown_probes"], o["k"]))
    a.set_xlabel("false accept rate (unknown faces accepted)")
    a.set_ylabel("detection & identification rate / TPR")
    a.legend(loc="lower right", fontsize=8.5)
    save(fig, "roc_open_set")


def fig_accuracy_vs_rejection(m, raw):
    """Accuracy of the accepted faces vs fraction rejected, operating points marked."""
    rr, rj = raw["rej"], m["rejection"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(100 * rr["rej"], 100 * rr["acc"], color=C[0])
    for name, p in rj["operating_points"].items():
        ax.plot(100 * p["rejection_rate"], 100 * p["accuracy_accepted"], "o", ms=8, color=C[1])
        ax.annotate("reject %.0f%% -> %.1f%%\n(d <= %.1f)" % (100 * p["rejection_rate"],
                    100 * p["accuracy_accepted"], p["distance_threshold"]),
                    (100 * p["rejection_rate"], 100 * p["accuracy_accepted"]),
                    textcoords="offset points",
                    **(dict(xytext=(10, -26), ha="left", va="top") if p["rejection_rate"] < 0.15
                       else dict(xytext=(-10, 10), ha="right", va="bottom")),
                    fontsize=8.5, color=INK)
    ax.axhline(100 * m["identification"]["rank1_accuracy"], color=INK2, ls=":", lw=1,
               label="no rejection: %.1f%%" % (100 * m["identification"]["rank1_accuracy"]))
    ax.set_xlim(0, 100); ax.set_ylim(0, 101)
    ax.set_xlabel("test faces rejected (%)  (largest NN distances first)")
    ax.set_ylabel("rank-1 accuracy of the accepted faces (%)")
    ax.set_title("Accuracy vs rejection rate")
    ax.legend(loc="lower right")
    save(fig, "accuracy_vs_rejection")


def fig_per_k(m, raw):
    """Verification ROC for every k (left); AUC / EER / rank-1 vs k (right)."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for i, r in enumerate(raw["perk"]):
        ax[0].plot(r["fpr"], r["tpr"], color=C[i % len(C)], lw=1.6,
                   label="k = %d: AUC %.3f, EER %.1f%%" % (r["k"], r["auc"], 100 * r["eer"]))
    chance(ax[0])
    roc_axes(ax[0], "Verification ROC for different numbers of eigenfaces k")
    ax[0].legend(loc="lower right", fontsize=8.5)
    ks = [p["k"] for p in m["per_k"]]
    ax[1].plot(ks, [p["auc"] for p in m["per_k"]], "o-", color=C[0], label="verification AUC")
    ax[1].plot(ks, [p["rank1_accuracy"] for p in m["per_k"]], "s-", color=C[1], label="rank-1 accuracy")
    ax[1].plot(ks, [p["eer"] for p in m["per_k"]], "^-", color=C[2], label="EER")
    ax[1].axvline(m["k"], color=INK2, ls="--", lw=1, label="chosen k = %d" % m["k"])
    ax[1].set_xscale("log"); ax[1].set_xticks(ks); ax[1].set_xticklabels([str(k) for k in ks])
    ax[1].set_ylim(0, 1.02)
    ax[1].set_xlabel("number of eigenfaces k (log)"); ax[1].set_ylabel("value")
    ax[1].set_title("AUC, EER and rank-1 accuracy vs k"); ax[1].legend(loc="center right", bbox_to_anchor=(1.0, 0.33))
    save(fig, "roc_per_k")


def fig_cmc(m, raw):
    """CMC curve with ranks 1, 5, 10 annotated."""
    r = raw["ident"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.step(r["cmc_ranks"], 100 * r["cmc"], where="post", color=C[0])
    ax.plot(r["cmc_ranks"], 100 * r["cmc"], "o", ms=3, color=C[0])
    for k in (1, 5, 10):
        ax.annotate("rank %d: %.1f%%" % (k, 100 * r["cmc"][k - 1]), (k, 100 * r["cmc"][k - 1]),
                    textcoords="offset points", xytext=(10, -14), fontsize=9, color=INK)
    ax.set_xlim(0.5, len(r["cmc"]) + 0.5); ax.set_ylim(0, 101)
    ax.set_xlabel("rank r"); ax.set_ylabel("identification rate (%): true person in top r")
    ax.set_title("Cumulative Match Characteristic (CMC), %d persons" % len(r["cmc"]))
    save(fig, "cmc")


def fig_confusion(m, raw):
    """50 x 50 confusion matrix heat map (rows = true, columns = predicted)."""
    cm = raw["ident"]["cm"]
    names = m["identification"]["class_names"]
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.grid(False)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6.5); ax.set_yticklabels(names, fontsize=6.5)
    ax.set_xlabel("predicted person"); ax.set_ylabel("true person")
    ax.set_title("Confusion matrix (test set, k = %d): rank-1 %.1f%%, macro F1 %.3f"
                 % (m["k"], 100 * m["identification"]["rank1_accuracy"],
                    m["identification"]["macro_f1"]))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("number of test faces")
    save(fig, "confusion_matrix")


def fig_detection(m, raw):
    """Detection ROC (left) and detector score histograms (right)."""
    d, rd = m["detection"], raw["det"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    ax[0].plot(rd["fpr"], rd["tpr"], color=C[0], label="AUC = %.3f, EER = %.1f%%" % (d["auc"], 100 * d["eer"]))
    ax[0].plot([d["false_positive_rate_at_0_5"]], [d["detection_rate_at_0_5"]],
               "o", ms=8, color=C[1], label="detector threshold %g: TPR %.1f%%, FPR %.1f%%"
               % (E.DETECTOR_THRESHOLD, 100 * d["detection_rate_at_0_5"], 100 * d["false_positive_rate_at_0_5"]))
    chance(ax[0])
    roc_axes(ax[0], "Face detection ROC\n(%d photos vs %d face-free strips)" % (d["n_positive"], d["n_negative"]))
    ax[0].set_xlabel("FPR: face-free strips reported as a face")
    ax[0].set_ylabel("TPR: photos where a face is found")
    ax[0].legend(loc="lower right", fontsize=9)
    lo = min(rd["pos"].min(), rd["neg"].min()); hi = max(rd["pos"].max(), rd["neg"].max())
    bins = np.linspace(lo, hi, 41)
    ax[1].hist(rd["neg"], bins=bins, color=C[1], alpha=0.55, edgecolor="white", linewidth=0.5,
               label="face-free strips (n = %d)" % len(rd["neg"]))
    ax[1].hist(rd["pos"], bins=bins, color=C[0], alpha=0.65, edgecolor="white", linewidth=0.5,
               label="photos with a face (n = %d)" % len(rd["pos"]))
    ax[1].axvline(E.DETECTOR_THRESHOLD, color=INK, ls="--", lw=1.5,
                  label="detector threshold %g" % E.DETECTOR_THRESHOLD)
    ax[1].set_xlabel("detector score (best window)"); ax[1].set_ylabel("count")
    ax[1].set_title("Detector score distributions"); ax[1].legend(fontsize=9)
    save(fig, "roc_detection")


# ---------------------------------------------------------------- schema check
class _SchemaChecker:
    """Collects structural problems of metrics.json (type / length / presence)."""

    def __init__(self):
        """Start with no problems."""
        self.errs = []

    def need(self, d, key, typ, path):
        """d[key] if present and of type `typ` (float = any non-bool number)."""
        if not isinstance(d, dict) or key not in d:
            self.errs.append("missing %s.%s" % (path, key))
            return None
        v = d[key]
        if typ is float and isinstance(v, bool):
            self.errs.append("%s.%s is bool" % (path, key))
        elif typ is float and not isinstance(v, (int, float)):
            self.errs.append("%s.%s not a number" % (path, key))
        elif typ is not float and not isinstance(v, typ):
            self.errs.append("%s.%s is %s, expected %s" % (path, key, type(v).__name__, typ))
        return v

    def numbers(self, d, keys, path, typ=float):
        """need() for several numeric keys."""
        for k in keys:
            self.need(d, k, typ, path)

    def curve(self, d, path, keys=("fpr", "tpr", "thresholds")):
        """Equal-length numeric lists of <= MAX_POINTS points."""
        if d is None:
            return
        lengths = set()
        for k in keys:
            a = self.need(d, k, list, path)
            if a is None:
                continue
            if len(a) > E.MAX_POINTS:
                self.errs.append("%s.%s has %d > %d points" % (path, k, len(a), E.MAX_POINTS))
            if not all(isinstance(x, (int, float)) for x in a):
                self.errs.append("%s.%s non-numeric" % (path, k))
            lengths.add(len(a))
        if len(lengths) > 1:
            self.errs.append("%s: arrays of different length" % path)


def _check_identification(c, m):
    """identification section: scalars, CMC, per-class accuracy, confusion matrix."""
    i = c.need(m, "identification", dict, "")
    c.numbers(i, ("rank1_accuracy", "macro_precision", "macro_recall", "macro_f1"),
              "identification")
    c.need(i, "n_correct", int, "identification")
    c.curve(c.need(i, "cmc", dict, "identification"), "identification.cmc",
            ("ranks", "accuracy"))
    n = m.get("n_classes")
    pca = c.need(i, "per_class_accuracy", dict, "identification")
    if pca is not None and len(pca) != n:
        c.errs.append("per_class_accuracy size")
    cm = c.need(i, "confusion_matrix", list, "identification")
    if cm is not None and (len(cm) != n or any(len(r) != n for r in cm)
                           or not all(isinstance(x, int) for r in cm for x in r)):
        c.errs.append("confusion_matrix shape / type")


def _check_verification(c, m):
    """verification section: ROC, AUC / EER, genuine / impostor histograms."""
    v = c.need(m, "verification", dict, "")
    c.curve(c.need(v, "roc", dict, "verification"), "verification.roc")
    c.numbers(v, ("auc", "eer", "eer_threshold"), "verification")
    c.numbers(v, ("n_genuine", "n_impostor"), "verification", int)
    for h in ("genuine_hist", "impostor_hist"):
        hh = c.need(v, h, dict, "verification")
        if hh is None:
            continue
        b, n = c.need(hh, "bins", list, h), c.need(hh, "counts", list, h)
        if b is not None and n is not None and len(b) != len(n) + 1:
            c.errs.append("%s bins/counts length" % h)


def _check_open_set_and_rejection(c, m):
    """open_set and rejection sections: curves and AUC."""
    o = c.need(m, "open_set", dict, "")
    c.curve(c.need(o, "roc", dict, "open_set"), "open_set.roc")
    c.need(o, "auc", float, "open_set")
    c.need(o, "description", str, "open_set")
    r = c.need(m, "rejection", dict, "")
    c.curve(c.need(r, "roc", dict, "rejection"), "rejection.roc")
    c.need(r, "auc", float, "rejection")
    c.curve(r, "rejection", ("rejection_rate", "accuracy_accepted"))


def _check_per_k(c, m):
    """per_k list: k, AUC, EER, rank-1 and ROC per entry."""
    for j, p in enumerate(c.need(m, "per_k", list, "") or []):
        path = "per_k[%d]" % j
        c.need(p, "k", int, path)
        c.numbers(p, ("auc", "eer", "rank1_accuracy"), path)
        c.curve(c.need(p, "roc", dict, path), path + ".roc", ("fpr", "tpr"))


def _check_detection(c, m):
    """detection section (may be null when run with --no-detection)."""
    if "detection" not in m:
        c.errs.append("missing detection")
        return
    d = m["detection"]
    if d is None:                       # --no-detection: explicitly null
        return
    c.curve(c.need(d, "roc", dict, "detection"), "detection.roc")
    c.numbers(d, ("auc", "detection_rate_at_0_5", "false_positive_rate_at_0_5"), "detection")
    c.numbers(d, ("n_positive", "n_negative"), "detection", int)
    c.need(d, "description", str, "detection")


def check_schema(m):
    """Structural check of metrics.json against the agreed contract.

    Returns:
        list of problem strings (empty = OK). NaN / inf / numpy types are
        caught when metrics.json is written (json.dump raises).
    """
    c = _SchemaChecker()
    c.need(m, "generated_at", str, "")
    c.numbers(m, ("k", "n_train", "n_test", "n_classes"), "", int)
    _check_identification(c, m)
    _check_verification(c, m)
    _check_open_set_and_rejection(c, m)
    _check_per_k(c, m)
    _check_detection(c, m)
    for p in (c.need(m, "figures", dict, "") or {}).values():
        if not os.path.isfile(os.path.join(ROOT, p)):
            c.errs.append("figure file missing: %s" % p)
    return c.errs


# ---------------------------------------------------------------- summary
def _per_k_line(points):
    """One summary line with AUC / EER / rank-1 for several k."""
    return "   " + "  ".join("k=%d: AUC %.3f EER %.1f%% rank-1 %.1f%%"
                             % (p["k"], p["auc"], 100 * p["eer"], 100 * p["rank1_accuracy"])
                             for p in points)


def _summary_closed_set(m, runtime):
    """Summary sections 1-2: identification and verification."""
    i, v = m["identification"], m["verification"]
    at = v["at_eer_threshold"]
    return [
        "Performance evaluation & ROC - summary",
        "======================================",
        "generated                : %s  (runtime %.0f s)" % (m["generated_at"], runtime),
        "model                    : eigenfaces, k = %d, %d train / %d test faces, %d persons"
        % (m["k"], m["n_train"], m["n_test"], m["n_classes"]),
        "",
        "1. Closed-set identification",
        "   rank-1 accuracy       : %.1f%%  (%d / %d)" % (100 * i["rank1_accuracy"], i["n_correct"], m["n_test"]),
        "   rank-5 / rank-10      : %.1f%% / %.1f%%" % (100 * i["cmc"]["accuracy"][4], 100 * i["cmc"]["accuracy"][9]),
        "   macro P / R / F1      : %.3f / %.3f / %.3f" % (i["macro_precision"], i["macro_recall"], i["macro_f1"]),
        "",
        "2. Verification (one-vs-all, %d genuine / %d impostor pairs)" % (v["n_genuine"], v["n_impostor"]),
        "   AUC                   : %.4f" % v["auc"],
        "   EER                   : %.2f%%  at distance %.2f" % (100 * v["eer"], v["eer_threshold"]),
        "   at EER threshold      : precision %.3f, recall %.3f, F1 %.3f"
        % (at["precision"], at["recall"], at["f1"]),
        "   mean distance gen/imp : %.1f / %.1f" % (v["genuine_mean_distance"], v["impostor_mean_distance"]),
        ""]


def _summary_rejection_open_set(m):
    """Summary sections 3-4: reject option and open set."""
    rj, o = m["rejection"], m["open_set"]
    lines = ["3. Reject option (positive = correct NN answer)",
             "   AUC                   : %.4f" % rj["auc"]]
    for name, p in rj["operating_points"].items():
        lines.append("   %-22s: accuracy of accepted %.1f%% (distance <= %.1f)"
                     % (name.replace("_", " "), 100 * p["accuracy_accepted"], p["distance_threshold"]))
    lines += ["",
              "4. Open set (%d known persons, %d unknown; %d known / %d unknown probes)"
              % (o["n_known_persons"], o["n_unknown_persons"], o["n_known_probes"], o["n_unknown_probes"]),
              "   rank-1 on known       : %.1f%%" % (100 * o["dir_max"]),
              "   AUC DIR-vs-FAR        : %.4f  (max possible %.3f)" % (o["auc"], o["dir_max"]),
              "   AUC known vs unknown  : %.4f, EER %.1f%% at distance %.1f"
              % (o["known_unknown_auc"], 100 * o["known_unknown_eer"], o["known_unknown_eer_threshold"])]
    for name, p in o["operating_points"].items():
        lines.append("   %-22s: distance %.1f -> DIR %.1f%%, FAR %.1f%%"
                     % (name, p["distance_threshold"], 100 * p["dir"], 100 * p["far"]))
    return lines


def _summary_per_k_detection(m):
    """Summary sections 5-6: AUC vs k and face detection."""
    lines = ["", "5. Verification vs number of eigenfaces k",
             _per_k_line(m["per_k"][:3]), _per_k_line(m["per_k"][3:]), ""]
    d = m["detection"]
    if d is None:
        return lines + ["6. Detection: skipped"]
    return lines + [
        "6. Face detection (%d photos vs %d face-free strips%s)"
        % (d["n_positive"], d["n_negative"],
           "" if d["photo_step"] == 1 else ", every %d-th photo" % d["photo_step"]),
        "   AUC                   : %.4f, EER %.1f%% at score %.3f" % (d["auc"], 100 * d["eer"], d["eer_threshold"]),
        "   at detector's 0.5     : detection rate %.1f%%, false positive rate %.1f%%"
        % (100 * d["detection_rate_at_0_5"], 100 * d["false_positive_rate_at_0_5"]),
        "   mean score pos / neg  : %.3f / %.3f" % (d["positive_mean_score"], d["negative_mean_score"])]


def summary_text(m, runtime):
    """Human-readable summary of the metrics dict (summary.txt)."""
    return "\n".join(_summary_closed_set(m, runtime) + _summary_rejection_open_set(m)
                     + _summary_per_k_detection(m))


# ---------------------------------------------------------------- main
def draw_figures(m, raw):
    """Write every figure listed in m["figures"] to FIG."""
    fig_roc_verification(m, raw)
    fig_score_distributions(m, raw)
    fig_open_set(m, raw)
    fig_accuracy_vs_rejection(m, raw)
    fig_per_k(m, raw)
    fig_cmc(m, raw)
    fig_confusion(m, raw)
    if m["detection"] is not None:
        fig_detection(m, raw)
    fig_det(m, raw)


def write_outputs(m, runtime):
    """Save metrics.json and summary.txt; print the summary and schema check.

    Returns:
        list of schema problems (empty = OK).
    """
    errs = check_schema(m)
    # write to a temp file and swap it in, so the API never reads a half-written file
    os.makedirs(os.path.dirname(os.path.abspath(METRICS_PATH)), exist_ok=True)
    tmp = METRICS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, allow_nan=False)             # raises on NaN / inf / numpy types
    os.replace(tmp, METRICS_PATH)
    txt = summary_text(m, runtime)
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print("\nschema check: %s" % ("OK" if not errs else "%d problem(s)" % len(errs)))
    for e in errs:
        print("  -", e)
    print("saved %s, summary.txt and figures in %s" % (METRICS_PATH, OUT))
    return errs


def main(argv=None):
    """CLI entry point. Returns 0 = OK, 2 = missing input.

    Schema problems are printed as warnings but do not fail the run: metrics.json
    is already written, and the API treats a non-zero exit as a failed run."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-detection", action="store_true", help="skip the detection ROC")
    ap.add_argument("--redo-detection", action="store_true", help="re-run the detector even if cached")
    ap.add_argument("--det-step", type=int, default=1, help="use every n-th photo for the detection ROC")
    args = ap.parse_args(argv)

    t0 = time.time()
    os.makedirs(FIG, exist_ok=True)
    try:
        m, raw = E.evaluate(run_detection=not args.no_detection,
                            detection_cache=os.path.join(OUT, "detection_scores.npz"),
                            redo_detection=args.redo_detection, detection_step=args.det_step,
                            figures_dir_rel=FIG_REL, return_raw=True)
    except FileNotFoundError as exc:
        print("error:", exc, file=sys.stderr)
        return EXIT_MISSING_INPUT

    print("figures ...")
    draw_figures(m, raw)
    runtime = time.time() - t0
    m["runtime_seconds"] = round(runtime, 1)
    write_outputs(m, runtime)
    return 0


if __name__ == "__main__":
    sys.exit(main())
