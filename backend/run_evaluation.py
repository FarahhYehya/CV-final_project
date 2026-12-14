"""
run_evaluation.py  -  Member 3 driver: performance report + ROC curves.

    python run_evaluation.py                   # (~10 s)

Input : output/pca/recognition_results.npz   (run_pca.py, Member 2)
        output/pca/faces_aligned.npz          (run_pca.py: the aligned crops the model uses;
                                              output/faces_dataset.npz after --no-align)
Output: output/eval/
          metrics.json            all numbers + downsampled curves (for the web app;
                                  $CV_METRICS_PATH overrides where it is written)
          summary.txt             the main numbers, human readable
          figures/*.png           verification ROC, ROC for every k
"""

import os
import sys
import json
import time
import argparse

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


# ---------------------------------------------------------------- summary
def _per_k_line(points):
    """One summary line with AUC / EER / rank-1 for several k."""
    return "   " + "  ".join("k=%d: AUC %.3f EER %.1f%% rank-1 %.1f%%"
                             % (p["k"], p["auc"], 100 * p["eer"], 100 * p["rank1_accuracy"])
                             for p in points)


def summary_text(m, runtime):
    """Human-readable summary of the metrics dict (summary.txt)."""
    i, v = m["identification"], m["verification"]
    at = v["at_eer_threshold"]
    return "\n".join([
        "Performance evaluation & ROC - summary",
        "======================================",
        "generated                : %s  (runtime %.0f s)" % (m["generated_at"], runtime),
        "model                    : eigenfaces, k = %d, %d train / %d test faces, %d persons"
        % (m["k"], m["n_train"], m["n_test"], m["n_classes"]),
        "",
        "1. Closed-set identification",
        "   rank-1 accuracy       : %.1f%%  (%d / %d)" % (100 * i["rank1_accuracy"], i["n_correct"], m["n_test"]),
        "",
        "2. Verification (one-vs-all, %d genuine / %d impostor pairs)" % (v["n_genuine"], v["n_impostor"]),
        "   AUC                   : %.4f" % v["auc"],
        "   EER                   : %.2f%%  at distance %.2f" % (100 * v["eer"], v["eer_threshold"]),
        "   at EER threshold      : accuracy %.3f, precision %.3f, recall %.3f, F1 %.3f"
        % (at["accuracy"], at["precision"], at["recall"], at["f1"]),
        "",
        "3. Verification vs number of eigenfaces k",
        _per_k_line(m["per_k"][:3]), _per_k_line(m["per_k"][3:])])


# ---------------------------------------------------------------- main
def draw_figures(m, raw):
    """Write every figure listed in m["figures"] to FIG."""
    fig_roc_verification(m, raw)
    fig_per_k(m, raw)


def write_outputs(m, runtime):
    """Save metrics.json and summary.txt and print the summary."""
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
    print("saved %s, summary.txt and figures in %s" % (METRICS_PATH, OUT))


def main(argv=None):
    """CLI entry point. Returns 0 = OK, 2 = missing input."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)

    t0 = time.time()
    os.makedirs(FIG, exist_ok=True)
    try:
        m, raw = E.evaluate(figures_dir_rel=FIG_REL, return_raw=True)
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
