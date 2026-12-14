"""
run_pca.py  -  Member 2 driver script: PCA / Eigenfaces recognition.

    python run_pca.py              # ~7 min (alignment is refitted for every split)
    python run_pca.py --no-align   # ~10 s, plain detector crops (for comparison)

Input : output/faces_dataset.npz        (from run_detection.py, Member 1)
        Georgia dataset photos          (re-cropped with the aligned boxes)
Output: output/pca/
          split.npz                     train / test indices into faces_dataset.npz
          aligner.npz                   FaceAligner template (align.py), from training photos
          faces_aligned.npz             same rows / keys as faces_dataset.npz, but crops
                                        cut from the aligned boxes -> used by evaluation
                                        and the web app
          eigenface_model.npz           the fitted recognizer (EigenfaceRecognizer.load)
          recognition_results.npz       distances + predictions -> input for Member 3
          summary.txt                   numbers for the report
          figures/*.png                 mean face, eigenfaces, variance, reconstruction,
                                        accuracy vs k, 2-D projection, example matches

Protocol
--------
* Fine alignment (align.py): the detector boxes are refined so every crop
  matches a mean-face template; the template is learned from the TRAINING
  photos of the split only, and test photos are aligned to it (no labels).
* Exact duplicate photos are removed first (s19/14 = s19/08, s19/15 = s19/11
  in the Georgia Tech set), so a test photo can never have its own copy in training.
* Split per person, seed 0: 10 photos train, the rest (5; 3 for s19) test.
* k is chosen WITHOUT looking at the test set: the training photos of each
  person are split again 7 train / 3 validation (5 different random splits),
  and the k with the best mean validation accuracy is used.
* The test set is then used to select nothing: accuracy at the chosen k is
  reported, and the test-accuracy-vs-k curve and the `skip` comparison are
  computed for the report only.
* Stability: the whole protocol (choose k on validation splits of the
  training set, then test once) is repeated on 10 random train/test splits;
  k is re-chosen inside every split, so no split's test photos influence it;
  the aligner is also re-fitted on each split's own training photos.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import detector as D
from align import FaceAligner
from detector import FACE_SIZE as SHAPE
from pca_recognizer import (EigenfaceRecognizer, train_test_split_per_class,
                            pairwise_euclidean, k_for_variance)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "output", "faces_dataset.npz")
OUT = os.path.join(ROOT, "output", "pca")
ALIGNED = os.path.join(OUT, "faces_aligned.npz")
ALIGN = "--no-align" not in sys.argv   # fine-align the detector boxes (align.py)
FIG = os.path.join(OUT, "figures")

N_TRAIN = 10          # photos per person used for training
SEED = 0              # seed of the main train / test split
K_MAX = 200           # largest k tried when choosing k
VAL_SPLITS = 5        # random train/validation splits used to choose k
VAL_N_TRAIN = 7       # inner-training photos per person in a validation split
VAL_SEED0 = 100       # validation split s uses seed VAL_SEED0 + s
N_RANDOM_SPLITS = 10  # train/test splits (seeds SEED..SEED+9) for the stability number
SKIPS = (0, 1, 2, 3)  # "drop the first s eigenfaces" comparison
VAR_LEVELS = (0.90, 0.95, 0.99)   # variance fractions reported in the summary

N_EIGENFACES_SHOWN = 15
RECON_KS = (5, 10, 25, 50, 100, 200, 499)
PROJ_PEOPLE = 8
N_MATCHES = 6


def short(p):
    """'.../s19/08.jpg' -> 's19/08'"""
    p = str(p).replace("\\", "/")
    return "/".join(p.split("/")[-2:]).rsplit(".", 1)[0]


def find_duplicates(X):
    """Exact pixel copies in X  (N, H, W).

    Returns:
        list of (first_index, copy_index) pairs, copy_index > first_index.
    """
    flat = X.reshape(len(X), -1)
    seen, dup = {}, []
    for i, row in enumerate(flat):
        key = row.tobytes()
        if key in seen:
            dup.append((seen[key], i))
        else:
            seen[key] = i
    return dup


def accuracy_vs_k(rec, X, y, ks):
    """Rank-1 accuracy of the fitted `rec` on (X, y) for every k in ks.

    One fit is enough: eigenfaces are sorted by eigenvalue, so using k of
    them is just taking the first k weight columns.

    Args:
        rec: fitted EigenfaceRecognizer (skip = 0).
        X: (n, H, W) faces, y: (n,) labels, ks: increasing k values <= r.
    Returns:
        (len(ks),) accuracies.
    """
    W_all = rec.transform(X, k=len(rec.eigenvalues_))     # all eigenfaces (skip = 0)
    T_all = rec.train_weights_
    acc = []
    for k in ks:
        D = pairwise_euclidean(W_all[:, :k], T_all[:, :k])
        acc.append(np.mean(rec.train_labels_[D.argmin(1)] == y))
    return np.array(acc)


def choose_k(X, y, ks):
    """Validation accuracy for each k, using only the given (training) faces.

    The faces are split VAL_SPLITS times into VAL_N_TRAIN train / rest
    validation per person. ks is clamped to the number of eigenfaces of the
    smallest validation fit, so every split yields a row of the same length.

    Args:
        X: (N, H, W) training faces, y: (N,) labels, ks: candidate k values.
    Returns:
        (ks_used, mean_acc, std_acc), each (len(ks_used),).
    """
    fits = []
    for s in range(VAL_SPLITS):
        tr, va = train_test_split_per_class(y, n_train=VAL_N_TRAIN, seed=VAL_SEED0 + s)
        fits.append((EigenfaceRecognizer().fit(X[tr], y[tr]), va))
    r_min = min(len(rec.eigenvalues_) for rec, _ in fits)
    ks = np.asarray(ks)
    ks = ks[ks <= r_min]
    accs = np.array([accuracy_vs_k(rec, X[va], y[va], ks) for rec, va in fits])
    return ks, accs.mean(0), accs.std(0)


def select_k(X, y):
    """Best k on validation splits of (X, y).

    Returns:
        (k_sel, ks, val_mean, val_std).
    """
    ks, val_mean, val_std = choose_k(X, y, np.arange(1, K_MAX + 1))
    return int(ks[np.argmax(val_mean)]), ks, val_mean, val_std


# ----------------------------------------------------------------- figures
def fig_eigenfaces(rec, path, n=N_EIGENFACES_SHOWN):
    """Mean face + the first n eigenfaces with their variance share."""
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.6))
    ax = ax.ravel()
    ax[0].imshow(rec.mean_.reshape(SHAPE), cmap="gray"); ax[0].set_title("mean face $\\mu$")
    for i in range(n):
        ax[i + 1].imshow(rec.eigenfaces_[:, i].reshape(SHAPE), cmap="gray")
        ax[i + 1].set_title("eigenface %d\n%.1f%% var" % (i + 1, 100 * rec.explained_variance_ratio_[i]),
                            fontsize=9)
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_variance(rec, k_sel, path):
    """Eigenvalue spectrum and cumulative explained variance."""
    r = rec.explained_variance_ratio_
    cum = np.cumsum(r)
    ks = np.arange(1, len(r) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ax[0].semilogy(ks, rec.eigenvalues_, lw=1.5)
    ax[0].set_xlabel("component index"); ax[0].set_ylabel("eigenvalue $\\lambda$ (log)")
    ax[0].set_title("eigenvalue spectrum (%d non-zero)" % len(r)); ax[0].grid(alpha=.3)
    ax[1].plot(ks, 100 * cum, lw=1.8)
    for v, c in zip(VAR_LEVELS, ("tab:orange", "tab:red", "tab:purple")):
        k = k_for_variance(r, v)
        ax[1].axhline(100 * v, color=c, ls=":", lw=1)
        ax[1].plot(k, 100 * cum[k - 1], "o", color=c, label="%d%% at k = %d" % (100 * v, k))
    ax[1].axvline(k_sel, color="k", ls="--", lw=1,
                  label="chosen k = %d (%.1f%%)" % (k_sel, 100 * cum[k_sel - 1]))
    ax[1].set_xlabel("number of eigenfaces k"); ax[1].set_ylabel("cumulative variance (%)")
    ax[1].set_title("explained variance"); ax[1].legend(loc="lower right"); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_reconstruction(rec, faces, names, path, ks=RECON_KS):
    """Faces reconstructed from k eigenfaces, for several k (rec.k_ is restored)."""
    fig, ax = plt.subplots(len(faces), len(ks) + 1, figsize=(2 * (len(ks) + 1), 2.2 * len(faces)))
    k0 = rec.k_
    for r, (f, nm) in enumerate(zip(faces, names)):
        ax[r, 0].imshow(f, cmap="gray"); ax[r, 0].set_title("original\n" + nm, fontsize=9)
        for c, k in enumerate(ks):
            rec.set_k(k)
            im = rec.reconstruct(f).reshape(SHAPE)
            err = np.linalg.norm(im - f) / np.linalg.norm(f)
            ax[r, c + 1].imshow(im, cmap="gray")
            ax[r, c + 1].set_title("k = %d\nerror %.0f%%" % (rec.k_, 100 * err), fontsize=9)
    rec.set_k(k0)
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()


def fig_accuracy(ks, val_mean, val_std, test_acc, k_sel, path):
    """Validation (mean +- std) and test accuracy vs k (test_acc aligned with ks)."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(ks, 100 * val_mean, label="validation (inside training set, mean of %d splits)" % VAL_SPLITS)
    ax.fill_between(ks, 100 * (val_mean - val_std), 100 * (val_mean + val_std), alpha=.2)
    ax.plot(ks, 100 * test_acc, label="test set (for the report only)")
    ax.axvline(k_sel, color="k", ls="--", lw=1, label="chosen k = %d" % k_sel)
    ax.set_xscale("log"); ax.set_xlabel("number of eigenfaces k (log)")
    ax.set_ylabel("rank-1 accuracy (%)"); ax.set_title("recognition accuracy vs k")
    ax.grid(alpha=.3, which="both"); ax.legend()
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_projection(rec, X, y, path, people=PROJ_PEOPLE):
    """Faces of the first `people` persons on eigenfaces 1 and 2."""
    W = rec.transform(X, k=2)
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(np.unique(y)[:people]):
        m = y == c
        ax.scatter(W[m, 0], W[m, 1], s=30, color=cmap(i), label="s%02d" % (c + 1))
    ax.set_xlabel("weight on eigenface 1"); ax.set_ylabel("weight on eigenface 2")
    ax.set_title("faces of %d people in the first 2 eigenface dimensions" % people)
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_matches(Xte, yte, Xtr, pred, nn, dist, names_te, names_tr, path, n=N_MATCHES):
    """First n correct and n wrong test faces next to their nearest training face."""
    right = np.where(pred == yte)[0][:n]
    wrong = np.where(pred != yte)[0][:n]
    fig, ax = plt.subplots(4, n, figsize=(2.2 * n, 9.4))
    for row, (ids, tag) in enumerate([(right, "correct"), (wrong, "wrong")]):
        for j in range(n):
            a1, a2 = ax[2 * row, j], ax[2 * row + 1, j]
            a1.axis("off"); a2.axis("off")
            if j >= len(ids):
                continue
            i = ids[j]
            a1.imshow(Xte[i], cmap="gray"); a1.set_title("test " + names_te[i], fontsize=9)
            a2.imshow(Xtr[nn[i]], cmap="gray")
            a2.set_title("%s: %s\nd = %.1f" % (tag, names_tr[nn[i]], dist[i]), fontsize=9,
                         color="green" if tag == "correct" else "red")
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close()


# ------------------------------------------------------------- main steps
def load_without_duplicates():
    """Load faces_dataset.npz and drop exact duplicate photos.

    Returns:
        dict with X (n, H, W), y (n,), nm (n,) short names, idx_all (n,)
        indices into faces_dataset.npz, dups (pairs) and names (all 750).
    """
    d = np.load(DATA)
    faces, labels = d["faces"], d["labels"]
    names = np.array([short(p) for p in d["paths"]])
    keys = {k: d[k] for k in d.files}
    dups = find_duplicates(faces)
    keep = np.ones(len(faces), bool)
    for a, b in dups:
        keep[b] = False
        print("duplicate photo removed: %s (= %s)" % (names[b], names[a]))
    return dict(X=faces[keep], y=labels[keep], nm=names[keep],
                idx_all=np.where(keep)[0], dups=dups, names=names, npz=keys)


# --------------------------------------------------------------- alignment
def load_grays(paths):
    """Grayscale photo for every stored dataset path."""
    return [D.to_gray(D.load_image(D.resolve_dataset_path(p))) for p in paths]


def aligned_split(grays, boxes, tr, te):
    """Fit a FaceAligner on the training photos only, align the test photos
    to it, and re-crop. grays / boxes are indexed like tr / te.

    Returns:
        (aligner, Xtr, Xte, train_boxes, test_boxes)
    """
    al = FaceAligner().fit([grays[i] for i in tr], boxes[tr])
    te_boxes = np.array([al.align_box(grays[i], boxes[i]) for i in te]).reshape(-1, 4)
    Xtr = np.stack([D.crop_face(grays[i], b) for i, b in zip(tr, al.train_boxes_)])
    Xte = np.stack([D.crop_face(grays[i], b) for i, b in zip(te, te_boxes)])
    return al, Xtr, Xte, al.train_boxes_, te_boxes


def save_aligned_dataset(data, al, grays, tr, te, tr_boxes, te_boxes, Xtr, Xte):
    """faces_aligned.npz: every row of faces_dataset.npz, re-cropped from its
    aligned box (training rows: boxes from fit; test and removed-duplicate
    rows: aligned to the final template). Keys as in faces_dataset.npz, plus
    detector_boxes (the original boxes)."""
    npz, idx_all = data["npz"], data["idx_all"]
    faces = npz["faces"].copy()
    boxes = npz["boxes"].astype(np.float64).copy()
    faces[idx_all[tr]], boxes[idx_all[tr]] = Xtr, tr_boxes
    faces[idx_all[te]], boxes[idx_all[te]] = Xte, te_boxes
    for _, b in data["dups"]:                      # removed copies: align too, for display
        g = D.to_gray(D.load_image(D.resolve_dataset_path(npz["paths"][b])))
        boxes[b] = al.align_box(g, npz["boxes"][b])
        faces[b] = D.crop_face(g, boxes[b])
    out = dict(npz)
    out.update(faces=faces.astype(np.float32), boxes=np.round(boxes).astype(np.int64),
               detector_boxes=npz["boxes"])
    np.savez_compressed(ALIGNED, **out)


def evaluate_test(rec, Xte, yte):
    """Predictions, distances and accuracy-vs-k of `rec` on the test set."""
    Dm = rec.distances(Xte)
    pred, nn_dist, nn = rec.predict_from_distances(Dm)
    ks_all = np.arange(1, len(rec.eigenvalues_) + 1)
    return dict(pred=pred, nn_dist=nn_dist, Dm=Dm, nn=nn,
                acc=float(np.mean(pred == yte)),
                ks_all=ks_all, test_acc_all=accuracy_vs_k(rec, Xte, yte, ks_all))


def random_split_stability(X, y, main_acc, main_k, grays=None, boxes=None):
    """Repeat the full protocol (choose k on validation splits of the training
    set, fit, test once) for seeds SEED..SEED+N_RANDOM_SPLITS-1. The main
    split (seed SEED) was already run, so its accuracy and k are passed in.

    Returns:
        (accs, ks): test accuracy and chosen k of every split.
    """
    accs, ks = [main_acc], [main_k]
    for s in range(SEED + 1, SEED + N_RANDOM_SPLITS):
        tr, te = train_test_split_per_class(y, n_train=N_TRAIN, seed=s)
        if grays is not None:                      # re-fit the aligner on this split's training photos
            _, Xtr, Xte, _, _ = aligned_split(grays, boxes, tr, te)
        else:
            Xtr, Xte = X[tr], X[te]
        k = select_k(Xtr, y[tr])[0]
        accs.append(EigenfaceRecognizer(n_components=k).fit(Xtr, y[tr]).score(Xte, y[te]))
        ks.append(k)
        print("  stability split %d: %.1f%% (k=%d)" % (s, 100 * accs[-1], k), flush=True)
    return np.array(accs), np.array(ks)


def save_arrays(data, tr, te, rec, ev, k_sel, ks, val_mean, val_std):
    """Write split.npz, eigenface_model.npz and recognition_results.npz."""
    idx_all, y = data["idx_all"], data["y"]
    np.savez_compressed(os.path.join(OUT, "split.npz"),
                        train_idx=idx_all[tr], test_idx=idx_all[te],
                        removed_duplicates=np.array([b for _, b in data["dups"]], dtype=int))
    rec.save(os.path.join(OUT, "eigenface_model.npz"))
    np.savez_compressed(
        os.path.join(OUT, "recognition_results.npz"),
        k=k_sel,
        train_idx=idx_all[tr], test_idx=idx_all[te],          # into faces_dataset.npz
        train_labels=y[tr], test_labels=y[te],
        distances=ev["Dm"].astype(np.float32),                # (n_test, n_train)
        class_distances=rec.class_distances(Dm=ev["Dm"]).astype(np.float32),  # (n_test, n_people)
        classes=rec.classes_,
        pred=ev["pred"], nn_dist=ev["nn_dist"], nn_index=ev["nn"],
        ks=ev["ks_all"], test_acc_vs_k=ev["test_acc_all"],
        val_ks=ks, val_acc_mean=val_mean, val_acc_std=val_std)


def save_figures(data, tr, te, rec, ev, k_sel, ks, val_mean, val_std):
    """Write all figures into output/pca/figures/."""
    X, y, nm = data["X"], data["y"], data["nm"]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    fig_eigenfaces(rec, os.path.join(FIG, "eigenfaces.png"))
    fig_variance(rec, k_sel, os.path.join(FIG, "explained_variance.png"))
    pick = [0, len(te) // 2, len(te) - 1]
    fig_reconstruction(rec, Xte[pick], nm[te][pick], os.path.join(FIG, "reconstruction.png"))
    fig_accuracy(ks, val_mean, val_std, ev["test_acc_all"][:len(ks)], k_sel,
                 os.path.join(FIG, "accuracy_vs_k.png"))
    fig_projection(rec, Xtr, ytr, os.path.join(FIG, "projection_2d.png"))
    fig_matches(Xte, yte, Xtr, ev["pred"], ev["nn"], ev["nn_dist"], nm[te], nm[tr],
                os.path.join(FIG, "example_matches.png"))


def _mean_or_nan(a):
    """Mean of a, NaN (without a RuntimeWarning) if a is empty."""
    return float(a.mean()) if a.size else float("nan")


def summary_lines(data, tr, te, rec, ev, k_sel, val_mean, seed_acc, seed_k, skip_acc,
                  det_ref=None):
    """Lines of summary.txt."""
    names, dups, y = data["names"], data["dups"], data["y"]
    cum = np.cumsum(rec.explained_variance_ratio_)
    yte, pred, nn_dist = y[te], ev["pred"], ev["nn_dist"]
    ok = pred == yte
    acc_all, ks_all = ev["test_acc_all"], ev["ks_all"]
    k95 = k_for_variance(rec.explained_variance_ratio_, 0.95)
    return [
        "PCA / Eigenfaces recognition - summary",
        "======================================",
        "duplicates removed      : %s" % ", ".join("%s (= %s)" % (names[b], names[a]) for a, b in dups),
        "faces used              : %d (%d people)" % (len(y), len(np.unique(y))),
        "crops                   : %s" % ("detector boxes fine-aligned to a mean-face template "
                                          "(align.py, template from training photos)"
                                          if ALIGN else "detector boxes (no alignment)"),
        "train / test            : %d / %d  (%d per person train, seed %d)"
        % (len(tr), len(te), N_TRAIN, SEED),
        "L = A A^T               : %d x %d  ->  %d non-zero eigenvalues"
        % (len(tr), len(tr), len(rec.eigenvalues_)),
        "k for 90/95/99%% var     : %d / %d / %d" % tuple(k_for_variance(rec.explained_variance_ratio_, v) for v in VAR_LEVELS),
        "chosen k (validation)   : %d  (%.1f%% of variance, val. acc %.1f%%)"
        % (k_sel, 100 * cum[k_sel - 1], 100 * val_mean.max()),
        "TEST ACCURACY (rank-1)  : %.1f%%  (%d / %d)" % (100 * ev["acc"], ok.sum(), len(yte)),
        "test acc at k(95%% var)  : %.1f%%  (k = %d)" % (100 * acc_all[k95 - 1], k95),
        "best test acc any k     : %.1f%%  at k = %d  (not used to choose k)"
        % (100 * acc_all.max(), ks_all[acc_all.argmax()]),
        "%d random splits        : %.1f%% +- %.1f%%  (min %.1f, max %.1f; k re-chosen "
        "per split: %d..%d)"
        % (N_RANDOM_SPLITS, 100 * seed_acc.mean(), 100 * seed_acc.std(), 100 * seed_acc.min(),
           100 * seed_acc.max(), seed_k.min(), seed_k.max()),
        "drop first s eigenfaces : " + ", ".join("s=%d: %.1f%%" % (s, 100 * a) for s, a in skip_acc.items()),
        "nn distance, correct    : mean %.1f" % _mean_or_nan(nn_dist[ok]),
        "nn distance, wrong      : mean %.1f" % _mean_or_nan(nn_dist[~ok]),
    ] + ([] if det_ref is None else [
        "without alignment       : %.1f%%  (k = %d, same split, plain detector crops)" % det_ref])


def main():
    """Run the full Member 2 experiment and write output/pca/."""
    os.makedirs(FIG, exist_ok=True)

    # 1. data without exact duplicate photos
    data = load_without_duplicates()
    X, y = data["X"], data["y"]

    # 2. split 10 / rest per person
    tr, te = train_test_split_per_class(y, n_train=N_TRAIN, seed=SEED)
    ytr, yte = y[tr], y[te]
    print("train: %d faces, test: %d faces, %d people" % (len(tr), len(te), len(np.unique(y))))

    # 2b. fine alignment: template from the training photos only
    grays = boxes = det_ref = None
    if not ALIGN:                                  # stale aligned files would not match this model
        for f in (ALIGNED, os.path.join(OUT, "aligner.npz")):
            if os.path.exists(f):
                os.remove(f)
    if ALIGN:
        print("aligning faces (template from training photos) ...", flush=True)
        boxes = data["npz"]["boxes"][data["idx_all"]].astype(np.float64)
        grays = load_grays(data["npz"]["paths"][data["idx_all"]])
        al, Xtr_a, Xte_a, tr_boxes, te_boxes = aligned_split(grays, boxes, tr, te)
        k_det = select_k(X[tr], ytr)[0]
        det_ref = (100 * EigenfaceRecognizer(n_components=k_det).fit(X[tr], ytr).score(X[te], yte), k_det)
        X = X.copy()
        X[tr], X[te] = Xtr_a, Xte_a
        data["X"] = X
        al.save(os.path.join(OUT, "aligner.npz"))
        save_aligned_dataset(data, al, grays, tr, te, tr_boxes, te_boxes, Xtr_a, Xte_a)
        print("saved", ALIGNED)
    Xtr, Xte = X[tr], X[te]

    # 3. choose k on validation splits of the training set
    k_sel, ks, val_mean, val_std = select_k(Xtr, ytr)
    print("chosen k = %d (validation accuracy %.1f%%)" % (k_sel, 100 * val_mean.max()))

    # 4. fit on all training faces, evaluate once on the test set
    rec = EigenfaceRecognizer(n_components=k_sel).fit(Xtr, ytr)
    print("eigenvalues computed: %d x %d matrix L -> %d non-zero"
          % (len(tr), len(tr), len(rec.eigenvalues_)))
    ev = evaluate_test(rec, Xte, yte)
    print("test accuracy at k = %d: %.1f%% (%d / %d)"
          % (k_sel, 100 * ev["acc"], (ev["pred"] == yte).sum(), len(yte)))

    # 5. report-only extras: stability over random splits, skipping eigenfaces
    seed_acc, seed_k = random_split_stability(X, y, ev["acc"], k_sel, grays, boxes)
    skip_acc = {s: EigenfaceRecognizer(n_components=k_sel, skip=s).fit(Xtr, ytr).score(Xte, yte)
                for s in SKIPS}

    # 6. save arrays, figures and the summary
    save_arrays(data, tr, te, rec, ev, k_sel, ks, val_mean, val_std)
    save_figures(data, tr, te, rec, ev, k_sel, ks, val_mean, val_std)
    txt = "\n".join(summary_lines(data, tr, te, rec, ev, k_sel, val_mean,
                                  seed_acc, seed_k, skip_acc, det_ref))
    print(txt)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print("saved results and figures in", OUT)


if __name__ == "__main__":
    main()
