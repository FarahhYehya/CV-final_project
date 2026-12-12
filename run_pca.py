"""
run_pca.py  -  Member 2 driver script: PCA / Eigenfaces recognition.

    python run_pca.py

Input : output/faces_dataset.npz        (from run_detection.py, Member 1)
Output: output/pca/
          split.npz                     train / test indices into faces_dataset.npz
          eigenface_model.npz           the fitted recognizer (EigenfaceRecognizer.load)
          recognition_results.npz       distances + predictions -> input for Member 3
          summary.txt                   numbers for the report
          figures/*.png                 mean face, eigenfaces, variance, reconstruction,
                                        accuracy vs k, 2-D projection, example matches

Protocol
--------
* Exact duplicate photos are removed first (s19/14 = s19/08, s19/15 = s19/11
  in the Georgia Tech set), so a test photo can never have its own copy in training.
* Split per person, seed 0: 10 photos train, the rest (5; 3 for s19) test.
* k is chosen WITHOUT looking at the test set: the training photos of each
  person are split again 7 train / 3 validation (5 different random splits),
  and the k with the best mean validation accuracy is used.
* The test set is then used once, at that k. The test-accuracy-vs-k curve is
  also plotted, for the report only.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pca_recognizer import (EigenfaceRecognizer, train_test_split_per_class,
                            pairwise_euclidean)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "output", "faces_dataset.npz")
OUT = os.path.join(ROOT, "output", "pca")
FIG = os.path.join(OUT, "figures")

N_TRAIN = 10          # photos per person used for training
SEED = 0
K_MAX = 200           # largest k tried when choosing k
VAL_SPLITS = 5        # random train/validation splits used to choose k
SHAPE = (100, 100)


def short(p):
    """'.../s19/08.jpg' -> 's19/08'"""
    p = str(p).replace("\\", "/")
    return "/".join(p.split("/")[-2:]).rsplit(".", 1)[0]


def find_duplicates(X):
    """Indices of faces that are exact copies of an earlier face."""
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
    """Rank-1 accuracy for each k, using one fit (only the columns change)."""
    W_all = (X.reshape(len(X), -1).astype(np.float64) - rec.mean_) @ rec.eigenfaces_
    T_all = rec.train_weights_
    acc = []
    for k in ks:
        D = pairwise_euclidean(W_all[:, :k], T_all[:, :k])
        acc.append(np.mean(rec.train_labels_[D.argmin(1)] == y))
    return np.array(acc)


def choose_k(X, y, ks):
    """Mean validation accuracy for each k, over VAL_SPLITS splits of the
    training photos (7 train / 3 validation per person)."""
    accs = []
    for s in range(VAL_SPLITS):
        tr, va = train_test_split_per_class(y, n_train=7, seed=100 + s)
        rec = EigenfaceRecognizer().fit(X[tr], y[tr])
        ks_ok = [k for k in ks if k <= len(rec.eigenvalues_)]
        accs.append(accuracy_vs_k(rec, X[va], y[va], ks_ok)[:len(ks)])
    accs = np.array(accs)
    return accs.mean(0), accs.std(0)


# ----------------------------------------------------------------- figures
def fig_eigenfaces(rec, path, n=15):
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
    r = rec.explained_variance_ratio_
    cum = np.cumsum(r)
    ks = np.arange(1, len(r) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ax[0].semilogy(ks, rec.eigenvalues_, lw=1.5)
    ax[0].set_xlabel("component index"); ax[0].set_ylabel("eigenvalue $\\lambda$ (log)")
    ax[0].set_title("eigenvalue spectrum (%d non-zero)" % len(r)); ax[0].grid(alpha=.3)
    ax[1].plot(ks, 100 * cum, lw=1.8)
    for v, c in [(0.90, "tab:orange"), (0.95, "tab:red"), (0.99, "tab:purple")]:
        k = int(np.searchsorted(cum, v) + 1)
        ax[1].axhline(100 * v, color=c, ls=":", lw=1)
        ax[1].plot(k, 100 * cum[k - 1], "o", color=c, label="%d%% at k = %d" % (100 * v, k))
    ax[1].axvline(k_sel, color="k", ls="--", lw=1,
                  label="chosen k = %d (%.1f%%)" % (k_sel, 100 * cum[k_sel - 1]))
    ax[1].set_xlabel("number of eigenfaces k"); ax[1].set_ylabel("cumulative variance (%)")
    ax[1].set_title("explained variance"); ax[1].legend(loc="lower right"); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_reconstruction(rec, faces, names, path, ks=(5, 10, 25, 50, 100, 200, 499)):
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
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(ks, 100 * val_mean, label="validation (inside training set, mean of %d splits)" % VAL_SPLITS)
    ax.fill_between(ks, 100 * (val_mean - val_std), 100 * (val_mean + val_std), alpha=.2)
    ax.plot(ks, 100 * test_acc, label="test set (for the report only)")
    ax.axvline(k_sel, color="k", ls="--", lw=1, label="chosen k = %d" % k_sel)
    ax.set_xscale("log"); ax.set_xlabel("number of eigenfaces k (log)")
    ax.set_ylabel("rank-1 accuracy (%)"); ax.set_title("recognition accuracy vs k")
    ax.grid(alpha=.3, which="both"); ax.legend()
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_projection(rec, X, y, path, people=8):
    W = (X.reshape(len(X), -1).astype(np.float64) - rec.mean_) @ rec.eigenfaces_[:, :2]
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(np.unique(y)[:people]):
        m = y == c
        ax.scatter(W[m, 0], W[m, 1], s=30, color=cmap(i), label="s%02d" % (c + 1))
    ax.set_xlabel("weight on eigenface 1"); ax.set_ylabel("weight on eigenface 2")
    ax.set_title("faces of %d people in the first 2 eigenface dimensions" % people)
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_matches(Xte, yte, Xtr, pred, nn, dist, names_te, names_tr, path, n=6):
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


# -------------------------------------------------------------------- main
def main():
    os.makedirs(FIG, exist_ok=True)
    d = np.load(DATA)
    faces, labels = d["faces"], d["labels"]
    names = np.array([short(p) for p in d["paths"]])

    # 1. remove exact duplicate photos
    dups = find_duplicates(faces)
    keep = np.ones(len(faces), bool)
    for a, b in dups:
        keep[b] = False
        print("duplicate photo removed: %s (= %s)" % (names[b], names[a]))
    idx_all = np.where(keep)[0]                 # indices into faces_dataset.npz
    X, y, nm = faces[keep], labels[keep], names[keep]

    # 2. split 10 / rest per person
    tr, te = train_test_split_per_class(y, n_train=N_TRAIN, seed=SEED)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    print("train: %d faces, test: %d faces, %d people" % (len(tr), len(te), len(np.unique(y))))

    # 3. choose k on validation splits of the training set
    ks = np.arange(1, K_MAX + 1)
    val_mean, val_std = choose_k(Xtr, ytr, ks)
    k_sel = int(ks[np.argmax(val_mean)])
    print("chosen k = %d (validation accuracy %.1f%%)" % (k_sel, 100 * val_mean.max()))

    # 4. fit on all training faces, evaluate once on the test set
    rec = EigenfaceRecognizer(n_components=k_sel).fit(Xtr, ytr)
    print("eigenvalues computed: %d x %d matrix L -> %d non-zero"
          % (len(tr), len(tr), len(rec.eigenvalues_)))
    pred, nn_dist = rec.predict(Xte)
    Dm = rec.distances(Xte)
    nn = Dm.argmin(1)
    acc = float(np.mean(pred == yte))
    cum = np.cumsum(rec.explained_variance_ratio_)
    print("test accuracy at k = %d: %.1f%% (%d / %d)" % (k_sel, 100 * acc, (pred == yte).sum(), len(yte)))

    ks_all = np.arange(1, len(rec.eigenvalues_) + 1)
    test_acc_all = accuracy_vs_k(rec, Xte, yte, ks_all)
    k95 = int(np.searchsorted(cum, 0.95) + 1)

    # accuracy over other random splits, same k (how stable is the number?)
    seed_acc = []
    for s in range(10):
        a_tr, a_te = train_test_split_per_class(y, n_train=N_TRAIN, seed=s)
        seed_acc.append(EigenfaceRecognizer(n_components=k_sel).fit(X[a_tr], y[a_tr])
                        .score(X[a_te], y[a_te]))
    seed_acc = np.array(seed_acc)

    # dropping the first eigenfaces (lighting) - comparison for the report
    skip_acc = {s: EigenfaceRecognizer(n_components=k_sel, skip=s).fit(Xtr, ytr).score(Xte, yte)
                for s in (0, 1, 2, 3)}

    # 5. save
    np.savez_compressed(os.path.join(OUT, "split.npz"),
                        train_idx=idx_all[tr], test_idx=idx_all[te],
                        removed_duplicates=np.array([b for _, b in dups], dtype=int))
    rec.save(os.path.join(OUT, "eigenface_model.npz"))
    np.savez_compressed(
        os.path.join(OUT, "recognition_results.npz"),
        k=k_sel,
        train_idx=idx_all[tr], test_idx=idx_all[te],          # into faces_dataset.npz
        train_labels=ytr, test_labels=yte,
        distances=Dm.astype(np.float32),                      # (n_test, n_train)
        class_distances=rec.class_distances(Xte).astype(np.float32),  # (n_test, 50)
        classes=rec.classes_,
        pred=pred, nn_dist=nn_dist, nn_index=nn,
        ks=ks_all, test_acc_vs_k=test_acc_all,
        val_ks=ks, val_acc_mean=val_mean, val_acc_std=val_std)

    # 6. figures
    fig_eigenfaces(rec, os.path.join(FIG, "eigenfaces.png"))
    fig_variance(rec, k_sel, os.path.join(FIG, "explained_variance.png"))
    pick = [0, len(te) // 2, len(te) - 1]
    fig_reconstruction(rec, Xte[pick], nm[te][pick], os.path.join(FIG, "reconstruction.png"))
    fig_accuracy(ks, val_mean, val_std, test_acc_all[:K_MAX], k_sel,
                 os.path.join(FIG, "accuracy_vs_k.png"))
    fig_projection(rec, Xtr, ytr, os.path.join(FIG, "projection_2d.png"))
    fig_matches(Xte, yte, Xtr, pred, nn, nn_dist, nm[te], nm[tr],
                os.path.join(FIG, "example_matches.png"))

    lines = [
        "PCA / Eigenfaces recognition - summary",
        "======================================",
        "duplicates removed      : %s" % ", ".join("%s (= %s)" % (names[b], names[a]) for a, b in dups),
        "faces used              : %d (%d people)" % (len(X), len(np.unique(y))),
        "train / test            : %d / %d  (10 per person train, seed %d)" % (len(tr), len(te), SEED),
        "L = A A^T               : %d x %d  ->  %d non-zero eigenvalues"
        % (len(tr), len(tr), len(rec.eigenvalues_)),
        "k for 90/95/99%% var     : %d / %d / %d" % tuple(int(np.searchsorted(cum, v) + 1)
                                                         for v in (.90, .95, .99)),
        "chosen k (validation)   : %d  (%.1f%% of variance, val. acc %.1f%%)"
        % (k_sel, 100 * cum[k_sel - 1], 100 * val_mean.max()),
        "TEST ACCURACY (rank-1)  : %.1f%%  (%d / %d)" % (100 * acc, (pred == yte).sum(), len(yte)),
        "test acc at k(95%% var)  : %.1f%%  (k = %d)" % (100 * test_acc_all[k95 - 1], k95),
        "best test acc any k     : %.1f%%  at k = %d  (not used to choose k)"
        % (100 * test_acc_all.max(), ks_all[test_acc_all.argmax()]),
        "10 random splits, k=%d  : %.1f%% +- %.1f%%  (min %.1f, max %.1f)"
        % (k_sel, 100 * seed_acc.mean(), 100 * seed_acc.std(), 100 * seed_acc.min(), 100 * seed_acc.max()),
        "drop first s eigenfaces : " + ", ".join("s=%d: %.1f%%" % (s, 100 * a) for s, a in skip_acc.items()),
        "nn distance, correct    : mean %.1f" % nn_dist[pred == yte].mean(),
        "nn distance, wrong      : mean %.1f" % nn_dist[pred != yte].mean(),
    ]
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print("saved results and figures in", OUT)


if __name__ == "__main__":
    main()
