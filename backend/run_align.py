"""
run_align.py  -  Member 2 experiment: does fine alignment of the detector's
boxes (align.py) improve eigenface recognition?

    python run_align.py          # ~8 min

Input : output/faces_dataset.npz (boxes + paths), Georgia dataset photos
Output: output/align/
          summary.txt                  numbers for the report
          aligner_seed0.npz            aligner fitted on the seed-0 training photos
          results.npz                  per-split accuracies and chosen k
          figures/alignment_examples.png  detector crop vs aligned crop
          figures/mean_face_before_after.png

Protocol (same as run_pca.py, applied to both crop types on the SAME splits)
--------
* Duplicate photos removed; split 10 train / rest test per person.
* The alignment template is learned from the TRAINING photos of the split
  only; test photos are then aligned to that template. No labels are used.
* k is chosen on 5 validation splits inside the training set (run_pca.select_k),
  then the test set is used once.
* Repeated on 10 random splits (seeds 0..9).
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import detector as D
from align import FaceAligner
from pca_recognizer import EigenfaceRecognizer, train_test_split_per_class
from run_pca import find_duplicates, select_k, short

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "output", "faces_dataset.npz")
OUT = os.path.join(ROOT, "output", "align")
FIG = os.path.join(OUT, "figures")

N_TRAIN = 10
SEEDS = range(10)


def evaluate(Xtr, ytr, Xte, yte):
    """k chosen on validation inside training, then test accuracy once."""
    k, _, _, _ = select_k(Xtr, ytr)
    rec = EigenfaceRecognizer(n_components=k).fit(Xtr, ytr)
    pred, _ = rec.predict(Xte)
    return float(np.mean(pred == yte)), k, pred


def fig_examples(raw, ali, names, tags, path):
    n = len(raw)
    fig, ax = plt.subplots(2, n, figsize=(2 * n, 4.8))
    for j in range(n):
        ax[0, j].imshow(raw[j], cmap="gray")
        ax[0, j].set_title("%s\n%s" % (names[j], tags[j]), fontsize=9,
                           color="green" if tags[j].startswith("fixed") else "red")
        ax[1, j].imshow(ali[j], cmap="gray")
        ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[0, 0].set_ylabel("detector"); ax[1, 0].set_ylabel("aligned")
    fig.text(0.005, 0.73, "detector\ncrop", fontsize=10, va="center")
    fig.text(0.005, 0.27, "aligned\ncrop", fontsize=10, va="center")
    plt.tight_layout(rect=(0.04, 0, 1, 1)); plt.savefig(path, dpi=100); plt.close()


def fig_means(raw, ali, path):
    fig, ax = plt.subplots(1, 2, figsize=(6, 3.4))
    for a, F, t in [(ax[0], raw, "mean of detector crops"), (ax[1], ali, "mean of aligned crops")]:
        a.imshow(F.mean(0), cmap="gray"); a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def main():
    os.makedirs(FIG, exist_ok=True)
    d = np.load(DATA)
    faces, labels, boxes = d["faces"], d["labels"], d["boxes"].astype(np.float64)
    names = np.array([short(p) for p in d["paths"]])
    keep = np.ones(len(faces), bool)
    for _, b in find_duplicates(faces):
        keep[b] = False
    faces, y, boxes, names, paths = faces[keep], labels[keep], boxes[keep], names[keep], d["paths"][keep]
    grays = [D.to_gray(D.load_image(D.resolve_dataset_path(p))) for p in paths]
    print("loaded %d photos" % len(grays))

    acc_raw, acc_ali, k_raw, k_ali, moved = [], [], [], [], []
    for seed in SEEDS:
        t = time.time()
        tr, te = train_test_split_per_class(y, n_train=N_TRAIN, seed=seed)
        al = FaceAligner().fit([grays[i] for i in tr], boxes[tr])
        te_boxes = np.array([al.align_box(grays[i], boxes[i]) for i in te])
        Xtr = np.stack([D.crop_face(grays[i], b) for i, b in zip(tr, al.train_boxes_)])
        Xte = np.stack([D.crop_face(grays[i], b) for i, b in zip(te, te_boxes)])

        a0, k0, p0 = evaluate(faces[tr], y[tr], faces[te], y[te])
        a1, k1, p1 = evaluate(Xtr, y[tr], Xte, y[te])
        acc_raw.append(a0); acc_ali.append(a1); k_raw.append(k0); k_ali.append(k1)
        all_new = np.concatenate([al.train_boxes_, te_boxes])
        all_old = np.concatenate([boxes[tr], boxes[te]])
        moved.append(np.abs(all_new - all_old).max(1) / all_old[:, 2])
        print("split %d: detector %.1f%% (k=%d)  aligned %.1f%% (k=%d)   %.0fs"
              % (seed, 100 * a0, k0, 100 * a1, k1, time.time() - t), flush=True)

        if seed == 0:
            al.save(os.path.join(OUT, "aligner_seed0.npz"))
            fixed = np.where((p0 != y[te]) & (p1 == y[te]))[0]
            broke = np.where((p0 == y[te]) & (p1 != y[te]))[0]
            show = np.concatenate([fixed[:6], broke[:2]])
            tags = ["fixed by alignment"] * len(fixed[:6]) + ["broken by alignment"] * len(broke[:2])
            fig_examples(faces[te][show], Xte[show], names[te][show], tags,
                         os.path.join(FIG, "alignment_examples.png"))
            fig_means(faces[tr], Xtr, os.path.join(FIG, "mean_face_before_after.png"))
            seed0 = (a0, a1, k0, k1, len(fixed), len(broke), len(te))

    acc_raw, acc_ali = np.array(acc_raw), np.array(acc_ali)
    moved = np.concatenate(moved)
    gain = acc_ali - acc_raw
    np.savez_compressed(os.path.join(OUT, "results.npz"), seeds=np.array(list(SEEDS)),
                        acc_detector=acc_raw, acc_aligned=acc_ali,
                        k_detector=np.array(k_raw), k_aligned=np.array(k_ali))
    a0, a1, k0, k1, nf, nb, nte = seed0
    lines = [
        "Fine alignment before PCA - summary",
        "===================================",
        "template learned from training photos only; k chosen on validation",
        "seed-0 split      : detector %.1f%% (k=%d)  ->  aligned %.1f%% (k=%d)"
        % (100 * a0, k0, 100 * a1, k1),
        "                    %d test faces fixed, %d broken (of %d)" % (nf, nb, nte),
        "10 random splits  : detector %.1f%% +- %.1f   aligned %.1f%% +- %.1f"
        % (100 * acc_raw.mean(), 100 * acc_raw.std(), 100 * acc_ali.mean(), 100 * acc_ali.std()),
        "gain per split    : mean +%.1f points (min %+.1f, max %+.1f), better on %d / %d splits"
        % (100 * gain.mean(), 100 * gain.min(), 100 * gain.max(), (gain > 0).sum(), len(gain)),
        "box change        : median %.1f%% of box width, 90th percentile %.1f%%"
        % (100 * np.median(moved), 100 * np.percentile(moved, 90)),
    ]
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
