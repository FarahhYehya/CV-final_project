"""
run_detection.py  -  Member 1 driver script.

    python run_detection.py

1. Learns, from the images themselves and without any labels (only if the
   files in templates/ do not exist yet; delete them to re-learn):
     templates/face_model.npz  3 edge-direction (HOG) templates = main cue,
                               + mean-face brightness template (NCC)
     templates/skin_model.npz  Bayes skin colour model (for comparison only)
2. Detects + crops every face in "Georgia dataset" -> 100x100 normalised grayscale.
3. Saves
     output/faces/sXX/NN.png       cropped faces (for viewing)
     output/faces_dataset.npz      faces (N,100,100) float32, labels (N,),
                                   paths, boxes (N,4) x,y,w,h, methods
                                   -> input for pca_recognizer.py (Member 2)
     output/figures/*.png          figures: pipeline stages, detections,
                                   crops, learned templates
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import detector as D

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Georgia dataset")
OUT = os.path.join(ROOT, "output")
FIG = os.path.join(OUT, "figures")


def fig_pipeline(path, det, out_path):
    """All stages of the colour pipeline for one image."""
    img = D.load_image(path)
    small = D.downsample(img, det.f)
    raw = D.skin_mask(small, det.skin_model)
    opened = D.opening(raw, 3)
    cleaned = D.closing(opened, 5)
    labels, _ = D.connected_components(cleaned)
    box, info = det.detect(img)
    found = box is not None
    face = D.crop_face(img, box) if found else np.zeros(D.FACE_SIZE)

    rng = np.random.default_rng(1)
    colors = rng.integers(40, 255, size=(labels.max() + 1, 3)); colors[0] = 0

    skin_title = ("skin mask (Bayes MAP)" if det.skin_model is not None
                  else "skin mask (YCbCr & HSV)")
    panels = [(img, "input"), (raw, skin_title),
              (cleaned, "opening + closing"), (colors[labels].astype(np.uint8),
                                               "connected components"),
              (D.draw_box(img, box) if found else img,
               "detection (%s)" % info["method"]),
              (face, "100x100 normalised crop" if found else "no face found")]
    fig, ax = plt.subplots(1, 6, figsize=(20, 3.6))
    for a, (im, t) in zip(ax, panels):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()


def fig_examples(res, out_path, n=24, seed=0):
    """Grid of random detections with bounding boxes."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(res["paths"]), size=n, replace=False)
    cols = 6
    fig, ax = plt.subplots(n // cols, cols, figsize=(cols * 3, n // cols * 2.4))
    for a, i in zip(ax.ravel(), idx):
        img = D.load_image(res["paths"][i])
        a.imshow(D.draw_box(img, tuple(res["boxes"][i]), thickness=5))
        a.set_title("%s/%s  [%s]" % (os.path.basename(os.path.dirname(res["paths"][i])),
                                    os.path.basename(res["paths"][i]),
                                    res["methods"][i]), fontsize=8)
        a.axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=110); plt.close()


def fig_crops(res, out_path, subjects=8):
    """All 15 crops for the first few subjects (one row per subject)."""
    fig, ax = plt.subplots(subjects, 15, figsize=(15, subjects * 1.1))
    for s in range(subjects):
        ids = np.where(res["labels"] == s)[0][:15]
        for j in range(15):
            a = ax[s, j]; a.axis("off")
            if j < len(ids):
                a.imshow(res["faces"][ids[j]], cmap="gray")
    plt.tight_layout(); plt.savefig(out_path, dpi=110); plt.close()


def hog_picture(T, px=16):
    """Draw a HOG template: in each cell, a line per orientation, brightness =
    how much that edge direction is expected there (positive weights only)."""
    th, tw, nb = T.shape
    out = np.zeros((th * px, tw * px))
    yy, xx = np.mgrid[0:px, 0:px] - (px - 1) / 2.0
    w = np.maximum(T, 0); w = w / (w.max() + 1e-12)
    for k in range(nb):
        # gradient direction k -> the edge itself runs perpendicular to it
        a = (k + 0.5) * np.pi / nb + np.pi / 2
        line = (np.abs(-np.sin(a) * xx + np.cos(a) * yy) < 0.8).astype(float)
        out += np.kron(w[..., k], line)
    return out


def fig_model(model, out_path):
    """Learned templates: synthetic start, mean face, edge (HOG) template."""
    panels = [(D.synthetic_template(), "synthetic start"),
              (model.template, "learned mean face\n(brightness)")]
    if model.hog is not None:
        Ts = model.hog[None] if model.hog.ndim == 3 else model.hog
        for i, T in enumerate(Ts):
            panels.append((hog_picture(T), "edge template %d of %d\n(HOG, main cue)"
                           % (i + 1, len(Ts))))
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for a, (im, t) in zip(ax, panels):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=110); plt.close()


def fig_skin_compare(path, skin_model, out_path):
    """Fixed-threshold skin rule vs learned Bayes/MAP skin model."""
    img = D.load_image(path)
    small = D.downsample(img, 4)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    ax[0].imshow(img); ax[0].set_title("input")
    ax[1].imshow(D.skin_mask(small), cmap="gray"); ax[1].set_title("fixed YCbCr/HSV thresholds")
    if skin_model is not None:
        ax[2].imshow(skin_model.posterior(small), cmap="gray", vmin=0, vmax=1)
        ax[2].set_title("Bayes posterior P(skin | colour)")
        ax[3].imshow(skin_model.predict(small), cmap="gray")
        ax[3].set_title("MAP decision (posterior > 0.5)")
    for a in ax:
        a.axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=110); plt.close()


def main():
    os.makedirs(FIG, exist_ok=True)
    items = D.list_dataset(DATA)
    print("dataset: %d images, %d subjects" % (len(items), len(set(l for _, l in items))))

    boot = [p for p, _ in items if int(os.path.basename(p)[:2]) in (1, 4, 7, 10, 13)]
    if not os.path.exists(D.DEFAULT_MODEL):
        print("learning detector face model (no labels used) ...")
        D.bootstrap_face_model(boot, iterations=3)
    if not os.path.exists(D.DEFAULT_SKIN_MODEL):
        print("learning Bayes skin model (self-labelled pixels) ...")
        D.learn_skin_model(boot)
    # Fixed YCbCr/HSV skin thresholds are used for detection: on this dataset
    # they gave fewer bad crops than the Bayes model (which is kept for the
    # comparison figure; use FaceDetector(skin_model="default") to try it).
    det = D.FaceDetector()

    t = time.time()
    res = D.process_dataset(DATA, det, out_dir=os.path.join(OUT, "faces"))
    print("detection done in %.1f s" % (time.time() - t))

    np.savez_compressed(os.path.join(OUT, "faces_dataset.npz"),
                        faces=res["faces"], labels=res["labels"],
                        paths=np.array(res["paths"]), boxes=res["boxes"],
                        methods=np.array(res["methods"]))

    methods, counts = np.unique(res["methods"], return_counts=True)
    print("faces found: %d / %d" % (len(res["paths"]), len(res["paths"]) + len(res["missed"])))
    print("detection method used:", dict(zip(methods.tolist(), counts.tolist())))
    for p in res["missed"]:
        print("  no face found (left out):", p)

    fig_model(det.model, os.path.join(FIG, "detector_model.png"))
    fig_pipeline(os.path.join(DATA, "s01", "01.jpg"), det,
                 os.path.join(FIG, "pipeline_s01_01.png"))
    fig_pipeline(os.path.join(DATA, "s20", "09.jpg"), det,
                 os.path.join(FIG, "pipeline_s20_09.png"))
    fig_skin_compare(os.path.join(DATA, "s01", "01.jpg"), D.load_skin_model(),
                     os.path.join(FIG, "skin_threshold_vs_bayes.png"))
    fig_examples(res, os.path.join(FIG, "detections_examples.png"))
    fig_crops(res, os.path.join(FIG, "cropped_faces.png"))
    print("saved:", os.path.join(OUT, "faces_dataset.npz"), "and figures in", FIG)


if __name__ == "__main__":
    main()
