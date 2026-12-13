"""
run_detection.py  -  Member 1 driver script.

    python run_detection.py

1. Learns the face templates from the dataset (only if
   templates/face_model.npz does not exist yet; delete it to re-learn).
2. Detects + crops every face in "Georgia dataset" -> 100x100 normalised
   grayscale faces.
3. Saves
     output/faces/sXX/NN.png       every cropped face (for viewing)
     output/faces_dataset.npz      faces (N,100,100) float32, labels (N,),
                                   paths, boxes (N,4) x,y,w,h, methods
                                   -> input for pca_recognizer.py (Member 2)
     output/figures/*.png          pipeline stages, detections, crops,
                                   learned templates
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


def hog_picture(T, px=16):
    """Draw an edge template: in every cell one line per edge direction,
    brighter = that edge is expected there."""
    th, tw, nb = T.shape
    out = np.zeros((th * px, tw * px))
    yy, xx = np.mgrid[0:px, 0:px] - (px - 1) / 2.0
    w = np.maximum(T, 0) / (np.maximum(T, 0).max() + 1e-12)
    for k in range(nb):
        a = (k + 0.5) * np.pi / nb + np.pi / 2       # edge runs across the gradient
        line = (np.abs(-np.sin(a) * xx + np.cos(a) * yy) < 0.8).astype(float)
        out += np.kron(w[..., k], line)
    return out


def fig_templates(det, path):
    """Hand-drawn start face, learned mean face, learned edge templates."""
    panels = [(D.synthetic_face(), "hand-drawn start"),
              (det.mean_face, "learned mean face\n(brightness)")]
    for i, T in enumerate(det.templates):
        panels.append((hog_picture(T), "edge template %d of %d" % (i + 1, len(det.templates))))
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for a, (im, t) in zip(ax, panels):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_pipeline(path, det, out_path):
    """All stages for one image."""
    img = D.load_image(path)
    H, W = img.shape[:2]
    small = D.cv2.resize(img, (W // 4, H // 4), interpolation=D.cv2.INTER_AREA)
    raw = D.skin_mask(small)
    regions, labels, cleaned = D.skin_regions(img)
    box, info = det.detect(img)
    colors = np.random.default_rng(1).integers(40, 255, size=(labels.max() + 1, 3))
    colors[0] = 0
    comp = D.cv2.resize(colors[labels].astype(np.uint8), (W, H),
                        interpolation=D.cv2.INTER_NEAREST)
    for r in regions:
        comp = D.draw_box(comp, r["box"], (0, 255, 0) if r["face_like"] else (255, 0, 0), 3)
    panels = [(img, "input"), (raw, "skin mask (YCrCb + HSV)"),
              (cleaned, "opening + closing"),
              (comp, "connected components\n(green = face-like box)"),
              (D.draw_box(img, box) if box else img, "detection (%s)" % info["method"]),
              (D.crop_face(img, box) if box else np.zeros(D.FACE_SIZE),
               "100x100 normalised crop")]
    fig, ax = plt.subplots(1, 6, figsize=(20, 3.8))
    for a, (im, t) in zip(ax, panels):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()


def fig_examples(res, out_path, n=24, seed=0):
    """Random detections with their boxes."""
    idx = np.random.default_rng(seed).choice(len(res["paths"]), size=n, replace=False)
    fig, ax = plt.subplots(n // 6, 6, figsize=(18, n // 6 * 2.4))
    for a, i in zip(ax.ravel(), idx):
        p = res["paths"][i]
        a.imshow(D.draw_box(D.load_image(p), res["boxes"][i], thickness=5))
        a.set_title("%s/%s" % (os.path.basename(os.path.dirname(p)), os.path.basename(p)),
                    fontsize=8)
        a.axis("off")
    plt.tight_layout(); plt.savefig(out_path, dpi=110); plt.close()


def fig_crops(res, out_path, people=8):
    """All 15 crops of the first few people (one row per person)."""
    fig, ax = plt.subplots(people, 15, figsize=(15, people * 1.1))
    for s in range(people):
        ids = np.where(res["labels"] == s)[0][:15]
        for j in range(15):
            ax[s, j].axis("off")
            if j < len(ids):
                ax[s, j].imshow(res["faces"][ids[j]], cmap="gray")
    plt.tight_layout(); plt.savefig(out_path, dpi=110); plt.close()


def main():
    os.makedirs(FIG, exist_ok=True)
    items = D.list_dataset(DATA)
    print("dataset: %d images, %d people" % (len(items), len(set(l for _, l in items))))

    if not os.path.exists(D.DEFAULT_MODEL):
        print("learning the face templates (no labels used) ...")
        D.learn_templates([p for p, _ in items
                           if int(os.path.basename(p)[:2]) in (1, 4, 7, 10, 13)])
    det = D.FaceDetector()

    t = time.time()
    res = D.process_dataset(DATA, det, out_dir=os.path.join(OUT, "faces"))
    print("detection done in %.1f s" % (time.time() - t))
    np.savez_compressed(os.path.join(OUT, "faces_dataset.npz"),
                        faces=res["faces"], labels=res["labels"],
                        paths=np.array(res["paths"]), boxes=res["boxes"],
                        methods=np.array(res["methods"]))
    print("faces found: %d / %d" % (len(res["paths"]), len(items)))
    for p in res["missed"]:
        print("  no face found (left out):", p)

    fig_templates(det, os.path.join(FIG, "detector_model.png"))
    fig_pipeline(os.path.join(DATA, "s01", "01.jpg"), det, os.path.join(FIG, "pipeline_s01_01.png"))
    fig_pipeline(os.path.join(DATA, "s20", "09.jpg"), det, os.path.join(FIG, "pipeline_s20_09.png"))
    fig_examples(res, os.path.join(FIG, "detections_examples.png"))
    fig_crops(res, os.path.join(FIG, "cropped_faces.png"))
    print("saved:", os.path.join(OUT, "faces_dataset.npz"), "and figures in", FIG)


if __name__ == "__main__":
    main()
