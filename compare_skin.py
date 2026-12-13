"""
compare_skin.py  -  Bayes skin detection (lecture 7-8) vs the fixed colour
ranges used by detector.py.

    python compare_skin.py          (needs output/faces_dataset.npz)

1. Learns the Bayes skin model: skin / non-skin colour histograms from
   pixels inside / outside the faces found by detector.py on photos
   01, 04, 07, 10, 13 of every person (no hand labelling).
2. Saves output/figures/skin_fixed_vs_bayes.png: for a few photos, the
   fixed-range mask, the Bayes posterior P(skin | colour) and the Bayes
   MAP mask.

The detector keeps the fixed ranges: with Bayes as its skin step it found
the right face less often (see README, "Skin: fixed ranges vs Bayes").
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

import detector as D

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Georgia dataset")
FIG = os.path.join(ROOT, "output", "figures")


class BayesSkinModel:
    """
    Skin detection with Bayes' rule (lecture 7-8):

        P(skin | c) = P(c | skin) P(skin) / [P(c | skin) P(skin) + P(c | ~skin) P(~skin)]

    c = the pixel's RGB colour, quantised to `bins` levels per channel.
    P(c | skin) and P(c | ~skin) are the colour histograms of skin and
    non-skin training pixels, normalised to sum to 1 (+1 in every bin so
    unseen colours do not give 0). MAP decision: skin if
    P(skin | c) > P(~skin | c), i.e. posterior > 0.5.
    The prior P(skin) = 0.5 (domain knowledge: a person is in the photo).
    """

    def __init__(self, hist_skin, hist_non, bins=32, prior=0.5):
        self.bins, self.prior = bins, prior
        n = bins ** 3
        p_c_skin = (hist_skin + 1) / (hist_skin.sum() + n)       # likelihoods
        p_c_non = (hist_non + 1) / (hist_non.sum() + n)
        num = p_c_skin * prior
        self.posterior_table = num / (num + p_c_non * (1 - prior))   # P(skin | c)

    @staticmethod
    def colour_index(pixels, bins=32):
        """Histogram bin of every RGB colour."""
        q = np.asarray(pixels)[..., :3].astype(np.int64) * bins // 256
        return (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]

    @classmethod
    def fit(cls, skin_pixels, non_skin_pixels, bins=32, prior=0.5):
        """skin_pixels / non_skin_pixels: (N, 3) RGB arrays."""
        n = bins ** 3
        hs = np.bincount(cls.colour_index(skin_pixels, bins), minlength=n).astype(np.float64)
        hn = np.bincount(cls.colour_index(non_skin_pixels, bins), minlength=n).astype(np.float64)
        return cls(hs, hn, bins, prior)

    def posterior(self, img):
        """P(skin | colour) for every pixel."""
        return self.posterior_table[self.colour_index(img, self.bins)]

    def mask(self, img):
        """MAP decision -> uint8 0/1 skin mask."""
        return (self.posterior(img) > 0.5).astype(np.uint8)


def skin_training_pixels(img, box, f=4):
    """
    Skin / non-skin example pixels from one found face (no hand labelling):
      skin     = inner ellipse of the face box (cheeks, forehead, nose)
      non-skin = pixels well left / right of and above the face (below it
                 are the neck and arms, which are skin too)
    Taken from a 1/f size copy.
    """
    H, W = img.shape[:2]
    small = cv2.resize(img, (W // f, H // f), interpolation=cv2.INTER_AREA)
    Hs, Ws = small.shape[:2]
    x, y, w, h = [v / float(f) for v in box]
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    inner = (((xx - (x + w / 2)) / (0.38 * w)) ** 2 +
             ((yy - (y + 0.55 * h)) / (0.42 * h)) ** 2) <= 1
    far = (np.abs(xx - (x + w / 2)) > 0.8 * w) | (yy < y + h / 2 - 0.8 * h)
    return small[inner], small[far]


def learn_bayes(res, photos=(1, 4, 7, 10, 13)):
    """Bayes model from the detector's boxes (only faces with two eyes visible)."""
    S, N = [], []
    for p, box in zip(res["paths"], res["boxes"]):
        if int(os.path.basename(str(p))[:2]) not in photos:
            continue
        img = D.load_image(str(p))
        if D.eye_score(D.to_gray(img), box) < 0.8:
            continue
        s, n = skin_training_pixels(img, box)
        S.append(s); N.append(n)
    n_photos = len(S)
    S, N = np.concatenate(S), np.concatenate(N)
    print("Bayes skin model: %d skin / %d non-skin pixels from %d photos"
          % (len(S), len(N), n_photos))
    return BayesSkinModel.fit(S, N)


def warm_tint(img):
    """Same photo with a warm colour cast (like indoor lamp light)."""
    out = img.astype(np.float32) * np.array([1.15, 1.0, 0.8], np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    res = np.load(os.path.join(ROOT, "output", "faces_dataset.npz"))
    bayes = learn_bayes(res)

    examples = [("s01/01", D.load_image(os.path.join(DATA, "s01", "01.jpg"))),
                ("s20/09", D.load_image(os.path.join(DATA, "s20", "09.jpg"))),
                ("s37/05", D.load_image(os.path.join(DATA, "s37", "05.jpg"))),
                ("s01/01 warm tint", warm_tint(D.load_image(os.path.join(DATA, "s01", "01.jpg"))))]
    fig, ax = plt.subplots(len(examples), 4, figsize=(15, 3.1 * len(examples)))
    for row, (name, img) in zip(ax, examples):
        H, W = img.shape[:2]
        small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        panels = [(img, name, None),
                  (D.skin_mask(small), "fixed ranges (YCrCb + HSV)\n- used by the detector", "gray"),
                  (bayes.posterior(small), "Bayes posterior P(skin | colour)", "magma"),
                  (bayes.mask(small), "Bayes MAP mask (P > 0.5)", "gray")]
        for a, (im, title, cmap) in zip(row, panels):
            a.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            a.set_title(title, fontsize=10)
            a.axis("off")
    plt.tight_layout()
    out = os.path.join(FIG, "skin_fixed_vs_bayes.png")
    plt.savefig(out, dpi=100)
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    main()
