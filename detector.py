"""
detector.py  -  Member 1: Face Detection & Preprocessing (from scratch)

Everything here is written with plain NumPy. OpenCV is used ONLY to read /
write image files (cv2.imdecode / cv2.imencode); no OpenCV image processing.

Pipeline for one image
----------------------
1. Candidates: sliding window over an image pyramid in edge-direction
   (HOG-style) space, faces from 8% to 95% of the image height. Edge
   directions do not depend on lighting, colour cast or skin tone, so this
   is the main cue. Three face templates are used (the learned faces split
   into 3 groups of similar faces, one mean per group); each window keeps
   its best match.
2. Each candidate is scored
       score = HOG-NCC + 0.2 * skin_fraction + 0.2 * brightness-NCC
   skin_fraction: YCbCr + HSV skin mask -> opening + closing (integral
   images) -> connected components (union-find); 0 for grayscale input.
   brightness-NCC: Normalized Cross-Correlation with the mean-face template.
3. Among the near-best candidates the largest box wins (a part of a face,
   e.g. one eye, can also look face-like).
4. Edge cases: score < 0.5 -> "no face": the detector returns box None
   (method "none") instead of guessing - no box is drawn, nothing cropped.

The templates are learned from the images themselves, without labels
(bootstrap_face_model): synthetic face -> detect -> average -> repeat, then
the edge templates from the detections that pass an eye check: their
features are split into 3 groups with k-means (NCC similarity) and each
group is averaged. Only averaging - no classifier is trained.

Checked by eye (box must contain both eyes, nose and mouth):
  whole dataset                                  741 / 750  (98.8 %)
  unseen people (learned on subjects 1-25,
    all 375 photos of subjects 26-50)            373 / 375  (99.5 %)
  unseen people, darkened / low-contrast / tinted /
    grayscale / mirrored / close-up / small      853 / 868  (98.3 %)

Output
------
    process_image(img) -> dict(face, box, info, annotated, face_vis)
    crop_face(...)     -> 100x100 float32 grayscale face, zero-mean / unit-std
    process_dataset    -> faces array (N,100,100), labels (N,), paths, boxes
"""

import os
import glob
import numpy as np
import cv2  # used ONLY for imread / imwrite

FACE_SIZE = (100, 100)            # (h, w) of the standardised output
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "templates", "face_model.npz")
DEFAULT_SKIN_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "templates", "skin_model.npz")


# ---------------------------------------------------------------------------
# I/O (the only place OpenCV is used)
# ---------------------------------------------------------------------------
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif")


def resolve_image_path(path):
    """
    Return the real file for `path`. Accepts surrounding quotes and a missing
    extension (Windows hides extensions: "OIP (1)" -> "OIP (1).webp").
    """
    path = str(path).strip().strip('"').strip("'")
    if os.path.isfile(path):
        return path
    matches = [p for p in glob.glob(glob.escape(path) + ".*")
               if p.lower().endswith(IMAGE_EXTS)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise IOError("Several files match %s: %s - add the extension"
                      % (path, ", ".join(os.path.basename(m) for m in matches)))
    raise IOError("File not found: %s" % path)


def load_image(path):
    """Read an image as an RGB uint8 array (H, W, 3), or (H, W) if grayscale."""
    path = resolve_image_path(path)
    # np.fromfile + imdecode also works for paths with non-English characters
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError("Not a readable image (use jpg / png / webp / bmp): %s" % path)
    if img.dtype != np.uint8:                    # e.g. 16-bit PNG
        img = (img / 257).astype(np.uint8)
    if img.ndim == 3:
        img = img[:, :, :3][:, :, ::-1]          # BGR -> RGB (pure slicing)
    return np.ascontiguousarray(img)


def save_image(path, img):
    """Write an RGB uint8 / gray image to disk."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        img = np.ascontiguousarray(img[:, :, ::-1])   # RGB -> BGR for OpenCV
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)          # encode + tofile: any filename
    if not ok:
        raise IOError("Could not encode image for %s" % path)
    buf.tofile(path)


# ---------------------------------------------------------------------------
# Colour conversions
# ---------------------------------------------------------------------------
def rgb_to_gray(img):
    """ITU-R BT.601 luma, float64 in [0, 255]."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return img
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def rgb_to_ycbcr(img):
    """Full-range JPEG YCbCr. Returns Y, Cb, Cr float arrays."""
    img = np.asarray(img, dtype=np.float64)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128.0 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128.0 + 0.5 * R - 0.418688 * G - 0.081312 * B
    return Y, Cb, Cr


def rgb_to_hsv(img):
    """H in degrees [0, 360), S and V in [0, 1]."""
    img = np.asarray(img, dtype=np.float64) / 255.0
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    mx = img.max(axis=-1)
    mn = img.min(axis=-1)
    d = mx - mn
    H = np.zeros_like(mx)
    nz = d > 1e-12
    r = nz & (mx == R)
    g = nz & (mx == G) & ~r
    b = nz & ~r & ~g
    H[r] = (60.0 * ((G[r] - B[r]) / d[r])) % 360.0
    H[g] = 60.0 * ((B[g] - R[g]) / d[g]) + 120.0
    H[b] = 60.0 * ((R[b] - G[b]) / d[b]) + 240.0
    S = np.where(mx > 1e-12, d / np.maximum(mx, 1e-12), 0.0)
    return H, S, mx


# ---------------------------------------------------------------------------
# Skin segmentation
# ---------------------------------------------------------------------------
def skin_mask(img, model=None, cb_range=(85, 127), cr_range=(137, 175),
              h_max=50.0, s_range=(0.10, 0.70), v_min=0.20):
    """
    Binary skin mask.
      model given : Bayes / MAP decision with the learned colour histograms
      model None  : fixed rule  = YCbCr thresholds AND HSV thresholds
    """
    if model is not None:
        return model.predict(img)
    _, Cb, Cr = rgb_to_ycbcr(img)
    H, S, V = rgb_to_hsv(img)
    ycc = (Cb >= cb_range[0]) & (Cb <= cb_range[1]) & \
          (Cr >= cr_range[0]) & (Cr <= cr_range[1])
    hsv = ((H <= h_max) | (H >= 340.0)) & \
          (S >= s_range[0]) & (S <= s_range[1]) & (V >= v_min)
    return ycc & hsv


class BayesSkinModel:
    """
    Skin classifier with Bayes' rule (lecture 7, skin detection):

        P(skin | c) = P(c | skin) P(skin) / [P(c | skin) P(skin) + P(c | ~skin) P(~skin)]

    c is the RGB colour quantised to `bins` levels per channel. The two
    likelihoods P(c | skin), P(c | ~skin) are normalised colour histograms
    (with +1 Laplace smoothing). A pixel is skin by the MAP rule
    P(skin | c) > P(~skin | c), i.e. posterior > 0.5.

    The prior P(skin) is set from domain knowledge (a person is in the
    frame), not from the sampled pixel counts, which depend on how many
    background pixels we happen to sample.
    """

    def __init__(self, bins=32, prior=0.5):
        self.bins = bins
        self.prior = prior
        self.h_skin = None
        self.h_non = None
        self.posterior_lut = None

    def _index(self, img):
        q = (np.asarray(img)[..., :3].astype(np.int64) * self.bins) // 256
        return (q[..., 0] * self.bins + q[..., 1]) * self.bins + q[..., 2]

    def fit(self, skin_pixels, non_skin_pixels):
        """skin_pixels / non_skin_pixels: (N, 3) RGB arrays."""
        n = self.bins ** 3
        self.h_skin = np.bincount(self._index(skin_pixels).ravel(), minlength=n).astype(np.float64)
        self.h_non = np.bincount(self._index(non_skin_pixels).ravel(), minlength=n).astype(np.float64)
        self._update()
        return self

    def _update(self):
        n = self.bins ** 3
        p_c_skin = (self.h_skin + 1) / (self.h_skin.sum() + n)     # likelihoods
        p_c_non = (self.h_non + 1) / (self.h_non.sum() + n)
        num = p_c_skin * self.prior
        self.posterior_lut = num / (num + p_c_non * (1 - self.prior))

    def posterior(self, img):
        """P(skin | colour) for every pixel."""
        return self.posterior_lut[self._index(img)]

    def predict(self, img):
        return self.posterior(img) > 0.5                          # MAP decision

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, h_skin=self.h_skin, h_non=self.h_non,
                 bins=self.bins, prior=self.prior)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(int(d["bins"]), float(d["prior"]))
        m.h_skin, m.h_non = d["h_skin"], d["h_non"]
        m._update()
        return m


def load_skin_model(path=DEFAULT_SKIN_MODEL):
    return BayesSkinModel.load(path) if path and os.path.exists(path) else None


def skin_training_pixels(img, box, f=4):
    """
    Self-labelled pixels from one detected face (no manual labelling):
      skin     = inner ellipse of the face box (cheeks, forehead, nose)
      non-skin = pixels well outside the face box, excluding the region
                 below the face (neck / arms are skin too)
    Sampled on the f-times downsampled image.
    """
    sm = downsample(img, f)
    Hs, Ws = sm.shape[:2]
    x, y, w, h = [v / float(f) for v in box]
    yy, xx = np.mgrid[0:Hs, 0:Ws]
    inner = (((xx - (x + w / 2)) / (0.38 * w)) ** 2 +
             ((yy - (y + 0.55 * h)) / (0.42 * h)) ** 2) <= 1
    cx, cy = x + w / 2, y + h / 2
    far = (np.abs(xx - cx) > 0.8 * w) | (yy < cy - 0.8 * h)
    return sm[inner], sm[far]


# ---------------------------------------------------------------------------
# Morphology (binary, square structuring element) via integral images
# ---------------------------------------------------------------------------
def integral_image(a):
    """Summed-area table with a zero row/col prepended: shape (H+1, W+1)."""
    a = np.asarray(a, dtype=np.float64)
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = a.cumsum(0).cumsum(1)
    return ii


def box_sum(a, k):
    """Sum of `a` over a k x k window centred on every pixel (zero padded)."""
    r = k // 2
    p = np.pad(np.asarray(a, dtype=np.float64), ((r, k - 1 - r), (r, k - 1 - r)))
    ii = integral_image(p)
    H, W = a.shape
    return ii[k:k + H, k:k + W] - ii[0:H, k:k + W] - ii[k:k + H, 0:W] + ii[0:H, 0:W]


def dilate(mask, k):
    return box_sum(mask, k) > 0.5


def erode(mask, k):
    return box_sum(mask, k) > (k * k - 0.5)


def opening(mask, k):
    return dilate(erode(mask, k), k)


def closing(mask, k):
    return erode(dilate(mask, k), k)


# ---------------------------------------------------------------------------
# Connected components (two-pass, 8-connectivity, union-find)
# ---------------------------------------------------------------------------
def connected_components(mask):
    """
    Label 8-connected foreground regions.
    Returns (labels, stats) where stats is a list of dicts with
    keys: label, area, x0, y0, x1, y1 (x1/y1 exclusive).
    """
    mask = np.asarray(mask, dtype=bool)
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    parent = [0]

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:              # path compression
            parent[x], x = root, parent[x]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    m = mask.tolist()
    lab = [[0] * W for _ in range(H)]
    nxt = 1
    for y in range(H):
        row, lrow = m[y], lab[y]
        prow = lab[y - 1] if y > 0 else None
        for x in range(W):
            if not row[x]:
                continue
            neigh = []
            if x > 0 and lrow[x - 1]:
                neigh.append(lrow[x - 1])
            if prow is not None:
                for dx in (-1, 0, 1):
                    xx = x + dx
                    if 0 <= xx < W and prow[xx]:
                        neigh.append(prow[xx])
            if not neigh:
                parent.append(nxt)
                lrow[x] = nxt
                nxt += 1
            else:
                mn = min(neigh)
                lrow[x] = mn
                for n in neigh:
                    if n != mn:
                        union(mn, n)

    # second pass: resolve equivalences and relabel to 1..N
    roots = np.array([find(i) for i in range(nxt)], dtype=np.int32)
    _, compact = np.unique(roots, return_inverse=True)   # root 0 -> 0
    labels = compact[np.array(lab, dtype=np.int32)].astype(np.int32)

    stats = []
    n = labels.max()
    if n == 0:
        return labels, stats
    ys, xs = np.nonzero(labels)
    ls = labels[ys, xs]
    area = np.bincount(ls, minlength=n + 1)
    x0 = np.full(n + 1, W); y0 = np.full(n + 1, H)
    x1 = np.zeros(n + 1, int); y1 = np.zeros(n + 1, int)
    np.minimum.at(x0, ls, xs); np.minimum.at(y0, ls, ys)
    np.maximum.at(x1, ls, xs + 1); np.maximum.at(y1, ls, ys + 1)
    for i in range(1, n + 1):
        stats.append(dict(label=i, area=int(area[i]), x0=int(x0[i]),
                          y0=int(y0[i]), x1=int(x1[i]), y1=int(y1[i])))
    return labels, stats


# ---------------------------------------------------------------------------
# Resizing (bilinear, from scratch)
# ---------------------------------------------------------------------------
def resize_bilinear(img, out_h, out_w):
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape[:2]
    ys = (np.arange(out_h) + 0.5) * H / out_h - 0.5
    xs = (np.arange(out_w) + 0.5) * W / out_w - 0.5
    ys = np.clip(ys, 0, H - 1); xs = np.clip(xs, 0, W - 1)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, H - 1); x1 = np.minimum(x0 + 1, W - 1)
    wy = (ys - y0)[:, None]; wx = (xs - x0)[None, :]
    if img.ndim == 3:
        wy = wy[..., None]; wx = wx[..., None]
    a = img[y0][:, x0]; b = img[y0][:, x1]
    c = img[y1][:, x0]; d = img[y1][:, x1]
    return (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy


def downsample(img, f):
    """Block-average downsampling by an integer factor f."""
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape[:2]
    H2, W2 = H // f, W // f
    img = img[:H2 * f, :W2 * f]
    if img.ndim == 3:
        return img.reshape(H2, f, W2, f, -1).mean(axis=(1, 3))
    return img.reshape(H2, f, W2, f).mean(axis=(1, 3))


# ---------------------------------------------------------------------------
# Normalised cross-correlation (FFT correlation + integral images)
# ---------------------------------------------------------------------------
def ncc_map(gray, template):
    """
    NCC score for every valid placement of `template` inside `gray`.
    Output shape: (H-th+1, W-tw+1), values in [-1, 1].
    """
    I = np.asarray(gray, dtype=np.float64)
    T = np.asarray(template, dtype=np.float64)
    th, tw = T.shape
    H, W = I.shape
    if th > H or tw > W:
        return np.full((1, 1), -1.0)
    n = th * tw
    Tz = T - T.mean()
    Tnorm = np.sqrt((Tz ** 2).sum()) + 1e-12

    # cross-correlation sum(I * Tz) via FFT
    fh, fw = H + th - 1, W + tw - 1
    F = np.fft.rfft2(I, s=(fh, fw)) * np.conj(np.fft.rfft2(Tz, s=(fh, fw)))
    corr = np.fft.irfft2(F, s=(fh, fw))[:H - th + 1, :W - tw + 1]

    # local window sums for mean / variance of the image patch
    ii = integral_image(I)
    ii2 = integral_image(I * I)

    def wsum(t):
        return t[th:, tw:] - t[:-th, tw:] - t[th:, :-tw] + t[:-th, :-tw]

    s = wsum(ii)
    s2 = wsum(ii2)
    var = np.maximum(s2 - s * s / n, 0.0)
    return corr / (np.sqrt(var) * Tnorm + 1e-12)


def ncc_patch(patch, template):
    """NCC between a patch (resized to template size) and the template."""
    th, tw = template.shape
    p = resize_bilinear(patch, th, tw)
    p = p - p.mean(); t = template - template.mean()
    return float((p * t).sum() / (np.sqrt((p ** 2).sum() * (t ** 2).sum()) + 1e-12))


# ---------------------------------------------------------------------------
# Face model used by the detector: mean-face template + small face space
# ---------------------------------------------------------------------------
TEMPLATE_SIZE = (36, 30)   # (h, w): eyebrows-to-chin face region, h/w = 1.2


def _standardize(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std() + 1e-8)


def synthetic_template(size=TEMPLATE_SIZE):
    """
    Hand-made 'average face' used to bootstrap detection: bright elliptical
    face, dark eyes + eyebrows, darker nostrils/mouth, shaded cheeks.
    """
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    yy = (yy + 0.5) / h; xx = (xx + 0.5) / w
    t = 1.0 - 0.6 * (((xx - 0.5) / 0.55) ** 2 + ((yy - 0.5) / 0.75) ** 2)

    def blob(cx, cy, sx, sy, amp):
        return amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    for cx in (0.29, 0.71):
        t -= blob(cx, 0.30, 0.10, 0.035, 0.7)    # eyebrows
        t -= blob(cx, 0.40, 0.08, 0.040, 0.9)    # eyes
    t += blob(0.5, 0.55, 0.06, 0.12, 0.25)       # nose ridge highlight
    t -= blob(0.5, 0.66, 0.10, 0.03, 0.4)        # nostrils
    t -= blob(0.5, 0.79, 0.16, 0.035, 0.7)       # mouth
    return _standardize(t)


class FaceModel:
    """
    What the detector knows about faces (learned without labels, see
    bootstrap_face_model):
      template : mean face (TEMPLATE_SIZE), used for NCC matching
      U        : top-k eigenvectors of detector-sized face crops, used for the
                 Distance-From-Face-Space (DFFS) test of Turk & Pentland:
                 a window is face-like if it is well reconstructed by U.
      hog      : edge-direction (HOG) templates, the main detection cue:
                 shape (k, th, tw, nb) = the mean of k groups of similar faces
                 (or (th, tw, nb) for a single mean template)
    """

    def __init__(self, template, mean=None, U=None, hog=None):
        self.template = template
        self.mean = mean
        self.U = U
        self.hog = hog

    @classmethod
    def fit(cls, crops, n_components=12, size=TEMPLATE_SIZE):
        X = np.stack([_standardize(resize_bilinear(c, *size)).ravel() for c in crops])
        mean = X.mean(axis=0)
        A = X - mean
        # Turk & Pentland trick: eigenvectors of the small N x N matrix A A^T
        vals, V = np.linalg.eigh(A @ A.T)
        order = np.argsort(vals)[::-1][:n_components]
        U = A.T @ V[:, order]
        U /= np.linalg.norm(U, axis=0, keepdims=True) + 1e-12
        return cls(_standardize(mean.reshape(size)), mean, U)

    def dffs(self, patch):
        """Relative reconstruction error in [0, 1] (0 = perfect face)."""
        if self.U is None:
            return 0.0
        x = _standardize(resize_bilinear(patch, *self.template.shape)).ravel() - self.mean
        r = x - self.U @ (self.U.T @ x)
        return float((r @ r) / (x @ x + 1e-12))

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, template=self.template,
                 mean=self.mean if self.mean is not None else np.zeros(0),
                 U=self.U if self.U is not None else np.zeros(0),
                 hog=self.hog if self.hog is not None else np.zeros(0))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        mean = d["mean"] if d["mean"].size else None
        U = d["U"] if d["U"].size else None
        hog = d["hog"] if "hog" in d.files and d["hog"].size else None
        return cls(d["template"], mean, U, hog)


def load_face_model(path=DEFAULT_MODEL):
    """Load the learned face model, or a synthetic-template model if absent."""
    if path and os.path.exists(path):
        return FaceModel.load(path)
    return FaceModel(synthetic_template())


def bootstrap_face_model(paths, iterations=3, keep=0.5, save_path=DEFAULT_MODEL,
                         verbose=True):
    """
    Learn the detector's face model WITHOUT any annotations:
      1. brightness template: synthetic template -> detect faces in `paths`
         -> keep the most confident `keep` fraction -> mean face + face
         space -> repeat
      2. HOG templates: edge-direction features of the final detections
         that pass the eye check (two eyes at the same height), mirrored
         too, split into HOG_GROUPS groups of similar faces; one mean each
    """
    model = FaceModel(synthetic_template())
    imgs = [load_image(p) for p in paths]
    for it in range(iterations):
        det = FaceDetector(model=model)
        crops, scores = [], []
        for img in imgs:
            box, info = det.detect(img)
            if info["ncc"] is None:
                continue
            x, y, w, h = box
            crops.append(rgb_to_gray(img)[y:y + h, x:x + w])
            scores.append(info["score"])
        order = np.argsort(scores)[::-1][:max(2, int(len(scores) * keep))]
        model = FaceModel.fit([crops[i] for i in order])
        if verbose:
            print("bootstrap iter %d: %d detections, median score %.3f"
                  % (it + 1, len(scores), float(np.median(scores))))
    model.hog = learn_hog_template(imgs, FaceDetector(model=model), verbose=verbose)
    if save_path:
        model.save(save_path)
    return model


def learn_hog_template(imgs, detector, min_eye=0.8, k=None, verbose=True):
    """HOG templates (k groups of similar faces) from `detector`'s boxes on
    `imgs` that pass the eye check."""
    k = HOG_GROUPS if k is None else k
    grays, boxes = [], []
    for img in imgs:
        box, info = detector.detect(img)
        g = rgb_to_gray(img)
        if box is None or info["method"] == "fallback_center" or eye_score(g, box) < min_eye:
            continue
        grays.append(g); boxes.append(box)
    if verbose:
        print("HOG templates (%d groups) from %d faces" % (k, len(grays)))
    return build_hog_template(grays, boxes, k=k)


# ---------------------------------------------------------------------------
# Multi-scale NCC search
# ---------------------------------------------------------------------------
def window_mean(a, th, tw):
    """Mean of `a` over every valid th x tw window (same layout as ncc_map)."""
    ii = integral_image(a)
    s = ii[th:, tw:] - ii[:-th, tw:] - ii[th:, :-tw] + ii[:-th, :-tw]
    return s / float(th * tw)


def ncc_candidates(gray, template, heights, step_factor=4, skin=None,
                   peaks_per_scale=3, offset=(0, 0)):
    """
    Multi-scale NCC template matching on a downsampled copy of `gray`.

    heights : face heights (full-res pixels) to try; the template is resized
              to each height (aspect ratio kept)
    skin    : optional binary skin mask at the DOWNSAMPLED resolution; the
              fraction of skin in each window is returned with the candidate
    Returns a list of dict(box=(x, y, w, h) full-res, ncc, skin) holding the
    top `peaks_per_scale` local maxima of each scale (greedy NMS).
    """
    f = step_factor
    small = downsample(gray, f)
    Hs, Ws = small.shape
    th0, tw0 = template.shape
    out = []
    for hgt in heights:
        th = int(round(hgt / float(f)))
        tw = int(round(th * tw0 / float(th0)))
        if th < 10 or th > Hs or tw > Ws:
            continue
        m = ncc_map(small, resize_bilinear(template, th, tw))
        sf = (window_mean(skin.astype(np.float64), th, tw)
              if skin is not None else np.zeros_like(m))
        work = m.copy()
        for _ in range(peaks_per_scale):
            y, x = np.unravel_index(np.argmax(work), work.shape)
            if not np.isfinite(work[y, x]):
                break
            out.append(dict(box=(x * f + offset[0], y * f + offset[1], tw * f, th * f),
                            ncc=float(m[y, x]), skin=float(sf[y, x])))
            # suppress this peak's neighbourhood
            work[max(0, y - th // 2):y + th // 2 + 1,
                 max(0, x - tw // 2):x + tw // 2 + 1] = -np.inf
    return out


def detect_ncc(gray, template, step_factor=4, face_frac=(0.18, 0.65), n_scales=12):
    """Plain multi-scale NCC: returns (box, ncc) of the best match."""
    heights = np.geomspace(face_frac[0], face_frac[1], n_scales) * gray.shape[0]
    c = ncc_candidates(gray, template, heights, step_factor, peaks_per_scale=1)
    if not c:
        return None, -1.0
    b = max(c, key=lambda d: d["ncc"])
    return b["box"], b["ncc"]


# ---------------------------------------------------------------------------
# Edge-direction (HOG-style) features
# ---------------------------------------------------------------------------
# Why: brightness templates depend on lighting and skin tone (e.g. on dark
# skin under studio light the eye whites are BRIGHTER than the skin, so a
# "dark eyes on bright face" template fails). The DIRECTION of edges does not
# change: eyebrows, eyes and mouth give horizontal edges, the face sides give
# vertical edges, for everyone. Using unsigned directions (0..180 deg) also
# ignores which side of an edge is brighter.
HOG_CELL = 4               # pixels per cell
HOG_BINS = 9               # unsigned orientation bins over 0..180 degrees
HOG_WIN = (12, 10)         # face window in cells (48 x 40 px, h/w = 1.2)
HOG_GROUPS = 3             # number of face templates (groups of similar faces)


def hog_cells(gray, cell=HOG_CELL, nb=HOG_BINS):
    """
    Per-cell histograms of gradient orientation, shape (H//cell, W//cell, nb).
      gradient    : central differences
      magnitude   : sqrt(|g|)  (softens very strong edges)
      orientation : unsigned, each pixel votes into its 2 nearest bins
      normalising : each cell divided by the energy of its 3x3-cell block,
                    then clipped at 0.3 -> robust to contrast / illumination
    """
    g = np.asarray(gray, np.float32)                 # float32: ~2x faster
    Hc, Wc = g.shape[0] // cell, g.shape[1] // cell
    g = g[:Hc * cell + 1, :Wc * cell + 1]
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1] = g[2:] - g[:-2]
    gx = gx[:Hc * cell, :Wc * cell]; gy = gy[:Hc * cell, :Wc * cell]
    mag = np.sqrt(np.sqrt(gx * gx + gy * gy))
    ang = np.mod(np.arctan2(gy, gx), np.pi) * (nb / np.pi)
    b0f = np.floor(ang)
    w1 = ang - b0f
    b0 = b0f.astype(np.int64) % nb
    b1 = (b0 + 1) % nb
    # cell index of every pixel, by broadcasting a row and a column index
    base = (((np.arange(Hc * cell) // cell) * Wc)[:, None]
            + (np.arange(Wc * cell) // cell)[None, :]) * nb
    n = Hc * Wc * nb
    hist = (np.bincount((base + b0).ravel(), (mag * (1 - w1)).ravel(), n) +
            np.bincount((base + b1).ravel(), (mag * w1).ravel(), n))
    hist = hist.reshape(Hc, Wc, nb)
    energy = np.maximum(box_sum((hist ** 2).sum(-1), 3), 0)
    return np.minimum(hist / (np.sqrt(energy)[..., None] + 1e-3), 0.3)


def hog_window_feature(gray, box):
    """HOG feature (HOG_WIN cells x HOG_BINS) of one face box."""
    x, y, w, h = [float(v) for v in box]
    mx, my = w / HOG_WIN[1], h / HOG_WIN[0]          # one extra cell of margin
    H, W = gray.shape
    x0, y0 = int(round(x - mx)), int(round(y - my))
    x1, y1 = int(round(x + w + mx)), int(round(y + h + my))
    px0, py0 = max(0, -x0), max(0, -y0)
    pad = np.pad(gray, ((py0, max(0, y1 - H)), (px0, max(0, x1 - W))), mode="edge")
    sub = pad[y0 + py0:y1 + py0, x0 + px0:x1 + px0]
    r = resize_bilinear(sub, (HOG_WIN[0] + 2) * HOG_CELL, (HOG_WIN[1] + 2) * HOG_CELL)
    return hog_cells(r)[1:-1, 1:-1]


def _unit(T):
    """Zero-mean, unit-norm version of a feature (so that dot product = NCC)."""
    T = T - T.mean()
    return T / (np.linalg.norm(T) + 1e-12)


def hog_face_features(grays, boxes):
    """HOG features of face boxes and of their mirror images, shape (2N, th, tw, nb)."""
    F = []
    for g, (x, y, w, h) in zip(grays, boxes):
        F.append(hog_window_feature(g, (x, y, w, h)))
        F.append(hog_window_feature(g[:, ::-1], (g.shape[1] - x - w, y, w, h)))
    return np.stack(F)


def group_hog_templates(F, k, iterations=20, min_size=0.08, seed=0):
    """
    Split the face features F into k groups of similar faces (e.g. frontal,
    turned left, turned right, tilted) and return the mean of each group as
    a template, shape (k, th, tw, nb).

    This is k-means with NCC as the similarity (no labels, no classifier):
      1. pick k starting faces, far apart from each other (k-means++)
      2. give every face to the group whose mean it matches best
      3. recompute each group mean; repeat 2-3
    Groups smaller than `min_size` of the faces are dropped (too few faces
    to give a clean average).
    """
    X = np.stack([_unit(f).ravel() for f in F])
    if k <= 1:
        return _unit(X.mean(0)).reshape((1,) + F.shape[1:])
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):                        # k-means++ start
        d = 1 - np.max(X @ np.stack(C).T, axis=1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.stack(C)
    for _ in range(iterations):
        assign = np.argmax(X @ C.T, axis=1)
        newC = np.stack([_unit(X[assign == j].mean(0)) if np.any(assign == j)
                         else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    assign = np.argmax(X @ C.T, axis=1)
    keep = [j for j in range(k) if np.mean(assign == j) >= min_size]
    return C[keep].reshape((len(keep),) + F.shape[1:])


def build_hog_template(grays, boxes, k=1):
    """
    HOG face template(s) from face boxes (+ their mirror images):
    k=1 -> the mean face, shape (th, tw, nb); k>1 -> k group means,
    shape (k, th, tw, nb). Every template is zero-mean and unit-norm.
    """
    F = hog_face_features(grays, boxes)
    if k <= 1:
        return _unit(F.mean(0))
    return group_hog_templates(F, k)


def hog_candidates(gray, T, heights, peaks_per_scale=2):
    """
    Sliding-window search in HOG space. For every face height the image is
    rescaled so that face fits the template (image pyramid), the HOG map is
    computed, and the NCC between T and every window is evaluated.
    Returns dicts(box=(x, y, w, h) full-res, hog=NCC score).
    """
    T = np.asarray(T)
    Ts = T[None] if T.ndim == 3 else T          # one template or a stack of k
    th, tw, nb = Ts.shape[1:]
    H, W = gray.shape
    n = th * tw * nb
    out = []
    for hgt in heights:
        s = th * HOG_CELL / float(hgt)
        if s > 1.5:                        # face smaller than the template
            continue
        Hs, Ws = int(H * s), int(W * s)
        if Hs < (th + 1) * HOG_CELL or Ws < (tw + 1) * HOG_CELL:
            continue
        F = hog_cells(resize_bilinear(gray, Hs, Ws))
        Hm, Wm = F.shape[0] - th + 1, F.shape[1] - tw + 1
        if Hm < 1 or Wm < 1:
            continue
        # correlation with every template at once: (Hm, Wm, k)
        corr = np.zeros((Hm, Wm, len(Ts)))
        for i in range(th):
            for j in range(tw):
                corr += F[i:i + Hm, j:j + Wm] @ Ts[:, i, j].T
        s1 = integral_image(F.sum(-1))
        s2 = integral_image((F * F).sum(-1))
        win = lambda t: t[th:, tw:] - t[:-th, tw:] - t[th:, :-tw] + t[:-th, :-tw]
        var = np.maximum(win(s2) - win(s1) ** 2 / n, 1e-9)
        # templates are zero-mean and unit-norm -> NCC; keep the best template
        score = corr.max(-1) / np.sqrt(var)
        work = score.copy()
        for _ in range(peaks_per_scale):
            yy, xx = np.unravel_index(np.argmax(work), work.shape)
            if not np.isfinite(work[yy, xx]):
                break
            out.append(dict(box=(xx * HOG_CELL / s, yy * HOG_CELL / s,
                                 tw * HOG_CELL / s, th * HOG_CELL / s),
                            hog=float(score[yy, xx])))
            work[max(0, yy - th // 2):yy + th // 2 + 1,
                 max(0, xx - tw // 2):xx + tw // 2 + 1] = -np.inf
    return out


# ---------------------------------------------------------------------------
# Eye check
# ---------------------------------------------------------------------------
def eye_score(gray, box):
    """
    Rule-based eye test for a face box (eyebrows-to-chin): a real face has
    two dark blobs (eyes), one in each half of the eye band, at about the
    same height and darker than the cheeks. Returns
        min(left contrast, right contrast) - 2 * vertical offset
    in units of the patch's standard deviation (higher = more face-like).
    """
    H, W = gray.shape
    x, y, w, h = clip_box(box, W, H)
    if w < 4 or h < 4:
        return -1.0
    f = _standardize(resize_bilinear(gray[y:y + h, x:x + w], 60, 50))
    f = box_sum(np.pad(f, 2, mode="edge"), 3)[2:-2, 2:-2] / 9.0     # 3x3 blur
    band = f[15:33]                                  # rows 0.25..0.55: eyes
    left, right = band[:, 5:24], band[:, 26:45]
    cheek = np.median(f[33:45, 10:40])
    yl = np.unravel_index(left.argmin(), left.shape)[0]
    yr = np.unravel_index(right.argmin(), right.shape)[0]
    contrast = min(cheek - left.min(), cheek - right.min())
    return float(contrast - 2.0 * abs(yl - yr) / 18.0)


# ---------------------------------------------------------------------------
# Skin-based candidate regions
# ---------------------------------------------------------------------------
def _component_to_face_box(c, f, img_shape, face_ratio=1.2):
    """
    Turn a skin blob into a face box. Skin blobs usually contain the neck,
    so the height is capped at face_ratio * width, measured from the top.
    """
    x0, y0, x1, y1 = c["x0"] * f, c["y0"] * f, c["x1"] * f, c["y1"] * f
    w, h = x1 - x0, y1 - y0
    h = min(h, int(round(face_ratio * w)))
    H, W = img_shape[:2]
    return clip_box((x0, y0, w, h), W, H)


def clip_box(box, W, H):
    x, y, w, h = [int(round(v)) for v in box]
    x = max(0, min(x, W - 1)); y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x)); h = max(1, min(h, H - y))
    return (x, y, w, h)


def skin_candidates(img, f=4, skin_model=None, open_k=3, close_k=5, min_area_frac=0.01,
                    aspect_range=(0.7, 3.0), min_fill=0.35, max_width_frac=0.5):
    """
    Skin segmentation + morphology + connected components on a downsampled
    image. Every blob above min_area_frac gets the flag `face_like`, True when
    it passes the bounding-box filters:
        aspect ratio (h / w) in aspect_range   - faces (+neck) are upright ovals
        fill ratio  (area / box area) >= min_fill
        width <= max_width_frac * image width - rejects wide background
                                                 regions (e.g. wooden shelves)
    Returns (blobs, cleaned_mask). Each blob: dict(box, blob_box, area,
    aspect, fill, face_like, mask) - mask at the downsampled resolution.
    """
    small = downsample(img, f)
    mask = skin_mask(small, skin_model)
    mask = opening(mask, open_k)       # remove speckle (wood grain, noise)
    mask = closing(mask, close_k)      # fill eyes / mouth holes, join regions
    labels, stats = connected_components(mask)
    Hs, Ws = mask.shape
    blobs = []
    for c in stats:
        bw, bh = c["x1"] - c["x0"], c["y1"] - c["y0"]
        if c["area"] < min_area_frac * Hs * Ws:
            continue
        aspect = bh / float(bw)
        fill = c["area"] / float(bw * bh)
        face_like = (aspect_range[0] <= aspect <= aspect_range[1]
                     and fill >= min_fill and bw <= max_width_frac * Ws)
        blobs.append(dict(box=_component_to_face_box(c, f, img.shape),
                          blob_box=(c["x0"] * f, c["y0"] * f, bw * f, bh * f),
                          area=c["area"] * f * f, aspect=aspect, fill=fill,
                          face_like=face_like, mask=(labels == c["label"])))
    return blobs, mask


# ---------------------------------------------------------------------------
# Public detector
# ---------------------------------------------------------------------------
class FaceDetector:
    """
    detector = FaceDetector()                 # loads templates/face_model.npz
    box, info = detector.detect(img)          # box = (x, y, w, h)

    Main path (model has a HOG template):
      1. candidates: multi-scale sliding window in edge-direction (HOG)
         space, faces from 8% to 95% of the image height
      2. every candidate is scored
             score = HOG-NCC + w_skin * skin_fraction + w_int * brightness-NCC
         skin_fraction comes from the skin mask (YCbCr + HSV, opening /
         closing); it is 0 for grayscale images. Skin and brightness are
         only small votes: edges are the cue that does not depend on
         lighting, colour cast or skin tone.
      3. among the near-best candidates the LARGEST is kept (a part of a
         face, e.g. one eye, can also look face-like).
    No HOG template yet (first bootstrap rounds): brightness NCC inside skin
      blobs, see _detect_brightness.
    Nothing face-like (score < min_score): box None, method "none".

    info: method ("hog+skin" | "hog" | "none"; the brightness path used while
          learning can also give "skin+ncc" | "ncc" | "skin" |
          "fallback_center"), hog, ncc, score, n_candidates (number of
          face-like skin blobs).
    """

    def __init__(self, model="default", skin_model=None, downsample_factor=4,
                 hog_face_frac=(0.08, 0.95), hog_scales=18, w_int=0.2,
                 w_skin_hog=0.2, hog_tol=0.03, min_score=0.5,
                 face_frac=(0.18, 0.65), n_scales=12,
                 w_skin=0.4, w_dffs=0.3, w_pos=0.5, w_eye=0.0, min_ncc=0.3,
                 scale_tol=0.04):
        self.model = load_face_model() if model == "default" else model
        # skin_model=None -> fixed YCbCr/HSV thresholds (default: on this
        # dataset they gave fewer bad crops than the Bayes model);
        # skin_model="default" -> learned Bayes/MAP model from templates/
        self.skin_model = load_skin_model() if skin_model == "default" else skin_model
        self.f = downsample_factor
        self.face_frac = face_frac           # allowed face height / image height
        self.n_scales = n_scales
        self.w_skin, self.w_dffs, self.w_pos = w_skin, w_dffs, w_pos
        self.w_eye = w_eye                   # weight of the eye check (0 = off)
        self.min_ncc = min_ncc               # below this: "no face found"
        self.scale_tol = scale_tol
        # main (HOG) path
        self.hog_face_frac = hog_face_frac   # face height / image height range
        self.hog_scales = hog_scales
        self.w_int, self.w_skin_hog = w_int, w_skin_hog
        self.hog_tol = hog_tol
        # below this combined score: "no face found". Measured: ~98% of real
        # faces score above 0.5; pictures without faces reach up to ~0.7, so
        # this rejects only clear non-faces.
        self.min_score = min_score

    # ------------------------------------------------------------------
    @staticmethod
    def _is_color(img):
        if img.ndim != 3:
            return False
        a = img[::4, ::4].astype(np.int16)
        return bool(np.abs(a[..., 0] - a[..., 1]).max() > 8 or
                    np.abs(a[..., 1] - a[..., 2]).max() > 8)

    @staticmethod
    def _best_blob(blobs, img_shape):
        """Largest, most central, most solid blob (used when no face model)."""
        H, W = img_shape[:2]

        def score(c):
            x, y, w, h = c["box"]
            cx = (x + w / 2.0) / W
            return (np.sqrt(c["area"] / float(H * W)) + 0.3 * (1 - abs(cx - 0.5))
                    + 0.3 * c["fill"])
        return max(blobs, key=score)

    def _blob_candidates(self, gray, blob, skin_full):
        """NCC peaks inside one skin blob (2x downsampling)."""
        H, W = gray.shape
        bx, by, bw, bh = blob["blob_box"]
        th0, tw0 = self.model.template.shape
        heights = np.linspace(0.6, 1.1, 6) * bw * th0 / float(tw0)
        heights = np.clip(heights, self.face_frac[0] * H, self.face_frac[1] * H)
        f = 2
        m = int(0.2 * bw)
        x0, y0 = max(0, bx - m) // f * f, max(0, by - m) // f * f
        x1 = min(W, bx + bw + m)
        y1 = min(H, by + max(bh, int(heights.max())) + m)
        skin = None
        if skin_full is not None:
            skin = downsample(skin_full[y0:y1, x0:x1].astype(np.float64), f) > 0.5
        return ncc_candidates(gray[y0:y1, x0:x1], self.model.template, heights,
                              step_factor=f, skin=skin, peaks_per_scale=1,
                              offset=(x0, y0))

    def _score(self, gray, cand, use_skin):
        x, y, w, h = cand["box"]
        H, W = gray.shape
        cand["dffs"] = self.model.dffs(gray[y:y + h, x:x + w])
        # position prior: subjects sit roughly in the middle of the frame
        dx = (x + w / 2.0) / W - 0.5
        dy = (y + h / 2.0) / H - 0.45
        s = cand["ncc"] - self.w_dffs * cand["dffs"] - self.w_pos * (dx * dx + dy * dy)
        if use_skin:
            s += self.w_skin * cand["skin"]
        if self.w_eye:
            cand["eye"] = eye_score(gray, cand["box"])
            s += self.w_eye * min(cand["eye"], 2.0)
        cand["score"] = float(s)
        return cand["score"]

    def _refine(self, gray, cand, skin_full, margin=0.25):
        """Finer NCC search (2x downsampling, +-15% scale) around a candidate."""
        H, W = gray.shape
        x, y, w, h = cand["box"]
        mx, my = int(w * margin), int(h * margin)
        rx0, ry0 = max(0, x - mx) // 2 * 2, max(0, y - my) // 2 * 2
        rx1, ry1 = min(W, x + w + mx), min(H, y + h + my)
        skin = None
        if skin_full is not None:
            skin = downsample(skin_full[ry0:ry1, rx0:rx1].astype(np.float64), 2) > 0.5
        best = cand
        for c in ncc_candidates(gray[ry0:ry1, rx0:rx1], self.model.template,
                                h * np.array([0.85, 0.92, 1.0, 1.08, 1.15]),
                                step_factor=2, skin=skin, peaks_per_scale=1,
                                offset=(rx0, ry0)):
            self._score(gray, c, skin_full is not None)
            if c["score"] > best["score"]:
                best = c
        return best

    # ------------------------------------------------------------------
    def detect(self, img):
        if self.model is None or self.model.hog is None:
            return self._detect_brightness(img)
        img = np.asarray(img)
        gray = rgb_to_gray(img)
        H, W = gray.shape
        info = dict(method=None, hog=None, ncc=None, score=None, n_candidates=0)
        color = self._is_color(img)

        skin_ii, faces = None, []
        if color:
            blobs, skin_small = skin_candidates(img, f=self.f,
                                                skin_model=self.skin_model)
            faces = [b for b in blobs if b["face_like"]]
            skin_full = np.zeros((H, W))
            Hs, Ws = skin_small.shape
            skin_full[:Hs * self.f, :Ws * self.f] = np.kron(
                skin_small, np.ones((self.f, self.f)))
            skin_ii = integral_image(skin_full)
        info["n_candidates"] = len(faces)

        heights = np.geomspace(self.hog_face_frac[0], self.hog_face_frac[1],
                               self.hog_scales) * H
        cands = hog_candidates(gray, self.model.hog, heights)
        for c in cands:
            x, y, w, h = clip_box(c["box"], W, H)
            c["box"] = (x, y, w, h)
            c["skin"] = 0.0
            if skin_ii is not None:
                c["skin"] = (skin_ii[y + h, x + w] - skin_ii[y, x + w]
                             - skin_ii[y + h, x] + skin_ii[y, x]) / float(w * h)
            c["ncc"] = ncc_patch(gray[y:y + h, x:x + w], self.model.template)
            c["score"] = c["hog"] + self.w_skin_hog * c["skin"] + self.w_int * c["ncc"]
        if cands:
            top = max(c["score"] for c in cands)
            best = max((c for c in cands if c["score"] >= top - self.hog_tol),
                       key=lambda c: c["box"][3])
            if best["score"] >= self.min_score:
                info.update(method="hog+skin" if color else "hog", hog=best["hog"],
                            ncc=best["ncc"], score=float(best["score"]))
                return best["box"], info

        # nothing face-like enough: report "no face" instead of guessing a box
        info.update(method="none",
                    score=float(best["score"]) if cands else None)
        return None, info

    def _detect_brightness(self, img):
        """Brightness-template detector (used before a HOG template exists)."""
        img = np.asarray(img)
        gray = rgb_to_gray(img)
        H, W = gray.shape
        info = dict(method=None, ncc=None, dffs=None, score=None, n_candidates=0)
        color = self._is_color(img)

        blobs, skin_small, skin_full = [], None, None
        if color:
            blobs, skin_small = skin_candidates(img, f=self.f,
                                                skin_model=self.skin_model)
            Hs, Ws = skin_small.shape
            skin_full = np.zeros((H, W), dtype=bool)
            skin_full[:Hs * self.f, :Ws * self.f] = np.kron(
                skin_small, np.ones((self.f, self.f), dtype=bool))
        min_w = 0.6 * self.face_frac[0] * H      # blob must fit the smallest face
        faces = [b for b in blobs if b["face_like"] and b["blob_box"][2] >= min_w]
        info["n_candidates"] = len(faces)

        if self.model is not None:
            heights = np.geomspace(self.face_frac[0], self.face_frac[1],
                                   self.n_scales) * H
            cands = ncc_candidates(gray, self.model.template, heights,
                                   step_factor=self.f, skin=skin_small)
            for b in faces:
                cands += self._blob_candidates(gray, b, skin_full)
            if cands:
                for c in cands:
                    self._score(gray, c, color)
                # NCC slightly favours small windows (a sub-part of a face can
                # match well), so among the near-best candidates the LARGEST
                # one is kept.
                top = max(c["score"] for c in cands)
                best = max((c for c in cands if c["score"] >= top - self.scale_tol),
                           key=lambda c: c["box"][3])
                best = self._refine(gray, best, skin_full)
                if best["ncc"] >= self.min_ncc:
                    info.update(method="skin+ncc" if color else "ncc",
                                ncc=best["ncc"], dffs=best["dffs"],
                                score=best["score"])
                    return clip_box(best["box"], W, H), info

        if faces:
            info.update(method="skin")
            return self._best_blob(faces, img.shape)["box"], info

        fw = int(W * 0.30); fh = int(fw * 1.2)
        info.update(method="fallback_center")
        return clip_box(((W - fw) // 2, (H - fh) // 3, fw, fh), W, H), info


def learn_skin_model(paths, detector=None, prior=0.5, bins=32,
                     save_path=DEFAULT_SKIN_MODEL, verbose=True):
    """
    Learn the Bayes skin model from self-labelled pixels: faces are found
    with `detector` (default: threshold-based skin + face model), then
    skin / non-skin pixels are sampled around each detection.
    """
    if detector is None:
        detector = FaceDetector(skin_model=None)
    S, N = [], []
    for p in paths:
        img = load_image(p)
        box, info = detector.detect(img)
        if box is None or info["method"] == "fallback_center":
            continue
        s, n = skin_training_pixels(img, box)
        S.append(s); N.append(n)
    model = BayesSkinModel(bins=bins, prior=prior).fit(np.concatenate(S), np.concatenate(N))
    if verbose:
        print("skin model: %d skin / %d non-skin training pixels from %d images"
              % (model.h_skin.sum(), model.h_non.sum(), len(S)))
    if save_path:
        model.save(save_path)
    return model


# ---------------------------------------------------------------------------
# Standardised crop
# ---------------------------------------------------------------------------
def crop_face(img, box, size=FACE_SIZE, normalize=True):
    """
    Crop `box` from the image, convert to grayscale, resize to `size`
    (bilinear) and normalise intensities (zero mean, unit variance).
    Returns float32 array of shape `size`.
    """
    gray = rgb_to_gray(img)
    x, y, w, h = clip_box(box, gray.shape[1], gray.shape[0])
    face = resize_bilinear(gray[y:y + h, x:x + w], size[0], size[1])
    if normalize:
        face = (face - face.mean()) / (face.std() + 1e-8)
    return face.astype(np.float32)


def to_uint8(face):
    """Map a normalised face back to 0..255 for saving / display."""
    f = np.asarray(face, dtype=np.float64)
    f = (f - f.min()) / (f.max() - f.min() + 1e-12)
    return (f * 255).astype(np.uint8)


def draw_box(img, box, color=(0, 255, 0), thickness=3):
    """Draw a rectangle on a copy of an RGB image (pure NumPy)."""
    out = np.array(img, dtype=np.uint8, copy=True)
    if out.ndim == 2:
        out = np.stack([out] * 3, axis=-1)
    x, y, w, h = box
    t = thickness
    H, W = out.shape[:2]
    out[max(0, y):min(H, y + t), max(0, x):min(W, x + w)] = color
    out[max(0, y + h - t):min(H, y + h), max(0, x):min(W, x + w)] = color
    out[max(0, y):min(H, y + h), max(0, x):min(W, x + t)] = color
    out[max(0, y):min(H, y + h), max(0, x + w - t):min(W, x + w)] = color
    return out


# ---------------------------------------------------------------------------
# Single entry point for the pipeline / frontend
# ---------------------------------------------------------------------------
_DEFAULT_DETECTOR = None
MIN_FACE_PX = 20           # faces smaller than this (original pixels) = "no face"


def process_image(img, detector=None, work_size=640):
    """
    Detect + crop the face in ONE image (any size, RGB / RGBA / grayscale).

        result = process_image(load_image(path))
        result["found"]      True if a face was found
        result["face"]       100x100 float32 normalised face -> recognizer
        result["box"]        (x, y, w, h) in the ORIGINAL image's pixels
        result["annotated"]  RGB uint8 copy of the image with the box drawn
        result["face_vis"]   100x100 uint8 version of the face, for display
        result["info"]       method / hog / ncc / score
    When no face is found: found=False, face / box / face_vis are None and
    annotated is the plain image (no box) - the frontend shows "no face".

    Large images are shrunk so the longer side is `work_size` before
    detection (speed); the crop itself is taken from the full-size image.
    The detector (and its face model) is loaded once and reused.
    """
    global _DEFAULT_DETECTOR
    if detector is None:
        if _DEFAULT_DETECTOR is None:
            _DEFAULT_DETECTOR = FaceDetector()
        detector = _DEFAULT_DETECTOR

    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]                        # (H, W, 1) -> (H, W)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]                       # drop alpha channel
    if img.dtype != np.uint8:
        img = np.asarray(img, dtype=np.float64)
        if img.size and img.max() <= 1.0:        # float image in 0..1
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)

    H, W = img.shape[:2]
    # shrink big images (speed), enlarge tiny ones (the search needs at
    # least ~50 px per face); the crop is always taken from the original
    scale = min(work_size / float(max(H, W)), max(1.0, 200.0 / float(min(H, W))))
    work = img
    if scale < 0.5:
        # big shrink: average k x k blocks first (anti-aliasing), so fine
        # detail does not turn into noise, then finish with bilinear
        k = int(1.0 / scale)
        work = downsample(img, k)
    if scale != 1.0:
        work = resize_bilinear(work, int(round(H * scale)),
                               int(round(W * scale))).astype(np.uint8)

    box, info = detector.detect(work)
    rgb = img if img.ndim == 3 else np.stack([img] * 3, axis=-1)
    if box is not None:
        box = clip_box([v / scale for v in box], W, H)
        if min(box[2], box[3]) < MIN_FACE_PX:    # too small to be usable
            box = None
            info = dict(info, method="none")
    if box is None:
        return dict(found=False, face=None, box=None, info=info,
                    annotated=rgb.copy(), face_vis=None)
    face = crop_face(img, box)
    thickness = max(2, int(round(max(H, W) / 200.0)))
    return dict(found=True, face=face, box=box, info=info,
                annotated=draw_box(img, box, thickness=thickness),
                face_vis=to_uint8(face))


# ---------------------------------------------------------------------------
# Dataset helpers (Georgia Tech face database: "Georgia dataset/sXX/NN.jpg")
# ---------------------------------------------------------------------------
def list_dataset(root):
    """Return sorted list of (path, label) with label = subject index (0-based)."""
    items = []
    subjects = sorted(d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d)))
    for label, s in enumerate(subjects):
        for p in sorted(glob.glob(os.path.join(root, s, "*.jpg"))):
            items.append((p, label))
    return items


def process_dataset(root, detector=None, out_dir=None, verbose=True):
    """
    Detect + crop every image in the dataset.
    Returns dict with faces (N,100,100) float32, labels (N,), paths, boxes,
    methods, missed (paths where no face was found; those images are left
    out of faces / labels, since there is nothing to recognise).
    If out_dir is given, 100x100 crops are saved as out_dir/sXX/NN.png.
    """
    if detector is None:
        detector = FaceDetector()
    items = list_dataset(root)
    faces, labels, paths, boxes, methods, missed = [], [], [], [], [], []
    for i, (p, lab) in enumerate(items):
        img = load_image(p)
        box, info = detector.detect(img)
        if box is None:
            missed.append(p)
            continue
        face = crop_face(img, box)
        faces.append(face); labels.append(lab); paths.append(p)
        boxes.append(box); methods.append(info["method"])
        if out_dir:
            subj = os.path.basename(os.path.dirname(p))
            name = os.path.splitext(os.path.basename(p))[0] + ".png"
            save_image(os.path.join(out_dir, subj, name), to_uint8(face))
        if verbose and (i + 1) % 50 == 0:
            print("  processed %d / %d" % (i + 1, len(items)))
    return dict(faces=np.stack(faces), labels=np.array(labels),
                paths=paths, boxes=np.array(boxes), methods=methods, missed=missed)
