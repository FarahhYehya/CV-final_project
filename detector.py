"""
detector.py  -  Member 1: Face Detection & Preprocessing

No trained model or pre-trained detector is used. OpenCV is used only for
standard image operations (colour conversion, thresholding, morphology,
connected components, resizing, gradients, template matching); the face
knowledge comes from templates averaged from the dataset itself.

Pipeline for one image
----------------------
1. Skin segmentation: RGB -> YCrCb and HSV, skin = pixels inside fixed
   ranges in both (cv2.inRange), cleaned with morphological opening and
   closing, then connected components with bounding-box filtering
   (aspect ratio, fill, size). Skipped for grayscale photos.
2. Candidates: sliding window over an image pyramid (faces 12%-95% of the
   image height) in edge-direction (HOG-style) space, compared with 3 face
   templates by normalised cross-correlation (NCC). Edge directions do not
   depend on lighting, colour cast or skin tone, so they are the main cue.
3. Score = edge NCC + 0.2 * skin fraction + 0.2 * brightness NCC (with the
   mean face). Among the near-best candidates the LARGEST box wins (one eye
   alone can also look face-like).
4. Score < 0.5 -> "no face": box None, nothing is cropped.
5. Output: the box is cropped, converted to grayscale, resized to 100x100
   and normalised (zero mean, unit std).

The templates (templates/face_model.npz) are learned without labels by
learn_templates(): start from a hand-drawn face, detect faces in the
dataset, keep detections where two eyes are visible, average them, repeat;
finally the edge features are split into 3 groups of similar faces (head
turned left / frontal / turned right) with k-means and each group is
averaged. Only averaging - no classifier is trained.

Main entry point
----------------
    r = process_image(load_image("photo.jpg"))
    r["found"], r["face"] (100x100 float32), r["box"], r["annotated"], r["face_vis"]
"""

import os
import glob
import numpy as np
import cv2

FACE_SIZE = (100, 100)                    # (h, w) of the output crop
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "templates", "face_model.npz")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif")


# ---------------------------------------------------------------------------
# Reading / writing images (RGB in memory)
# ---------------------------------------------------------------------------
def resolve_image_path(path):
    """Accept a path with or without its extension (Windows hides them)."""
    path = str(path).strip().strip('"').strip("'")
    if os.path.isfile(path):
        return path
    matches = [p for p in glob.glob(glob.escape(path) + ".*")
               if p.lower().endswith(IMAGE_EXTS)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise IOError("Several files match %s - add the extension" % path)
    raise IOError("File not found: %s" % path)


def load_image(path):
    """Read an image file as an RGB uint8 array (works with any filename)."""
    path = resolve_image_path(path)
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("Not a readable image (use jpg / png / webp / bmp): %s" % path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(path, img):
    """Save an RGB or grayscale uint8 array (folders are created)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        raise IOError("Could not save %s" % path)
    buf.tofile(path)


def to_gray(img):
    """RGB or grayscale image -> float32 grayscale."""
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return img.astype(np.float32)


def is_color(img):
    """False for grayscale photos (also gray photos stored as 3 channels)."""
    if img.ndim != 3:
        return False
    a = img[::4, ::4].astype(np.int16)
    return bool(np.abs(a[..., 0] - a[..., 1]).max() > 8 or
                np.abs(a[..., 1] - a[..., 2]).max() > 8)


def clip_box(box, W, H):
    """Round a box (x, y, w, h) and keep it inside a W x H image."""
    x, y, w, h = [int(round(v)) for v in box]
    x = max(0, min(x, W - 1)); y = max(0, min(y, H - 1))
    return (x, y, max(1, min(w, W - x)), max(1, min(h, H - y)))


# ---------------------------------------------------------------------------
# 1. Skin segmentation + morphology + connected components
# ---------------------------------------------------------------------------
def skin_mask(img):
    """
    Skin pixels (uint8 0/1) = inside BOTH colour rules:
      YCrCb : Cr 137..175, Cb 85..127
      HSV   : hue 0..50 or 340..360 degrees (OpenCV stores hue / 2),
              saturation 0.10..0.70, brightness >= 0.20
    """
    ycc = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb),
                      (0, 137, 85), (255, 175, 127))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue = cv2.inRange(hsv, (0, 26, 51), (25, 178, 255)) | \
          cv2.inRange(hsv, (170, 26, 51), (180, 178, 255))
    return ((ycc > 0) & (hue > 0)).astype(np.uint8)


def clean_mask(mask, open_k=3, close_k=5):
    """Opening removes speckle (wood grain, noise); closing fills the holes
    of eyes / mouth and joins the face into one region."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))


def skin_regions(img, f=4, min_area_frac=0.01, aspect_range=(0.7, 3.0),
                 min_fill=0.35, max_width_frac=0.5):
    """
    Skin mask on a 1/f size copy -> clean -> connected components.
    Each region larger than min_area_frac of the image is returned with
    face_like = True when its bounding box passes the filters
        aspect ratio h / w in aspect_range  (face + neck = upright oval)
        fill = area / box area >= min_fill
        width <= max_width_frac * image width (rejects wide wooden walls)
    Returns (regions, labels, cleaned_mask), all at the 1/f size; region
    boxes are in full-size pixels.
    """
    H, W = img.shape[:2]
    small = cv2.resize(img, (W // f, H // f), interpolation=cv2.INTER_AREA)
    mask = clean_mask(skin_mask(small))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    Hs, Ws = mask.shape
    regions = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area_frac * Hs * Ws:
            continue
        aspect, fill = h / float(w), area / float(w * h)
        regions.append(dict(box=(x * f, y * f, w * f, h * f), area=int(area) * f * f,
                            face_like=bool(aspect_range[0] <= aspect <= aspect_range[1]
                                           and fill >= min_fill
                                           and w <= max_width_frac * Ws)))
    return regions, labels, mask


# ---------------------------------------------------------------------------
# 2. Edge-direction (HOG-style) features
# ---------------------------------------------------------------------------
# Brightness depends on lighting and skin tone; the DIRECTION of edges does
# not: eyebrows, eyes and mouth give horizontal edges, the sides of the face
# vertical ones, for everyone. Unsigned directions (0..180 deg) also ignore
# which side of an edge is brighter.
HOG_CELL = 4               # pixels per cell
HOG_BINS = 9               # orientation bins over 0..180 degrees
HOG_WIN = (12, 10)         # face window in cells (48 x 40 px, h / w = 1.2)
HOG_GROUPS = 3             # number of face templates


def hog_cells(gray, cell=HOG_CELL, nb=HOG_BINS):
    """
    Histogram of gradient directions in every cell x cell block, shape
    (H // cell, W // cell, nb). Each pixel votes with sqrt(|gradient|) into
    its 2 nearest direction bins; each cell is then divided by the energy of
    its 3 x 3 cell neighbourhood and clipped at 0.3, which makes the feature
    robust to contrast and lighting.
    """
    g = np.asarray(gray, np.float32)
    Hc, Wc = g.shape[0] // cell, g.shape[1] // cell
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)       # central differences
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx[:Hc * cell, :Wc * cell], gy[:Hc * cell, :Wc * cell],
                               angleInDegrees=True)
    mag = np.sqrt(mag)
    pos = np.mod(ang, 180.0) * (nb / 180.0)              # unsigned direction
    b0 = np.floor(pos).astype(np.int64)
    w1 = pos - b0
    b0 %= nb
    b1 = (b0 + 1) % nb
    base = (((np.arange(Hc * cell) // cell) * Wc)[:, None]
            + (np.arange(Wc * cell) // cell)[None, :]) * nb
    n = Hc * Wc * nb
    hist = (np.bincount((base + b0).ravel(), (mag * (1 - w1)).ravel(), n) +
            np.bincount((base + b1).ravel(), (mag * w1).ravel(), n))
    hist = hist.reshape(Hc, Wc, nb).astype(np.float32)
    energy = cv2.boxFilter((hist ** 2).sum(-1), -1, (3, 3), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    return np.minimum(hist / (np.sqrt(np.maximum(energy, 0))[..., None] + 1e-3), 0.3)


def hog_window_feature(gray, box):
    """HOG feature (HOG_WIN cells x HOG_BINS) of one face box."""
    x, y, w, h = [float(v) for v in box]
    mx, my = w / HOG_WIN[1], h / HOG_WIN[0]              # one cell of margin
    x0, y0 = int(round(x - mx)), int(round(y - my))
    x1, y1 = int(round(x + w + mx)), int(round(y + h + my))
    H, W = gray.shape
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    g = cv2.copyMakeBorder(np.asarray(gray, np.float32), pad, pad, pad, pad,
                           cv2.BORDER_REPLICATE)
    sub = g[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    size = ((HOG_WIN[1] + 2) * HOG_CELL, (HOG_WIN[0] + 2) * HOG_CELL)
    return hog_cells(cv2.resize(sub, size, interpolation=cv2.INTER_LINEAR))[1:-1, 1:-1]


def unit(T):
    """Zero-mean, unit-norm copy (so a dot product is an NCC)."""
    T = np.asarray(T, np.float64) - np.mean(T)
    return T / (np.linalg.norm(T) + 1e-12)


def hog_search(gray, templates, heights, peaks_per_scale=2):
    """
    Sliding-window NCC between the HOG map of the image and every template,
    for every face height in `heights` (the image is rescaled so that face
    fits the template). Each window keeps its best template. Returns the
    `peaks_per_scale` best windows of each scale as dict(box, hog).
    """
    Ts = np.asarray(templates, np.float32)
    Ts = Ts[None] if Ts.ndim == 3 else Ts
    th, tw, nb = Ts.shape[1:]
    n = th * tw * nb
    ones = np.ones((th, tw), np.float32)
    H, W = gray.shape
    out = []
    for hgt in heights:
        s = th * HOG_CELL / float(hgt)
        if s > 1.5:                                  # face smaller than template
            continue
        Hs, Ws = int(H * s), int(W * s)
        if Hs < (th + 1) * HOG_CELL or Ws < (tw + 1) * HOG_CELL:
            continue
        F = hog_cells(cv2.resize(gray, (Ws, Hs), interpolation=cv2.INTER_LINEAR))
        if F.shape[0] < th or F.shape[1] < tw:
            continue
        corr = np.stack([sum(cv2.matchTemplate(np.ascontiguousarray(F[..., b]),
                                               np.ascontiguousarray(T[..., b]),
                                               cv2.TM_CCORR) for b in range(nb))
                         for T in Ts]).max(0)
        s1 = cv2.matchTemplate(F.sum(-1), ones, cv2.TM_CCORR)
        s2 = cv2.matchTemplate((F * F).sum(-1), ones, cv2.TM_CCORR)
        score = corr / np.sqrt(np.maximum(s2 - s1 ** 2 / n, 1e-9))
        for _ in range(peaks_per_scale):
            yy, xx = np.unravel_index(np.argmax(score), score.shape)
            if not np.isfinite(score[yy, xx]):
                break
            out.append(dict(box=(xx * HOG_CELL / s, yy * HOG_CELL / s,
                                 tw * HOG_CELL / s, th * HOG_CELL / s),
                            hog=float(score[yy, xx])))
            score[max(0, yy - th // 2):yy + th // 2 + 1,
                  max(0, xx - tw // 2):xx + tw // 2 + 1] = -np.inf
    return out


# ---------------------------------------------------------------------------
# Brightness template (the mean face) and the eye check
# ---------------------------------------------------------------------------
TEMPLATE_SIZE = (36, 30)      # (h, w) of the brightness template


def standardize(v):
    v = np.asarray(v, np.float32)
    return (v - v.mean()) / (v.std() + 1e-8)


def synthetic_face(size=TEMPLATE_SIZE):
    """Hand-drawn 'average face' to start learning from: bright oval, dark
    eyebrows / eyes / nostrils / mouth, bright nose ridge."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy = (yy + 0.5) / h; xx = (xx + 0.5) / w
    t = 1.0 - 0.6 * (((xx - 0.5) / 0.55) ** 2 + ((yy - 0.5) / 0.75) ** 2)

    def blob(cx, cy, sx, sy, amp):
        return amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    for cx in (0.29, 0.71):
        t -= blob(cx, 0.30, 0.10, 0.035, 0.7)    # eyebrows
        t -= blob(cx, 0.40, 0.08, 0.040, 0.9)    # eyes
    t += blob(0.5, 0.55, 0.06, 0.12, 0.25)       # nose ridge
    t -= blob(0.5, 0.66, 0.10, 0.03, 0.4)        # nostrils
    t -= blob(0.5, 0.79, 0.16, 0.035, 0.7)       # mouth
    return standardize(t)


def brightness_ncc(gray, box, template):
    """NCC between the box content (resized to the template) and the template."""
    x, y, w, h = box
    patch = cv2.resize(gray[y:y + h, x:x + w], template.shape[::-1],
                       interpolation=cv2.INTER_LINEAR)
    return float(cv2.matchTemplate(patch, template.astype(np.float32),
                                   cv2.TM_CCOEFF_NORMED)[0, 0])


def eye_score(gray, box):
    """
    Two eyes visible? In the box, the darkest spot of the left half and of
    the right half of the eye band must be darker than the cheeks and at
    about the same height. Higher = more face-like (used while learning).
    """
    H, W = gray.shape
    x, y, w, h = clip_box(box, W, H)
    if w < 4 or h < 4:
        return -1.0
    f = standardize(cv2.resize(gray[y:y + h, x:x + w], (50, 60)))
    f = cv2.blur(f, (3, 3))
    band = f[15:33]                                   # eye band
    left, right = band[:, 5:24], band[:, 26:45]
    cheek = np.median(f[33:45, 10:40])
    yl = np.unravel_index(left.argmin(), left.shape)[0]
    yr = np.unravel_index(right.argmin(), right.shape)[0]
    return float(min(cheek - left.min(), cheek - right.min()) - 2.0 * abs(yl - yr) / 18.0)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class FaceDetector:
    """
        det = FaceDetector()             # loads templates/face_model.npz
        box, info = det.detect(img)      # box = (x, y, w, h) or None

    info: method ("hog+skin" | "hog" | "none"), hog, ncc, score,
          n_skin_regions (face-like skin regions found)
    """

    def __init__(self, templates=None, mean_face=None, face_frac=(0.12, 0.95),
                 n_scales=18, w_skin=0.2, w_int=0.2, tol=0.03, min_score=0.5,
                 skin_f=4, model_path=DEFAULT_MODEL):
        if templates is None:
            d = np.load(model_path)
            templates, mean_face = d["hog"], d["template"]
        self.templates = np.asarray(templates, np.float32)
        self.mean_face = np.asarray(mean_face, np.float32)
        self.face_frac, self.n_scales = face_frac, n_scales
        self.w_skin, self.w_int = w_skin, w_int
        self.tol = tol                  # "near-best" score range
        self.min_score = min_score      # below: no face (~98% of faces score above)
        self.skin_f = skin_f

    def detect(self, img):
        img = np.ascontiguousarray(img)
        gray = to_gray(img)
        H, W = gray.shape
        info = dict(method="none", hog=None, ncc=None, score=None, n_skin_regions=0)

        skin_ii = None
        color = is_color(img)
        if color:
            regions, _, mask = skin_regions(img, f=self.skin_f)
            info["n_skin_regions"] = sum(r["face_like"] for r in regions)
            full = cv2.resize(mask.astype(np.float32), (mask.shape[1] * self.skin_f,
                              mask.shape[0] * self.skin_f), interpolation=cv2.INTER_NEAREST)
            skin_full = np.zeros((H, W), np.float32)
            skin_full[:full.shape[0], :full.shape[1]] = full[:H, :W]
            skin_ii = cv2.integral(skin_full, sdepth=cv2.CV_64F)

        heights = np.geomspace(self.face_frac[0], self.face_frac[1], self.n_scales) * H
        cands = hog_search(gray, self.templates, heights)
        for c in cands:
            x, y, w, h = c["box"] = clip_box(c["box"], W, H)
            c["skin"] = 0.0
            if skin_ii is not None:
                c["skin"] = (skin_ii[y + h, x + w] - skin_ii[y, x + w]
                             - skin_ii[y + h, x] + skin_ii[y, x]) / float(w * h)
            c["ncc"] = brightness_ncc(gray, c["box"], self.mean_face)
            c["score"] = c["hog"] + self.w_skin * c["skin"] + self.w_int * c["ncc"]
        if not cands:
            return None, info
        top = max(c["score"] for c in cands)
        best = max((c for c in cands if c["score"] >= top - self.tol),
                   key=lambda c: c["box"][3])          # largest near-best box
        info.update(hog=best["hog"], ncc=best["ncc"], score=float(best["score"]))
        if best["score"] < self.min_score:
            return None, info                          # nothing face-like enough
        info["method"] = "hog+skin" if color else "hog"
        return best["box"], info


# ---------------------------------------------------------------------------
# Learning the templates (no labels, no classifier: only averaging)
# ---------------------------------------------------------------------------
def group_templates(F, k, iterations=20, min_size=0.08, seed=0):
    """
    k-means on face features with NCC as similarity: split the faces into k
    groups of similar faces and return each group's mean (k, th, tw, nb).
    Groups with fewer than min_size of the faces are dropped.
    """
    X = np.stack([unit(f).ravel() for f in F])
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):                              # k-means++ start
        d = 1 - np.max(X @ np.stack(C).T, axis=1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.stack(C)
    for _ in range(iterations):
        assign = np.argmax(X @ C.T, axis=1)
        newC = np.stack([unit(X[assign == j].mean(0)) if np.any(assign == j) else C[j]
                         for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    assign = np.argmax(X @ C.T, axis=1)
    keep = [j for j in range(k) if np.mean(assign == j) >= min_size]
    return C[keep].reshape((len(keep),) + F.shape[1:]).astype(np.float32)


def learn_templates(paths, iterations=3, min_eye=0.8, k=HOG_GROUPS,
                    save_path=DEFAULT_MODEL, verbose=True):
    """
    1. start: edge template and mean face of the hand-drawn synthetic face
    2. detect a face in every image; keep the boxes where two eyes are
       visible (eye_score >= min_eye); average their edge features (and
       mirror images) and their grayscale crops -> new templates; repeat
    3. split the final edge features into k groups (k-means) -> k templates
    """
    imgs = [load_image(p) for p in paths]
    grays = [to_gray(im) for im in imgs]
    face = synthetic_face()
    canvas = np.full((3 * 60, 3 * 50), float(face.mean()), np.float32)
    canvas[60:120, 50:100] = cv2.resize(face, (50, 60))
    templates, mean_face = unit(hog_window_feature(canvas, (50, 60, 50, 60))), face
    for it in range(iterations + 1):
        # while learning, every face size is searched (8%..95%)
        det = FaceDetector(templates, mean_face, face_frac=(0.08, 0.95), min_score=-np.inf)
        F, crops = [], []
        for img, g in zip(imgs, grays):
            box, _ = det.detect(img)
            if box is None or eye_score(g, box) < min_eye:
                continue
            x, y, w, h = box
            F.append(hog_window_feature(g, box))
            F.append(hog_window_feature(g[:, ::-1].copy(), (g.shape[1] - x - w, y, w, h)))
            crops.append(standardize(cv2.resize(g[y:y + h, x:x + w], TEMPLATE_SIZE[::-1])))
        F = np.stack(F)
        mean_face = standardize(np.mean(crops, axis=0))
        last = it == iterations
        templates = group_templates(F, k) if last else unit(F.mean(0))
        if verbose:
            print("learning round %d: %d faces with two eyes visible" % (it + 1, len(crops)))
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path, hog=templates, template=mean_face)
    return templates, mean_face


# ---------------------------------------------------------------------------
# 5. Output crop
# ---------------------------------------------------------------------------
def crop_face(img, box, size=FACE_SIZE):
    """Crop -> grayscale -> resize to `size` -> zero mean / unit std (float32)."""
    gray = to_gray(img)
    x, y, w, h = clip_box(box, gray.shape[1], gray.shape[0])
    face = cv2.resize(gray[y:y + h, x:x + w], size[::-1], interpolation=cv2.INTER_LINEAR)
    return standardize(face)


def to_uint8(face):
    """Normalised face -> 0..255 uint8, for saving / display."""
    return cv2.normalize(np.asarray(face, np.float32), None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)


def draw_box(img, box, color=(0, 255, 0), thickness=3):
    """Copy of the image (as RGB) with the box drawn."""
    out = np.ascontiguousarray(img, dtype=np.uint8).copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    x, y, w, h = [int(v) for v in box]
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), color, thickness)
    return out


# ---------------------------------------------------------------------------
# Single entry point (frontend / pipeline)
# ---------------------------------------------------------------------------
_DEFAULT_DETECTOR = None
MIN_FACE_PX = 20           # faces smaller than this (original pixels) = "no face"


def process_image(img, detector=None, work_size=640):
    """
    Detect + crop the face in ONE image (any size; RGB, RGBA or grayscale).

        r = process_image(load_image(path))
        r["found"]      True if a face was found
        r["face"]       100x100 float32 normalised face -> recognizer
        r["box"]        (x, y, w, h) in the original image
        r["annotated"]  RGB copy of the image with the box drawn
        r["face_vis"]   100x100 uint8 crop, for display
        r["info"]       method / hog / ncc / score
    No face: found False; face, box and face_vis are None and annotated is
    the plain image.

    The photo is resized so its longer side is `work_size` for detection
    (and tiny photos enlarged); the crop is taken from the original.
    """
    global _DEFAULT_DETECTOR
    if detector is None:
        if _DEFAULT_DETECTOR is None:
            _DEFAULT_DETECTOR = FaceDetector()
        detector = _DEFAULT_DETECTOR

    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]                               # drop alpha
    if img.dtype != np.uint8:
        img = img.astype(np.float64)
        if img.size and img.max() <= 1.0:                # float image in 0..1
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(img)        # OpenCV needs a normal memory layout

    H, W = img.shape[:2]
    scale = min(work_size / float(max(H, W)), max(1.0, 200.0 / float(min(H, W))))
    work = img
    if scale != 1.0:
        work = cv2.resize(img, (int(round(W * scale)), int(round(H * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    box, info = detector.detect(work)
    if box is not None:
        box = clip_box([v / scale for v in box], W, H)
        if min(box[2], box[3]) < MIN_FACE_PX:
            box, info = None, dict(info, method="none")
    if box is None:
        rgb = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return dict(found=False, face=None, box=None, info=info,
                    annotated=rgb.copy(), face_vis=None)
    face = crop_face(img, box)
    return dict(found=True, face=face, box=box, info=info,
                annotated=draw_box(img, box, thickness=max(2, round(max(H, W) / 200))),
                face_vis=to_uint8(face))


# ---------------------------------------------------------------------------
# Dataset helpers (Georgia Tech face database: "Georgia dataset/sXX/NN.jpg")
# ---------------------------------------------------------------------------
def list_dataset(root):
    """Sorted list of (path, label), label = person index (0-based)."""
    items = []
    people = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    for label, s in enumerate(people):
        for p in sorted(glob.glob(os.path.join(root, s, "*.jpg"))):
            items.append((p, label))
    return items


def process_dataset(root, detector=None, out_dir=None, verbose=True):
    """
    Detect + crop every image of the dataset. Returns dict with faces
    (N, 100, 100) float32, labels (N,), paths, boxes (N, 4), methods and
    missed (images with no face found, left out of faces / labels).
    If out_dir is given, the crops are also saved as out_dir/sXX/NN.png.
    """
    detector = detector or FaceDetector()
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
            name = os.path.splitext(os.path.basename(p))[0] + ".png"
            save_image(os.path.join(out_dir, os.path.basename(os.path.dirname(p)), name),
                       to_uint8(face))
        if verbose and (i + 1) % 50 == 0:
            print("  processed %d / %d" % (i + 1, len(items)))
    return dict(faces=np.stack(faces), labels=np.array(labels), paths=paths,
                boxes=np.array(boxes), methods=methods, missed=missed)
