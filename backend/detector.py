"""
detector.py  -  Member 1: Face Detection & Preprocessing

No trained model or pre-trained detector is used. OpenCV is used only for
standard image operations (colour conversion, thresholding, morphology,
connected components, resizing, gradients, template matching); the face
knowledge comes from templates averaged from the dataset itself.

Pipeline for one image
----------------------
1. Skin segmentation (colour photos only): RGB -> YCrCb and HSV, skin =
   pixels inside fixed ranges in both (cv2.inRange), cleaned with
   morphological opening and closing. The skin FRACTION of each candidate
   box (measured on this cleaned mask) is one term of the score.
   Connected components of the mask are also labelled "face-like" or not
   (aspect ratio, fill, width), but that label is only counted
   (info["n_skin_regions"]) and drawn in the pipeline figure: it does NOT
   change the score or the chosen box.
2. Candidates: sliding window over an image pyramid in edge-direction
   (HOG-style) space, compared with 3 face templates by normalised
   cross-correlation (NCC). Edge directions do not depend on lighting,
   colour cast or skin tone, so they are the main cue. The scale list spans
   face heights of 12%-95% of the image height (18 scales), but a scale is
   only searched when the window plus one cell of margin fits in the
   rescaled image (face <= ~92% of the height), so the largest scale is
   skipped: the face heights actually searched are 12%-84%.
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

Image conventions
-----------------
Images in memory are RGB (or 2-D grayscale) numpy arrays. as_uint8() is the
single place that turns other dtypes into uint8 (float 0..1 or 0..255,
16-bit, bool); load_image() always gives uint8 RGB.

Main entry point
----------------
    r = process_image(load_image("photo.jpg"), FaceDetector())
    r["found"], r["face"] (100x100 float32), r["box"], r["annotated"], r["face_vis"]
"""

import os
import glob
import numpy as np
import cv2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_DIR, "Georgia dataset")
DEFAULT_MODEL = os.path.join(PROJECT_DIR, "templates", "face_model.npz")
FACE_SIZE = (100, 100)                    # (h, w) of the output crop
MIN_SCORE = 0.5                           # FaceDetector default: below this score = no face
SKIN_F = 4                                # skin mask computed at 1/SKIN_F size (speed)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif")
TEMPLATE_PHOTOS = (1, 4, 7, 10, 13)       # photo numbers used to learn templates / Bayes skin


# ---------------------------------------------------------------------------
# Reading / writing / converting images (RGB in memory)
# ---------------------------------------------------------------------------
def resolve_image_path(path):
    """Return an existing image path for `path`, which may lack its extension
    (Windows hides them). Raises IOError if no file or several files match."""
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
    """Read an image file -> (H, W, 3) uint8 RGB (works with any filename,
    including non-ASCII ones; 16-bit / gray / RGBA files become 8-bit RGB)."""
    path = resolve_image_path(path)
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("Not a readable image (use jpg / png / webp / bmp): %s" % path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def as_uint8(img):
    """
    Any image array -> uint8 with the same shape.
      uint8              returned unchanged (no copy)
      bool               False/True -> 0/255
      uint16/32/64       scaled from the full dtype range to 0..255
                         (16-bit photos are full range, so clipping would
                         make them almost white)
      signed integers    taken as 0..255 values and clipped
      float              NaN -> 0; if the max is <= 1 the image is taken as
                         0..1 and multiplied by 255; then clipped to 0..255
                         and truncated. (A float image that really is 0..255
                         but never brighter than 1 is ambiguous and would be
                         scaled up - such an image is black anyway.)
    """
    img = np.asarray(img)
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.bool_:
        return img.astype(np.uint8) * 255
    if np.issubdtype(img.dtype, np.unsignedinteger):
        scale = 255.0 / np.iinfo(img.dtype).max
        return np.round(img.astype(np.float64) * scale).astype(np.uint8)
    is_float = np.issubdtype(img.dtype, np.floating)
    img = np.nan_to_num(img.astype(np.float64), nan=0.0, posinf=255.0, neginf=0.0)
    if is_float and img.size and img.max() <= 1.0:      # float image in 0..1
        img = img * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def save_image(path, img):
    """Save an RGB or grayscale image (any dtype, see as_uint8); missing
    folders are created and a path without extension is saved as PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img = as_uint8(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        raise IOError("Could not save %s" % path)
    buf.tofile(path)


def to_gray(img):
    """
    (H, W, 3) RGB or (H, W) grayscale -> (H, W) float32 grayscale.
    A colour image is first converted to uint8 with as_uint8 (so float 0..1
    colour input works); a 2-D image is only cast to float32 and keeps its
    value range, because the pipeline also passes float gray maps here.
    """
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(np.ascontiguousarray(as_uint8(img)), cv2.COLOR_RGB2GRAY)
    return img.astype(np.float32)


GRAY_TOL = 8               # channel difference (0..255) still counted as gray (JPEG noise)


def is_color(img):
    """True for a real colour photo; False for 2-D images and for gray
    photos stored as 3 equal channels. Checks every 4th pixel for speed."""
    if img.ndim != 3 or img.size == 0:
        return False
    a = img[::4, ::4].astype(np.int16)
    return bool(np.abs(a[..., 0] - a[..., 1]).max() > GRAY_TOL or
                np.abs(a[..., 1] - a[..., 2]).max() > GRAY_TOL)


def clip_box(box, W, H):
    """Round a box (x, y, w, h) to ints and keep it inside a W x H image
    (at least 1 x 1 px). Returns a tuple of 4 ints."""
    x, y, w, h = [int(round(v)) for v in box]
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    return (x, y, max(1, min(w, W - x)), max(1, min(h, H - y)))


# ---------------------------------------------------------------------------
# 1. Skin segmentation + morphology + connected components
# ---------------------------------------------------------------------------
# OpenCV units: YCrCb channels 0..255; HSV hue = degrees / 2 (0..180),
# saturation and value 0..255.
SKIN_YCRCB = ((0, 137, 85), (255, 175, 127))        # Cr 137..175, Cb 85..127
SKIN_HSV = [((0, 26, 51), (25, 178, 255)),          # hue 0..50 deg, S 0.10..0.70, V >= 0.20
            ((170, 26, 51), (180, 178, 255))]       # hue 340..360 deg (red wraps around)


def skin_mask(img):
    """
    (H, W, 3) uint8 RGB -> (H, W) uint8 0/1 skin mask. A pixel is skin when
    it is inside BOTH colour rules:
      YCrCb : Cr 137..175, Cb 85..127
      HSV   : hue 0..50 or 340..360 degrees, saturation 0.10..0.70,
              brightness >= 0.20
    """
    ycc = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb), *SKIN_YCRCB)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue = cv2.inRange(hsv, *SKIN_HSV[0]) | cv2.inRange(hsv, *SKIN_HSV[1])
    return ((ycc > 0) & (hue > 0)).astype(np.uint8)


def clean_mask(mask, open_k=3, close_k=5):
    """Morphological clean-up of a 0/1 uint8 mask (same shape out).
    Opening removes speckle (wood grain, noise); closing fills the holes of
    eyes / mouth and joins the face into one region."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))


def skin_regions(img, f=4, min_area_frac=0.01, aspect_range=(0.7, 3.0),
                 min_fill=0.35, max_width_frac=0.5):
    """
    Skin mask on a 1/f size copy -> clean -> connected components.

    Each region larger than min_area_frac of the (small) image is returned
    as dict(box, area, face_like); face_like = True when its bounding box
    passes all of
        aspect ratio h / w in aspect_range  (face + neck = upright oval)
        fill = area / box area >= min_fill
        width <= max_width_frac * image width (rejects wide wooden walls)
    face_like is informational (counted by FaceDetector.detect, drawn in the
    pipeline figure); the detector's skin score uses the whole cleaned mask.

    Returns (regions, labels, cleaned_mask). labels and cleaned_mask have the
    1/f size (at least 1 x 1, so very thin images do not crash); region
    boxes and areas are in full-size pixels.
    """
    H, W = img.shape[:2]
    small = cv2.resize(img, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA)
    mask = clean_mask(skin_mask(small))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    Hs, Ws = mask.shape
    regions = []
    for i in range(1, n):                              # label 0 = background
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
HOG_BINS = 9               # orientation bins over 0..180 degrees; bin k is centred on k * 20 deg
HOG_WIN = (12, 10)         # face window in cells (48 x 40 px, h / w = 1.2)
HOG_GROUPS = 3             # number of face templates
HOG_CLIP = 0.3             # cap after block normalisation: one strong edge cannot dominate
HOG_MAX_UPSCALE = 1.5      # hog_search: do not enlarge the image more than this


def hog_cells(gray, cell=HOG_CELL, nb=HOG_BINS):
    """
    Histogram of gradient directions in every cell x cell block.

    gray: (H, W) array. Returns (H // cell, W // cell, nb) float32.
    Each pixel votes with sqrt(|gradient|) (softens very strong edges) into
    its 2 nearest direction bins (linear interpolation; bin k is centred on
    k * 180 / nb degrees of gradient direction). Each cell is then divided
    by the energy of its 3 x 3 cell neighbourhood and clipped at HOG_CLIP,
    which makes the feature robust to contrast and lighting.
    """
    g = np.asarray(gray, np.float32)
    Hc, Wc = g.shape[0] // cell, g.shape[1] // cell
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)       # central differences
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = cv2.cartToPolar(gx[:Hc * cell, :Wc * cell], gy[:Hc * cell, :Wc * cell],
                               angleInDegrees=True)
    mag = np.sqrt(mag)
    pos = np.mod(ang, 180.0) * (nb / 180.0)              # unsigned direction, in bins
    b0 = np.floor(pos).astype(np.int64)
    w1 = pos - b0                                        # share of the upper bin
    b0 %= nb
    b1 = (b0 + 1) % nb                                   # 180 deg wraps to bin 0
    # flat index (cell_row * Wc + cell_col) * nb of every pixel's cell
    base = (((np.arange(Hc * cell) // cell) * Wc)[:, None]
            + (np.arange(Wc * cell) // cell)[None, :]) * nb
    n = Hc * Wc * nb
    hist = (np.bincount((base + b0).ravel(), (mag * (1 - w1)).ravel(), n) +
            np.bincount((base + b1).ravel(), (mag * w1).ravel(), n))
    hist = hist.reshape(Hc, Wc, nb).astype(np.float32)
    energy = cv2.boxFilter((hist ** 2).sum(-1), -1, (3, 3), normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    return np.minimum(hist / (np.sqrt(np.maximum(energy, 0))[..., None] + 1e-3), HOG_CLIP)


def hog_window_feature(gray, box):
    """
    HOG feature of one face box: (HOG_WIN[0], HOG_WIN[1], HOG_BINS) float32.
    The box plus one cell of margin is resized to (HOG_WIN + 2) cells so the
    border cells are normalised with real neighbours, like in hog_search;
    the margin cells are then dropped. Boxes outside the image are padded
    by edge replication.
    """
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
    """Zero-mean, unit-norm float64 copy of T (same shape), so that a dot
    product of two such arrays is their NCC."""
    T = np.asarray(T, np.float64) - np.mean(T)
    return T / (np.linalg.norm(T) + 1e-12)


def _ncc_map(F, Ts):
    """
    NCC of every template window position on the HOG map F (Hc, Wc, nb),
    best template per position. Ts: (k, th, tw, nb) zero-mean unit-norm
    templates. Returns (Hc - th + 1, Wc - tw + 1).

    With a zero-mean unit-norm template T, NCC = sum(F_win * T) / ||F_win -
    mean(F_win)||; the denominator comes from window sums s1 = sum(F_win),
    s2 = sum(F_win^2): ||F_win - mean||^2 = s2 - s1^2 / n.
    """
    th, tw, nb = Ts.shape[1:]
    n = th * tw * nb
    ones = np.ones((th, tw), np.float32)
    corr = np.stack([sum(cv2.matchTemplate(np.ascontiguousarray(F[..., b]),
                                           np.ascontiguousarray(T[..., b]),
                                           cv2.TM_CCORR) for b in range(nb))
                     for T in Ts]).max(0)
    s1 = cv2.matchTemplate(F.sum(-1), ones, cv2.TM_CCORR)
    s2 = cv2.matchTemplate((F * F).sum(-1), ones, cv2.TM_CCORR)
    return corr / np.sqrt(np.maximum(s2 - s1 ** 2 / n, 1e-9))


def hog_search(gray, templates, heights, peaks_per_scale=2):
    """
    Multi-scale sliding-window NCC between the HOG map of the image and the
    templates.

    gray: (H, W) grayscale. templates: (th, tw, nb) or (k, th, tw, nb),
    zero-mean unit-norm. heights: face heights (px) to search; for each the
    image is rescaled so that face fits the template. A height is skipped
    when it needs an enlargement > HOG_MAX_UPSCALE, or when the rescaled
    image is smaller than the window plus one cell (so a face taller than
    th / (th + 1) of the image height, ~92 % for the 12-cell window, is
    never searched). Each window keeps its best template.

    Returns a list of dict(box=(x, y, w, h) float in image pixels, hog=NCC):
    the `peaks_per_scale` best windows of each searched scale (the area
    around each peak is suppressed before taking the next one).
    """
    Ts = np.asarray(templates, np.float32)
    Ts = Ts[None] if Ts.ndim == 3 else Ts
    th, tw = Ts.shape[1:3]
    H, W = gray.shape
    out = []
    for hgt in heights:
        s = th * HOG_CELL / float(hgt)               # image scale that fits this face
        if s > HOG_MAX_UPSCALE:                      # face much smaller than template
            continue
        Hs, Ws = int(H * s), int(W * s)
        if Hs < (th + 1) * HOG_CELL or Ws < (tw + 1) * HOG_CELL:
            continue
        F = hog_cells(cv2.resize(gray, (Ws, Hs), interpolation=cv2.INTER_LINEAR))
        score = _ncc_map(F, Ts)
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
MIN_EYE_SCORE = 0.8           # eye_score needed to trust a detection while learning


def standardize(v):
    """float32 copy with zero mean and unit std (same shape)."""
    v = np.asarray(v, np.float32)
    return (v - v.mean()) / (v.std() + 1e-8)


def synthetic_face(size=TEMPLATE_SIZE):
    """Hand-drawn 'average face' (size (h, w), standardized float32) to
    start learning from: bright oval, dark eyebrows / eyes / nostrils /
    mouth, bright nose ridge. Positions are fractions of the face box."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy = (yy + 0.5) / h
    xx = (xx + 0.5) / w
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


def start_templates():
    """Edge template (unit HOG feature) and brightness template of the
    hand-drawn face: the starting point of learn_templates. The face is
    drawn 50 x 60 px in the middle of a flat 3 x 3 canvas so the HOG margin
    cells around it see a plain background."""
    face = synthetic_face()
    canvas = np.full((3 * 60, 3 * 50), float(face.mean()), np.float32)
    canvas[60:120, 50:100] = cv2.resize(face, (50, 60))
    return unit(hog_window_feature(canvas, (50, 60, 50, 60))), face


def brightness_ncc(gray, box, template):
    """NCC (-1..1) between the box content of `gray`, resized to the
    template's shape, and the template. box must be inside the image."""
    x, y, w, h = box
    patch = cv2.resize(gray[y:y + h, x:x + w], template.shape[::-1],
                       interpolation=cv2.INTER_LINEAR)
    return float(cv2.matchTemplate(patch, template.astype(np.float32),
                                   cv2.TM_CCOEFF_NORMED)[0, 0])


def eye_score(gray, box):
    """
    Are two eyes visible in `box` of the (H, W) gray image? Higher = more
    face-like (used while learning; >= MIN_EYE_SCORE counts as two eyes).

    The box is resized to 50 x 60 px and standardized. In the eye band (rows
    15..32, i.e. 25 %-55 % of the face height) the darkest spot of the left
    half and of the right half must be darker than the cheeks (median of
    rows 33..44) and at about the same height. Score = the smaller of the
    two "cheek minus eye" contrasts (in std units) minus a penalty of 2 per
    full band height (18 rows) of vertical offset between the eyes.
    Returns -1 for boxes smaller than 4 px.
    """
    H, W = gray.shape
    x, y, w, h = clip_box(box, W, H)
    if w < 4 or h < 4:
        return -1.0
    f = standardize(cv2.resize(gray[y:y + h, x:x + w], (50, 60)))
    f = cv2.blur(f, (3, 3))                           # one dark pixel is not an eye
    band = f[15:33]                                   # eye band
    left, right = band[:, 5:24], band[:, 26:45]       # skip the nose bridge (cols 24-25)
    cheek = np.median(f[33:45, 10:40])
    yl = np.unravel_index(left.argmin(), left.shape)[0]
    yr = np.unravel_index(right.argmin(), right.shape)[0]
    return float(min(cheek - left.min(), cheek - right.min()) - 2.0 * abs(yl - yr) / 18.0)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
def _empty_info():
    """The `info` dict of a detection that found nothing."""
    return dict(method="none", hog=None, ncc=None, score=None, n_skin_regions=0)


class FaceDetector:
    """
        det = FaceDetector()             # loads templates/face_model.npz
        box, info = det.detect(img)      # box = (x, y, w, h) or None

    info: method ("hog+skin" | "hog" | "none"), hog, ncc, score,
          n_skin_regions (number of face-like skin regions; information only)

    Parameters
        templates, mean_face  edge templates (k, th, tw, nb) and brightness
                              template; loaded from model_path if None.
                              Templates must be zero-mean / unit-norm (unit()).
        face_frac, n_scales   the pyramid: n_scales face heights, geometric
                              between face_frac[0] and face_frac[1] times the
                              image height. Heights above ~92 % of the image
                              are skipped by hog_search, so with the default
                              (0.12, 0.95) and 18 scales the largest scale is
                              never searched (effective range 12 %-84 %). The
                              list is kept as is so the other 17 scales, and
                              so the results, stay exactly the same.
        w_skin, w_int         weights of skin fraction and brightness NCC
        tol                   candidates within tol of the best score are
                              "near-best"; the largest of them wins
        min_score             below this: no face (~98 % of faces score above)
        skin_f                skin mask computed at 1/skin_f size (speed)
    """

    def __init__(self, templates=None, mean_face=None, face_frac=(0.12, 0.95),
                 n_scales=18, w_skin=0.2, w_int=0.2, tol=0.03, min_score=MIN_SCORE,
                 skin_f=SKIN_F, model_path=DEFAULT_MODEL):
        if templates is None:
            d = np.load(model_path)
            templates, mean_face = d["hog"], d["template"]
        self.templates = np.asarray(templates, np.float32)
        self.mean_face = np.asarray(mean_face, np.float32)
        self.face_frac, self.n_scales = face_frac, n_scales
        self.w_skin, self.w_int = w_skin, w_int
        self.tol = tol
        self.min_score = min_score
        self.skin_f = skin_f

    def _skin_integral(self, img, info):
        """Integral image (H+1, W+1) float64 of the cleaned full-size skin
        mask, so the skin fraction of any box costs 4 lookups. Also stores
        the number of face-like regions in info."""
        H, W = img.shape[:2]
        f = self.skin_f
        regions, _, mask = skin_regions(img, f=f)
        info["n_skin_regions"] = sum(r["face_like"] for r in regions)
        full = cv2.resize(mask.astype(np.float32), (mask.shape[1] * f, mask.shape[0] * f),
                          interpolation=cv2.INTER_NEAREST)
        # the 1/f mask covers floor(W / f) * f columns: the last W % f
        # columns / rows have no skin information and count as non-skin
        skin_full = np.zeros((H, W), np.float32)
        skin_full[:full.shape[0], :full.shape[1]] = full[:H, :W]
        return cv2.integral(skin_full, sdepth=cv2.CV_64F)

    def _score(self, gray, cands, skin_ii):
        """Clip every candidate box to the image and add skin, ncc and the
        total score to its dict (in place)."""
        H, W = gray.shape
        for c in cands:
            x, y, w, h = c["box"] = clip_box(c["box"], W, H)
            c["skin"] = 0.0
            if skin_ii is not None:
                c["skin"] = (skin_ii[y + h, x + w] - skin_ii[y, x + w]
                             - skin_ii[y + h, x] + skin_ii[y, x]) / float(w * h)
            c["ncc"] = brightness_ncc(gray, c["box"], self.mean_face)
            c["score"] = c["hog"] + self.w_skin * c["skin"] + self.w_int * c["ncc"]

    def detect(self, img):
        """
        Find the best face in img ((H, W, 3) uint8 RGB or (H, W) grayscale).
        Returns (box, info): box = (x, y, w, h) ints inside the image, or
        None when there is no candidate or the best score < min_score.
        Empty images return (None, info).
        """
        img = np.ascontiguousarray(img)
        info = _empty_info()
        if img.size == 0:
            return None, info
        gray = to_gray(img)
        H, W = gray.shape

        color = is_color(img)
        skin_ii = self._skin_integral(img, info) if color else None

        heights = np.geomspace(self.face_frac[0], self.face_frac[1], self.n_scales) * H
        cands = hog_search(gray, self.templates, heights)
        if not cands:
            return None, info
        self._score(gray, cands, skin_ii)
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
    k-means on face features with NCC as similarity (spherical k-means on
    unit() vectors, k-means++ start): split the faces into k groups of
    similar faces and return each group's mean.

    F: (N, th, tw, nb) features. Returns (k', th, tw, nb) float32 unit-norm
    centres; groups with fewer than min_size of the faces are dropped, but
    the largest group is always kept (k' >= 1). k is capped at N.
    Raises ValueError for empty F or k < 1.
    """
    F = np.asarray(F)
    if len(F) == 0:
        raise ValueError("group_templates: no face features given")
    if k < 1:
        raise ValueError("group_templates: k must be >= 1, got %r" % (k,))
    k = min(int(k), len(F))
    X = np.stack([unit(f).ravel() for f in F])
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):                              # k-means++ start
        d = 1 - np.max(X @ np.stack(C).T, axis=1)      # NCC distance to nearest centre
        d = np.maximum(d, 0)
        p = d / d.sum() if d.sum() > 0 else None       # all identical -> uniform
        C.append(X[rng.choice(len(X), p=p)])
    C = np.stack(C)
    for _ in range(iterations):
        assign = np.argmax(X @ C.T, axis=1)
        newC = np.stack([unit(X[assign == j].mean(0)) if np.any(assign == j) else C[j]
                         for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    assign = np.argmax(X @ C.T, axis=1)
    sizes = np.array([np.mean(assign == j) for j in range(k)])
    keep = [j for j in range(k) if sizes[j] >= min_size] or [int(np.argmax(sizes))]
    return C[keep].reshape((len(keep),) + F.shape[1:]).astype(np.float32)


LEARN_FACE_FRAC = (0.08, 0.95)   # while learning, also smaller faces are searched


def _collect_eye_faces(det, imgs, grays, min_eye):
    """Detect a face in every image and keep those with two eyes visible.
    Returns (F, crops): HOG features of each kept box and of its mirror
    image (2 per face), and the standardized TEMPLATE_SIZE gray crops."""
    F, crops = [], []
    for img, g in zip(imgs, grays):
        box, _ = det.detect(img)
        if box is None or eye_score(g, box) < min_eye:
            continue
        x, y, w, h = box
        F.append(hog_window_feature(g, box))
        # mirrored photo: the box moves to x' = W - x - w
        F.append(hog_window_feature(g[:, ::-1].copy(), (g.shape[1] - x - w, y, w, h)))
        crops.append(standardize(cv2.resize(g[y:y + h, x:x + w], TEMPLATE_SIZE[::-1])))
    return F, crops


def learn_templates(paths, iterations=3, min_eye=MIN_EYE_SCORE, k=HOG_GROUPS,
                    save_path=DEFAULT_MODEL, verbose=True):
    """
    Learn the face templates from photos without labels:
    1. start: edge template and mean face of the hand-drawn synthetic face
    2. detect a face in every image (every score accepted); keep the boxes
       where two eyes are visible (eye_score >= min_eye); average their edge
       features (and mirror images) and their grayscale crops -> new
       templates; repeat (iterations + 1 detection passes in total)
    3. split the final edge features into k groups (k-means) -> k templates

    Detection here calls FaceDetector.detect on the full photos (no resize),
    which is what process_image does for the 640 x 480 dataset photos.
    Returns (templates (k', 12, 10, 9) float32, mean_face (36, 30) float32)
    and saves them to save_path (unless it is None). Raises RuntimeError if
    no photo passes the eye check in some round.
    """
    imgs = [load_image(p) for p in paths]
    grays = [to_gray(im) for im in imgs]
    templates, mean_face = start_templates()
    for it in range(iterations + 1):
        det = FaceDetector(templates, mean_face, face_frac=LEARN_FACE_FRAC, min_score=-np.inf)
        F, crops = _collect_eye_faces(det, imgs, grays, min_eye)
        if not crops:
            raise RuntimeError("learn_templates round %d: no detected face passed the eye "
                               "check (eye_score >= %g) in %d photos" % (it + 1, min_eye, len(imgs)))
        F = np.stack(F)
        mean_face = standardize(np.mean(crops, axis=0))
        last = it == iterations
        templates = group_templates(F, k) if last else unit(F.mean(0))
        if verbose:
            print("learning round %d: %d faces with two eyes visible" % (it + 1, len(crops)))
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        np.savez(save_path, hog=templates, template=mean_face)
    return templates, mean_face


# ---------------------------------------------------------------------------
# 5. Output crop
# ---------------------------------------------------------------------------
def crop_face(img, box, size=FACE_SIZE):
    """Crop box (clipped to the image) -> grayscale -> resize to `size`
    (h, w) -> zero mean / unit std. Returns (h, w) float32."""
    x, y, w, h = clip_box(box, img.shape[1], img.shape[0])
    gray = to_gray(img[y:y + h, x:x + w])                 # convert only the crop
    face = cv2.resize(gray, size[::-1], interpolation=cv2.INTER_LINEAR)
    return standardize(face)


def to_uint8(face):
    """Normalised face (any range) -> 0..255 uint8 by min-max stretch, for
    saving / display."""
    return cv2.normalize(np.asarray(face, np.float32), None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)


def draw_box(img, box, color=(0, 255, 0), thickness=3):
    """New (H, W, 3) uint8 RGB copy of img (any dtype, colour or 2-D gray)
    with the box (x, y, w, h) drawn; the input is not modified."""
    out = np.ascontiguousarray(as_uint8(img))
    out = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB) if out.ndim == 2 else out.copy()
    x, y, w, h = [int(v) for v in box]
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), color, thickness)
    return out


# ---------------------------------------------------------------------------
# Single entry point (frontend / pipeline)
# ---------------------------------------------------------------------------
MIN_FACE_PX = 20           # faces smaller than this (original pixels) = "no face";
                           # load-bearing for tiny inputs, which are enlarged and can score > 0.5
MIN_WORK_SIDE = 200        # tiny photos are enlarged until their shorter side is this


def prepare_image(img):
    """Any input image -> contiguous uint8, (H, W) gray or (H, W, 3) RGB:
    (H, W, 1) and gray + alpha (H, W, 2) keep the gray channel, alpha is
    dropped from RGBA, other dtypes go through as_uint8.
    Raises ValueError for any other shape."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] in (1, 2):
        img = img[..., 0]
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]                               # drop alpha
    if not (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 3)):
        raise ValueError("unsupported image shape %s" % (img.shape,))
    return np.ascontiguousarray(as_uint8(img))   # OpenCV needs a normal memory layout


def work_scale(H, W, work_size=640):
    """Detection scale for an H x W photo: the longer side becomes
    work_size, but a photo whose shorter side is below MIN_WORK_SIDE is
    enlarged to it instead (whichever factor is smaller wins)."""
    return min(work_size / float(max(H, W)), max(1.0, MIN_WORK_SIDE / float(min(H, W))))


def _no_face_result(img, info):
    """process_image result for "no face": the plain image as RGB."""
    rgb = img.copy() if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)  # also for 0-size
    return dict(found=False, face=None, box=None, info=info, annotated=rgb, face_vis=None)


def process_image(img, detector, work_size=640):
    """
    Detect + crop the face in ONE image (any size; RGB, RGBA or grayscale;
    uint8, 16-bit, bool or float - see as_uint8).

        r = process_image(load_image(path), FaceDetector())
        r["found"]      True if a face was found
        r["face"]       100x100 float32 normalised face -> recognizer
        r["box"]        (x, y, w, h) in the original image
        r["annotated"]  (H, W, 3) uint8 RGB copy of the image with the box drawn
        r["face_vis"]   100x100 uint8 crop, for display
        r["info"]       method / hog / ncc / score / n_skin_regions
    No face (also for an empty 0-size image): found False; face, box and
    face_vis are None and annotated is the plain image as RGB.

    The photo is resized by work_scale() for detection (longer side =
    work_size; tiny photos enlarged); the box is mapped back and the crop is
    taken from the original. Faces smaller than MIN_FACE_PX in the original
    are rejected. For 640 x 480 photos the scale is exactly 1, so the result
    equals detector.detect() on the photo.
    """
    img = prepare_image(img)
    H, W = img.shape[:2]
    if H == 0 or W == 0:
        return _no_face_result(img, _empty_info())

    scale = work_scale(H, W, work_size)
    work = img
    if scale != 1.0:
        size = (max(1, int(round(W * scale))), max(1, int(round(H * scale))))
        work = cv2.resize(img, size,
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    box, info = detector.detect(work)
    if box is not None:
        box = clip_box([v / scale for v in box], W, H)
        if min(box[2], box[3]) < MIN_FACE_PX:
            box, info = None, dict(info, method="none")
    if box is None:
        return _no_face_result(img, info)
    face = crop_face(img, box)
    return dict(found=True, face=face, box=box, info=info,
                annotated=draw_box(img, box, thickness=max(2, round(max(H, W) / 200))),
                face_vis=to_uint8(face))


# ---------------------------------------------------------------------------
# Dataset helpers (Georgia Tech face database: "Georgia dataset/sXX/NN.jpg")
# ---------------------------------------------------------------------------
def list_dataset(root):
    """Sorted list of (path, label) for root/sXX/*.jpg; label = 0-based
    person index in sorted folder order (s01 -> 0)."""
    items = []
    people = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    for label, s in enumerate(people):
        for p in sorted(glob.glob(os.path.join(root, s, "*.jpg"))):
            items.append((p, label))
    return items


def photo_number(path):
    """Photo number NN of a dataset path ".../sXX/NN.jpg" (either slash)."""
    return int(str(path).replace("\\", "/").split("/")[-1][:2])


def resolve_dataset_path(stored, data_root=DATASET_DIR, project_root=PROJECT_DIR):
    """
    Absolute local path of a dataset photo path as stored in faces_dataset.npz.
    New files store paths relative to the project ("Georgia dataset/s01/01.jpg");
    older files hold absolute paths from another machine. Tries, in order:
    an absolute path as is, a relative path under project_root, and
    data_root/sXX/NN.jpg rebuilt from the last two path parts.
    Raises IOError if none exists.
    """
    p = str(stored).replace("\\", "/")
    parts = [q for q in p.split("/") if q]
    candidates = [p] if os.path.isabs(p) else [os.path.join(project_root, p)]
    if len(parts) >= 2:
        candidates.append(os.path.join(data_root, parts[-2], parts[-1]))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise IOError("Dataset photo not found: %s (looked in %s)" % (stored, data_root))


def process_dataset(root, detector, out_dir=None, verbose=True):
    """
    Detect + crop every image of the dataset with process_image (the same
    code path as the frontend). Returns dict with faces (N, 100, 100)
    float32, labels (N,), paths, boxes (N, 4) int, methods and missed
    (images with no face found, left out of faces / labels).
    If out_dir is given, the crops are also saved as out_dir/sXX/NN.png.
    Raises RuntimeError if no face is found at all.
    """
    items = list_dataset(root)
    faces, labels, paths, boxes, methods, missed = [], [], [], [], [], []
    for i, (p, lab) in enumerate(items):
        r = process_image(load_image(p), detector)
        if not r["found"]:
            missed.append(p)
            continue
        faces.append(r["face"]); labels.append(lab); paths.append(p)
        boxes.append(r["box"]); methods.append(r["info"]["method"])
        if out_dir:
            name = os.path.splitext(os.path.basename(p))[0] + ".png"
            save_image(os.path.join(out_dir, os.path.basename(os.path.dirname(p)), name),
                       r["face_vis"])
        if verbose and (i + 1) % 50 == 0:
            print("  processed %d / %d" % (i + 1, len(items)))
    if not faces:
        raise RuntimeError("process_dataset: no face found in %d images under %s"
                           % (len(items), root))
    return dict(faces=np.stack(faces), labels=np.array(labels), paths=paths,
                boxes=np.array(boxes), methods=methods, missed=missed)
