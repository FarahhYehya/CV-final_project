"""
align.py  -  Member 2: fine alignment of detected faces before PCA.

Eigenfaces compare faces pixel by pixel, so the eyes, nose and mouth must sit
at the same pixels in every crop. The detector's boxes are correct (they
contain the face) but not always framed the same way: a shift of ~10 % of
the box width already costs ~15 accuracy points. This module refines each
detector box so that its crop matches a mean-face template as well as
possible.

    from align import FaceAligner
    al = FaceAligner().fit(train_grays, train_boxes)   # template from TRAINING photos only
    box = al.align_box(gray, det_box)                  # refined (x, y, w, h)
    face = al.crop(gray, det_box)                      # aligned 100x100 crop

Method (no labels, no trained classifier)
------
* Template = mean of the standardised training crops.
* For a box (x, y, w, h), try the crops whose centre is shifted by up to
  +-max_shift of the box size and whose size is scaled by up to +-max_scale,
  and keep the one with the highest normalised cross-correlation (NCC) with
  the template. Search is coarse-to-fine (a coarse grid, then a finer grid
  around the best coarse candidate).
* fit() repeats "align all training boxes -> template = mean of the aligned
  crops" for a few iterations, so the template gets sharper each time.
* The search is always centred on the ORIGINAL detector box, so boxes cannot
  drift away from the face over the iterations.

The crops are made with detector.crop_face (crop -> gray -> resize to
100x100 -> zero mean, unit std), exactly like the detector's own output.
"""

import numpy as np

import detector as D

COARSE_SHIFTS = np.linspace(-1.0, 1.0, 5)     # x max_shift, coarse grid
COARSE_SCALES = np.linspace(-1.0, 1.0, 3)     # x max_scale
FINE_STEPS = (-0.5, 0.0, 0.5)                 # x coarse step, refined around the best


def _box_at(box, dx, dy, ds):
    """Box with its centre moved by (dx, dy) box sizes and its size scaled by 1 + ds."""
    x, y, w, h = box
    s = 1.0 + ds
    cx, cy = x + w / 2.0 + dx * w, y + h / 2.0 + dy * h
    return (cx - w * s / 2.0, cy - h * s / 2.0, w * s, h * s)


class FaceAligner:
    """Refines face boxes by NCC search against a mean-face template.

    Parameters
    ----------
    max_shift : float   largest centre shift tried, as a fraction of box size
    max_scale : float   largest size change tried (0.10 -> 0.90x .. 1.10x)
    iterations : int    template-refinement rounds in fit()

    Attributes after fit
    --------------------
    template_ (100, 100) standardised mean face of the aligned training crops
    """

    def __init__(self, max_shift=0.08, max_scale=0.10, iterations=2):
        self.max_shift = max_shift
        self.max_scale = max_scale
        self.iterations = iterations

    # ------------------------------------------------------------------ fit
    def fit(self, grays, boxes):
        """Learn the template from training photos.

        Args:
            grays: list of (H, W) grayscale photos (any value range).
            boxes: (N, 4) detector boxes (x, y, w, h), one per photo.
        Returns:
            self. self.train_boxes_ holds the aligned training boxes.
        """
        boxes = np.asarray(boxes, dtype=np.float64)
        faces = np.stack([D.crop_face(g, b) for g, b in zip(grays, boxes)])
        self.template_ = D.standardize(faces.mean(0))
        aligned = boxes
        for _ in range(self.iterations):
            aligned = np.array([self.align_box(g, b) for g, b in zip(grays, boxes)])
            faces = np.stack([D.crop_face(g, b) for g, b in zip(grays, aligned)])
            self.template_ = D.standardize(faces.mean(0))
        self.train_boxes_ = aligned
        return self

    # ------------------------------------------------------------- aligning
    def score(self, gray, box):
        """NCC between the crop of `box` and the template (-1 .. 1)."""
        return float((D.crop_face(gray, box) * self.template_).mean())

    def align_box(self, gray, box):
        """Best box near `box` (coarse-to-fine NCC search). Returns (x, y, w, h)
        as floats; the unchanged box is always one of the candidates."""
        box = tuple(float(v) for v in box)
        sh, sc = self.max_shift, self.max_scale
        best, best_p = -np.inf, (0.0, 0.0, 0.0)
        for ds in COARSE_SCALES * sc:
            for dy in COARSE_SHIFTS * sh:
                for dx in COARSE_SHIFTS * sh:
                    v = self.score(gray, _box_at(box, dx, dy, ds))
                    if v > best:
                        best, best_p = v, (dx, dy, ds)
        step_s = sh * (COARSE_SHIFTS[1] - COARSE_SHIFTS[0])
        step_c = sc * (COARSE_SCALES[1] - COARSE_SCALES[0])
        bx, by, bs = best_p
        for fs in FINE_STEPS:
            for fy in FINE_STEPS:
                for fx in FINE_STEPS:
                    p = (bx + fx * step_s, by + fy * step_s, bs + fs * step_c)
                    v = self.score(gray, _box_at(box, *p))
                    if v > best:
                        best, best_p = v, p
        return _box_at(box, *best_p)

    def crop(self, gray, box):
        """Aligned 100x100 standardised crop for a detector box."""
        return D.crop_face(gray, self.align_box(gray, box))

    # ----------------------------------------------------------- save/load
    def save(self, path):
        np.savez_compressed(path, template=self.template_, max_shift=self.max_shift,
                            max_scale=self.max_scale, iterations=self.iterations)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            al = cls(float(d["max_shift"]), float(d["max_scale"]), int(d["iterations"]))
            al.template_ = d["template"]
        return al
