# CV-final_project — Face Detection & Preprocessing (Member 1)

Face detection for the **Georgia Tech face database** (50 people × 15 colour
photos, 640×480). It finds the face in a photo and outputs a standardised
crop for the recognition part (PCA / eigenfaces, Member 2).

**No trained model or pre-built detector is used** (no Haar cascades, no
YuNet, no neural network). OpenCV is used only for standard image
operations: colour conversion, thresholding, morphology, connected
components, resizing, gradients and template matching. The face templates
are learned from the dataset itself, by averaging.

---

## Files

| File / folder | What it is |
|---|---|
| `detector.py` | The detector (skin, morphology, connected components, edge templates, cropping) |
| `run_detection.py` | Runs the detector on the whole dataset and saves the crops and figures |
| `compare_skin.py` | Bayes skin detection from the lecture, compared with the fixed ranges (figure `output/figures/skin_fixed_vs_bayes.png`) |
| `templates/face_model.npz` | Face templates learned from the dataset (3 edge templates + 1 mean face). Delete it to re-learn |
| `output/faces_dataset.npz` | **Input for Member 2:** `faces` (750, 100, 100), `labels` (750,), `paths`, `boxes` (x, y, w, h), `methods`. `run_detection.py` now stores `paths` relative to the project folder (`Georgia dataset/s01/01.jpg`); the current file was made before that change and still holds absolute paths from the original machine, so use `detector.resolve_dataset_path(p)` to open them |
| `output/faces/sXX/NN.png` | Every cropped face, for viewing |
| `output/figures/` | Pipeline stages, example detections, crops, learned templates |
| `Georgia dataset/sXX/NN.jpg` | The dataset (50 people × 15 photos) |

## How to run

```
cd backend
pip install -r requirements.txt
python run_detection.py
```

All project code, the dataset, `templates/` and `output/` live in `backend/`;
the paths in this README are relative to that folder.

About 1.5 min for the dataset (plus about 3.5 min the first time, to learn
the templates).

Using it on one photo (for example from the frontend):

```python
import detector as D

r = D.process_image(D.load_image("photo.jpg"))
if r["found"]:
    r["face"]       # 100x100 float32, normalised -> give to the recognizer
    r["box"]        # (x, y, w, h) in the original photo
    r["annotated"]  # the photo with a green box drawn on it
    r["face_vis"]   # 100x100 uint8 version of the crop, for display
else:
    # no face in the photo: box / face are None -> show "No face detected"
    pass
```

`load_image` accepts jpg, png, webp, bmp, tif, and the file extension can be
left out of the path. `process_image` accepts colour, grayscale, RGBA,
uint8, 16-bit and float (0..1 or 0..255) images of any size; an empty or
extremely thin image simply gives "no face". All dtype handling is in
`detector.as_uint8`.

---

## What was done

### 1. Skin segmentation (colour images)
- RGB → **YCrCb** and **HSV** (`cv2.cvtColor`).
- A pixel is skin if Cr ∈ [137, 175], Cb ∈ [85, 127] **and** its hue,
  saturation and brightness are in skin range (`cv2.inRange`).
- The lecture's **Bayes / MAP skin detection** was also built and compared
  (`compare_skin.py`, see "Skin: fixed ranges vs Bayes" below). The fixed
  ranges worked better, so the detector uses them.

### 2. Cleaning the skin mask
- **Opening** (3×3) removes small noise, **closing** (5×5) fills the holes of
  the eyes and mouth (`cv2.morphologyEx`).
- The **skin fraction** of each candidate box is measured on this cleaned
  mask and is one term of the score (section 3).
- **Connected components** (`cv2.connectedComponentsWithStats`); regions
  above a **minimum area** are labelled face-like or not by **aspect
  ratio**, **fill ratio** and **maximum width**. This label is for
  information only: it is counted (`info["n_skin_regions"]`) and drawn in
  the pipeline figure, but it does **not** change the score or the chosen
  box (the skin fraction uses the whole cleaned mask, so skin-coloured
  wood counts as skin too; the edge templates are what reject it).

### 3. Finding the face: multi-scale template matching
Skin alone is not enough: wood, walls and furniture in this dataset are skin
coloured. So the face is found by **template matching**:

- **Edge-direction features (HOG-style, main cue):** gradients with
  `cv2.Sobel`, directions with `cv2.cartToPolar`; each 4×4-pixel cell gets a
  histogram of edge directions (9 bins), normalised by its neighbours, so it
  is robust to lighting, colour cast and skin tone.
- **Learning the templates without labels:** start from a hand-drawn face,
  find a face in each training photo, keep only the boxes where two eyes are
  visible, average them into a new template, and repeat 3 times.
- **3 templates instead of 1:** the final learned faces (and their mirror
  images) are split into **3 groups of similar faces** with k-means, and
  each group is averaged (head turned left, frontal, turned right). Every
  window keeps its best match of the 3. Only grouping and averaging: **no
  classifier or model is trained**.
- **Multi-scale search:** the scale list has 18 face heights, geometric
  from 12% to 95% of the image height, and for each the image is resized so
  that face fits the template; the templates slide over it with
  **normalised cross-correlation** (`cv2.matchTemplate`). A scale is only
  searched if the window plus one cell of margin fits in the resized image
  (face ≤ ~92% of the height), so the 95% scale is never used: the face
  heights **actually searched are 12%–84%** (17 scales).
- **Score** = edge NCC + 0.2 × skin fraction + 0.2 × brightness NCC (with the
  learned mean face). Among candidates within 0.03 of the best score, the
  **largest** box is kept (stops the detector picking just part of the face).

### 4. Edge cases
- Score below **0.5** → **"no face found"**: no box, no crop (instead of
  guessing a box).
- Faces smaller than 20 px → treated as no face.
- Grayscale photos → the edge and brightness parts still work (skin is
  skipped).
- Large photos are shrunk for detection (longer side 640 px), tiny photos
  are enlarged (towards a shorter side of 200 px, longer side at most
  640 px); the crop is always cut from the
  original photo. The dataset run (`process_dataset`) uses the same
  `process_image` code path; for the 640×480 photos the scale is exactly 1.

### 5. Output
Each face is cropped, converted to **grayscale**, resized to **100×100** and
**intensity-normalised** (mean 0, std 1).

---

## Results

**All numbers in this table are a manual visual check, with no script:**
the boxes were looked at by eye, and there are no ground-truth boxes in
the repository. A box counts as correct only if it contains both eyes, the
nose and the mouth. A box on the background, an ear, a cheek, or one that
cuts off the mouth counts as wrong.

What *is* reproducible: `run_detection.py` finds a box in all 750 photos,
and the test suite (`tests/`) checks that re-running the detector gives
exactly the boxes stored in `output/faces_dataset.npz`. The image-level
detection ROC is computed by `run_evaluation.py` (Member 3).

The rows on unseen people, harder conditions, internet photos and no-person
pictures come from separate one-off experiments (for example templates
learned on subjects 1–25 only). Their code and images are **not** in the
repository: `run_detection.py` always learns from photos 01, 04, 07, 10, 13
of all 50 subjects, so these rows cannot be re-run as they are.

| Test (manual visual check, no script) | Result |
|---|---|
| **Whole dataset** (750 photos, all found; includes the 250 photos 01/04/07/10/13 used to learn the templates) | **750 / 750 correct** |
| **People never seen while learning:** templates learned only on subjects 1–25, tested on **all 375 photos of subjects 26–50** | **373 / 375 correct (99.5 %)** — s37/05 (box on the background), s42/10 (box on the neck) |
| **Same unseen people, harder conditions:** 868 images made from the photos of subjects 26–50 (darkened, low contrast, warm / cool tint, mirrored, grayscale, close-up, small face) | **857 / 868 correct (98.7 %)** — 4 wrong boxes, 7 missed |
| Photos from the internet (4 people) | 4 / 4 correct |
| Pictures with no person (cats, app screenshot, 2 shape scenes) | 4 / 4 correctly "no face"; a cartoon (Pink Panther) was wrongly given a box |
| Speed (not a visual check; measured on the original machine) | about 0.12 s per photo |

Testing on people the detector never learned from shows it does **not just
memorise the dataset** (no overfitting). All test photos come from the same
camera and rooms, so they show the detector works on **new people**, not
that it works in completely different places (only a few internet photos
were tried for that).

### Skin: fixed ranges vs Bayes

`compare_skin.py` builds the lecture's Bayes skin classifier:
P(skin | colour) = P(colour | skin) P(skin) / P(colour), with
P(colour | skin) and P(colour | not skin) learned as RGB colour histograms
(32 levels per channel) and P(skin) = 0.5. A pixel is skin if
P(skin | colour) > 0.5 (MAP). No pixels were labelled by hand: skin pixels
are taken from inside the faces the detector found (photos 01, 04, 07, 10,
13 of every person, only faces with two eyes visible), non-skin pixels from
well left / right of the face (at any height) or above it.

We also tried the detector with Bayes as its skin step instead of the fixed
ranges. **Manual visual check, no script:** the detector-with-Bayes variant
is not in the repository (`compare_skin.py` only draws the comparison
figure), so this table cannot be re-run.

| (manual visual check, no script) | Fixed ranges (used) | Bayes |
|---|---|---|
| Whole dataset | **750 / 750** | 746 / 750 |
| Unseen people | **373 / 375** | 370 / 375 |
| Harder conditions | **857 / 868** | 836 / 868 |

Bayes learns the exact skin colours of these photos. That rejects more of
the wooden background, but it also misses parts of faces that are darker
or lit differently, and it fails on photos with a warm or cool colour cast,
because those colours never appeared in its training pixels. The fixed
ranges are broader and cope better. (Bayes using only the chroma Cr, Cb
instead of RGB was also tried; it was worse on the normal photos.)

---

## Problems we still have

1. **False alarms on cluttered backgrounds with no person:** on strips of
   the dataset's bookshelves / walls with no face in them, about 4 in 10
   still get a (usually small) "face" box (35 of 81, manual check). Photos that contain a
   person are not affected - the real face scores higher. A cartoon (Pink
   Panther) was also reported as a face. Raising the 0.5 cut-off would
   reduce this but reject more real faces; fixing it properly needs a
   trained face / non-face classifier, which we chose not to use.
2. **Hard lighting:** most remaining misses are on very dark, grayscale or
   strongly tinted photos.
3. **Tilted and turned heads:** the 3 templates cover slightly turned heads,
   but not full side profiles.
4. **Only faces 12%–84% of the image height are searched.** Allowing
   smaller faces made the detector pick small background spots more often
   on this dataset. Faces taller than ~84% of the image (tight close-ups)
   are not searched either, because the largest (95%) scale does not fit
   (see section 3); such photos can get a box that is too small, or no face.
5. **One face per photo:** the detector returns only the best face. Group
   photos give just one person.
6. **Dataset bias:** most people in Georgia Tech are light / medium skin tone,
   photographed in the same rooms and lighting. The detector may be less
   reliable for darker skin tones and very different scenes. Using edges as
   the main cue reduces this but does not remove it.

---

# Member 2 — PCA / Eigenfaces Recognition

Face recognition with **eigenfaces** (Turk & Pentland 1991), written from
scratch in NumPy (`np.linalg.eigh` only; no sklearn / OpenCV).

## Files

| File / folder | What it is |
|---|---|
| `pca_recognizer.py` | `EigenfaceRecognizer` (`fit`, `transform`, `reconstruct`, `distances`, `predict`, `score`, `save`/`load`) + `train_test_split_per_class` |
| `run_pca.py` | Aligns the faces, runs the experiments, saves results and figures |
| `output/pca/aligner.npz` | Alignment template (`FaceAligner.load(...)`), learned from the training photos |
| `output/pca/faces_aligned.npz` | Same rows / keys as `faces_dataset.npz`, crops cut from the aligned boxes (+ `detector_boxes`); used by the evaluation and the web app |
| `output/pca/split.npz` | `train_idx`, `test_idx` (indices into `faces_dataset.npz`) |
| `output/pca/eigenface_model.npz` | The fitted recognizer (`EigenfaceRecognizer.load(...)`) |
| `output/pca/recognition_results.npz` | **Input for Member 3:** `distances` (248 × 500, test → every train face), `class_distances` (248 × 50, test → closest face of each person), `test_labels`, `train_labels`, `classes`, `pred`, `nn_dist`, `k`, accuracy-vs-k arrays |
| `output/pca/summary.txt` | All numbers below |
| `align.py` / `run_align.py` | Fine alignment of the detector boxes before PCA, and the experiment comparing it with plain detector crops (see the last section) |
| `output/align/` | Alignment results: `summary.txt`, `results.npz`, `aligner_seed0.npz`, figures |
| `output/pca/figures/` | mean face + eigenfaces, eigenvalue spectrum / explained variance, reconstruction vs k, accuracy vs k, 2-D projection, example right / wrong matches |

## How to run

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
cd backend
pip install -r requirements.txt   # numpy, opencv-python, matplotlib (+ the web API packages)
python run_detection.py           # Member 1, ~1.5 min (~5 min the first time, to learn the templates)
python run_pca.py                 # Member 2, ~7 min (with alignment; --no-align: ~10 s, plain crops)
python run_evaluation.py          # Member 3, ROC / metrics for the model run_pca.py saved
```

```python
from pca_recognizer import EigenfaceRecognizer
rec = EigenfaceRecognizer.load("output/pca/eigenface_model.npz")
pred, dist = rec.predict(r["face"])                  # r = D.process_image(...)
pred, dist = rec.predict(r["face"], threshold=45.0)  # distance > 45 -> label -1 (unknown)
```

## Method

1. Flatten each 100×100 crop → **X** (N × 10000), mean face **μ**, centred **A = X − μ**.
2. Instead of the 10000 × 10000 covariance **AᵀA**, solve the small
   **L = AAᵀ** (N × N) with `np.linalg.eigh`: if **Lv = λv** then
   **AᵀA(Aᵀv) = λ(Aᵀv)**.
3. Sort eigenvalues descending, drop the ~0 one (A is centred → rank N − 1):
   **500 training faces → 500 eigenvalues → 499 eigenfaces**.
4. **U = AᵀV**, each column normalised to length 1 (checked: UᵀU = I,
   eigenvalues equal the squared singular values of A to 1e-15).
5. Keep the top **k** eigenfaces; project **w = (x − μ)U_k**.
6. Recognise by the **nearest training face (Euclidean distance)** in
   eigenface space.

## Protocol

- **Duplicate photos removed:** `s19/14` is pixel-identical to `s19/08` and
  `s19/15` to `s19/11`. Keeping them could put a photo in test and its exact
  copy in train (a free correct match), so the copies are dropped → 748 faces.
- **Split per person (seed 0):** 10 photos train, rest test → **500 / 248**.
- **k is chosen without the test set:** the training photos are split again
  7 / 3 per person (5 random splits) and the k with the best mean validation
  accuracy is used. The test set selects nothing: it is used once, at that k
  (the accuracy-vs-k curve and the skip comparison are for the report only).
- **Stability:** the whole protocol is repeated on 10 random train / test
  splits (seeds 0–9), with k re-chosen on validation splits of each split's
  own training set, so no test photo influences k.

## Results

| | |
|---|---|
| Eigenvalues | 500 × 500 L → 499 non-zero |
| k for 90 / 95 / 99 % variance | 161 / 252 / 410 |
All numbers use the **aligned crops** (see the last section); the template
is learned from the training photos only.

| | |
|---|---|
| Eigenvalues | 500 × 500 L → 499 non-zero |
| k for 90 / 95 / 99 % variance | 178 / 267 / 417 |
| **Chosen k (validation)** | **32** (61 % of the variance) |
| **Test accuracy (rank-1)** | **71.4 %** (177 / 248) |
| 10 random splits (aligner and k re-fitted per split) | 71.3 % ± 2.9 % (66.5 – 77.8; chosen k 26 – 150) |
| Same split without alignment (plain detector crops) | 58.1 % (k = 50) |
| Test accuracy at k = 267 (95 % variance) | 67.7 % |
| Best test accuracy of any k (for reference, not used) | 75.8 % (k = 47) |
| Dropping first 1 / 2 / 3 eigenfaces | 66.9 / 66.9 / 64.9 % (worse) |
| Mean NN distance: correct / wrong matches | 29.1 / 36.6 |
| Verification (run_evaluation.py): AUC / EER | 0.956 / 11.8 % (was 0.932 / 14.5 % without alignment) |

- Accuracy peaks around k ≈ 30–50 and then **falls**: 95 % variance
  (k = 267) gives 67.7 %, less than k = 32. The extra eigenfaces mostly
  code small, person-independent detail (noise for recognition).
- Dropping the first eigenfaces (a known trick for lighting) does **not**
  help here, most likely because Member 1's crops are already normalised to mean 0 /
  std 1, which removes most of the global lighting change.
- Wrong matches have larger distances than correct ones, so a distance
  threshold can reject some of them (Member 3's ROC).

## Limitations

- The remaining ~29 % errors come mostly from the photos themselves: the 15 photos of a
  person differ a lot in **pose, expression and lighting**, and PCA finds the
  directions of largest variance, which are mostly lighting / pose, not
  identity (see `projection_2d.png`: people are mixed in the first 2 dimensions).
- Recognition depends on alignment: all 750 detection crops contain the
  face, but the box position and size still vary with head tilt and pose,
  and PCA compares the crops pixel by pixel. Fine alignment (below) raises
  accuracy from 57.8 % to 71.3 %; the alignment search is limited to ±8 %
  shift / ±10 % scale, so larger framing errors are not corrected.
- Nearest neighbour with 10 photos per person; people never seen in training
  can only be rejected with a distance threshold.

## Experiment: fine alignment before PCA (`align.py`)

**Question:** is the low accuracy partly caused by detection? All 750 boxes
contain the face, but how each face is framed varies (position, size), and
eigenfaces compare crops pixel by pixel.

**Sensitivity check** (test boxes moved at random, training boxes unchanged):

| Test boxes changed by | Accuracy |
|---|---|
| nothing | 57.8 % |
| shift ±3 % / ±6 % / ±10 % of box width | 58.0 / 53.5 / **42.6 %** |
| scale ±10 % | 55.2 % |

A 10 % shift costs 15 points, so framing matters a lot.

**Method** (`align.py`, `FaceAligner`; no labels, no trained classifier):
1. Template = mean of the standardised **training** crops.
2. For each detector box, try centre shifts up to ±8 % of the box size and
   sizes 0.9–1.1× (coarse grid, then a finer grid around the best) and keep
   the crop with the highest **normalised cross-correlation** with the template.
3. Re-compute the template from the aligned training crops; repeat (2 rounds).
   The search always stays around the original detector box.
4. Test photos are aligned once to the final template. Crops are made with
   `detector.crop_face`, exactly like the detector's own output.

```
python run_align.py            # ~8 min -> output/align/
```

**Results** (same protocol as above: template from training photos only,
k chosen on validation, 10 random splits, same splits for both rows):

| Crops | Accuracy |
|---|---|
| Detector boxes (baseline) | 57.8 % ± 2.4 |
| **Aligned boxes** | **71.3 % ± 2.9** |
| Seed-0 split | 58.1 % → 71.4 % (53 test faces fixed, 20 broken, of 248) |

- Better on **10 / 10** splits, by +8.1 to +20.2 points (mean +13.5).
- Boxes moved by a median of 9 % of their width (90th percentile 18 %).
- Figures: `output/align/figures/alignment_examples.png` (detector crop vs
  aligned crop), `mean_face_before_after.png`.
- **Used by the whole pipeline:** `run_pca.py` aligns the faces (and writes
  `output/pca/aligner.npz`, `faces_aligned.npz`), `run_evaluation.py` and
  the web app read the aligned crops, and the API aligns every uploaded
  photo's detector box before recognising it (`/api/detect` still shows the
  detector's own box). `python run_pca.py --no-align` reproduces the
  unaligned model (58.1 %).
