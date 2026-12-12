# CV-final_project — Face Detection & Preprocessing (Member 1)

Face detection for the **Georgia Tech face database** (50 people × 15 colour
photos, 640×480). It finds the face in a photo and outputs a standardised
crop for the recognition part (PCA / eigenfaces, Member 2).

**Everything is written from scratch in NumPy.** OpenCV is used only to read
and save image files; no OpenCV image processing and no trained model or
pre-built detector is used.

---

## Files

| File / folder | What it is |
|---|---|
| `detector.py` | The detector: all the functions (skin, morphology, connected components, templates, edge features, cropping) |
| `run_detection.py` | Runs the detector on the whole dataset and saves the crops and figures |
| `templates/face_model.npz` | Face templates learned from the dataset (3 edge templates + 1 brightness template) |
| `templates/skin_model.npz` | Bayes skin-colour model (only used for a comparison figure) |
| `output/faces_dataset.npz` | **Input for Member 2:** `faces` (750, 100, 100), `labels` (750,), `paths`, `boxes` (x, y, w, h), `methods` |
| `output/faces/sXX/NN.png` | Every cropped face, for viewing |
| `output/figures/` | Pipeline stages, example detections, crops, learned templates |
| `output/checks/` | **The by-eye check sheets** behind the Results numbers (red frame = counted as wrong / missed): `dataset_*.jpg` (all 750), `unseen_*.jpg` (375 photos of people never seen), `harder_*.jpg` (darkened / tinted / grayscale / ... versions) |
| `Georgia dataset/sXX/NN.jpg` | The dataset (50 people × 15 photos) |

## How to run

```
pip install numpy opencv-python matplotlib
python run_detection.py
```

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
left out of the path. `process_image` accepts colour, grayscale, RGBA and
float images of any size.

---

## What was done

### 1. Skin segmentation (colour images)
- RGB → **YCbCr** and **HSV** conversion written by hand.
- A pixel is skin if Cb ∈ [85, 127], Cr ∈ [137, 175] and its hue,
  saturation and brightness are in skin range.
- A **Bayes / MAP skin model** (colour histograms, learned from the images
  without labels) was also built and compared. It gave more bad crops than
  the fixed thresholds, so the thresholds are used and Bayes is kept only for
  the comparison figure.

### 2. Cleaning the skin mask
- **Opening and closing** (erosion / dilation) implemented with integral
  images, to remove small noise and fill holes.
- **Connected components** with two-pass union-find labelling.
- Each blob is filtered by **aspect ratio**, **fill ratio**, **minimum area**
  and **maximum width**, to keep only face-like regions.

### 3. Finding the face: multi-scale template matching
Skin alone is not enough: wood, walls and furniture in this dataset are skin
coloured. So the face is found by **template matching**:

- **Learning the template without labels:** it starts from a hand-drawn
  synthetic face, detects faces with it, averages the best detections into a
  new template, and repeats 3 times.
- **Edge-direction templates (HOG-style, main cue):** each 4×4-pixel cell
  gets a histogram of gradient directions (9 bins), normalised by its
  neighbours so it is robust to lighting and skin tone.
- **3 templates instead of 1:** the edge features of the learned faces (and
  their mirror images) are split into **3 groups of similar faces** with
  k-means (similarity = NCC), and each group is averaged. The groups came out
  as head turned left, frontal, and head turned right. Every window is
  compared with all 3 and keeps its best match. This is only grouping and
  averaging: **no classifier or model is trained**.
- **Multi-scale search:** an image pyramid of 18 sizes (face height 8%–95% of
  the image), sliding **normalised cross-correlation (NCC)** at each scale.
- **Score** = edge NCC + 0.2 × skin fraction + 0.2 × brightness NCC.
  Among candidates within 0.03 of the best score, the **largest** box is kept
  (stops the detector picking just part of the face).

### 4. Edge cases
- Score below **0.5** → **"no face found"**: no box, no crop (instead of
  guessing a box).
- Faces smaller than 20 px → treated as no face.
- Grayscale photos → the edge and brightness parts still work (skin is
  skipped).
- Large photos are shrunk (with averaging, to avoid noise) for detection,
  tiny photos are enlarged; the crop is always cut from the original photo.

### 5. Output
Each face is cropped, converted to **grayscale**, resized to **100×100**
(bilinear, written by hand) and **intensity-normalised** (mean 0, std 1).

---

## Results

**Every result below was checked by eye** (twice; the sheets are in
`output/checks/`, so anyone can re-check them): each crop was looked at and
counted as correct only if the box contains both eyes, the nose and the
mouth. A box on the background, on an ear, on a cheek, or one that cuts off
the mouth counts as wrong.

| Test | Result |
|---|---|
| **Whole dataset** (750 photos, all found) | **741 / 750 correct (98.8 %)** |
| **People never seen while learning:** templates learned only on subjects 1–25, tested on **all 375 photos of subjects 26–50** (nothing filtered out) | **373 / 375 correct (99.5 %)** |
| **Same unseen people, harder conditions:** 868 test images **made from** the photos of subjects 26–50: 66 photos × 9 versions each (original, darkened, low contrast, warm tint, cool tint, mirrored, grayscale, close-up, small face) = 594, plus 274 other original photos | **853 / 868 correct (98.3 %)** — 7 wrong boxes, 8 missed |
| Photos from the internet (4 people) | 4 / 4 correct |
| Pictures with no person (cats, app screenshot, 2 shape scenes) | 4 / 4 correctly "no face"; a cartoon (Pink Panther) was wrongly given a box |
| Speed | about 0.55 s per photo, about 7 min for the dataset |

Testing on people the detector never learned from shows it does **not just
memorise the dataset** (no overfitting).

How the tests were made:
- **Unseen people** = the dataset split in half by person. A separate copy
  of the detector learned its templates only from subjects 1–25; it was
  then tested on subjects 26–50, whose photos it never saw. (The detector
  that is handed in, `templates/face_model.npz`, learned from all 50.)
- **Harder conditions** are edited copies of the subject 26–50 photos, not
  new photos. Only photos where an earlier detector version had already
  found the face were used, so 35 of the 375 photos were left out; the
  373 / 375 test above has no photos left out and is the cleaner number.
- All test photos come from the same camera and rooms, so they show the
  detector works on **new people**, not that it works in completely
  different places (only 4 internet photos were tried for that).

The 9 wrong crops in the dataset: s14/04 (ear), s24/03 and s24/12 (skin of
the neck / cheek), s25/02 (wall), s31/12 (bookshelf), s27/09 and s29/07
(tiny box on the cheek), s07/09 and s38/02 (tilted head, mouth cut off).

Harder conditions, per type (correct / 66; the 274 other photos: 273):

| original | mirror | close-up | small face | low contrast | warm | cool | dark | grayscale |
|---|---|---|---|---|---|---|---|---|
| 66 | 66 | 65 | 66 | 64 | 64 | 64 | 63 | 62 |

### 1 vs more templates

Same 868-photo test (this comparison was scored automatically against
boxes from an earlier detector version, not by eye, so only the
*difference* between the rows matters):

| Templates | Correct | Missed | Wrong box | False "face" on 86 no-face pictures |
|---|---|---|---|---|
| 1 | 96.8 % | 12 | 16 | 32 |
| **3 (used)** | **98.0 %** | 8 | 9 | 36 |
| 5 | 98.3 % | 6 | 9 | 37 |

3 was chosen: almost all of the gain, fewer false alarms than 5, and faster.
On the whole dataset, going from 1 to 3 templates fixed 8 bad crops and
broke 3 (checked by eye).

---

## Problems we still have

1. **False alarms on cluttered backgrounds with no person:** on strips of
   the dataset's bookshelves / walls with no face in them, about 4 in 10
   still get a (usually small) "face" box (36 of 81 strips; 31 with one
   template). Photos that contain a person are not affected - the real face
   scores higher. Clean no-face pictures (cats, screenshots, shapes) are
   rejected correctly. A cartoon (Pink Panther) was also reported as a face,
   box on its patterned shirt. Raising the 0.5 cut-off would reduce this but
   would reject more real faces; fixing it properly needs a trained
   face / non-face classifier, which we chose not to use.
2. **Tilted heads:** the box can end up too tight or on part of the face
   (s07/09, s38/02 cut off the mouth). Some close-ups also cut off part of
   the chin.
3. **Hard lighting:** most remaining misses are on very dark or grayscale
   photos (62–63 of 66 correct).
4. **Turned heads (side profile), strong shadows and very small faces** can be
   missed. The 3 templates cover slightly turned heads, but not full
   profiles, so this is a limit of the method.
5. **One face per photo:** the detector returns only the best face. Group
   photos give just one person.
6. **Dataset bias:** most people in Georgia Tech are light / medium skin tone,
   photographed in the same rooms and lighting. The skin thresholds and
   templates are learned from them, so the detector may be less reliable for
   darker skin tones and very different scenes. Using edges as the main cue
   reduces this but does not remove it.
7. **Speed:** about 0.55 s per photo in pure NumPy. Fine for one photo at a
   time, slow for video.

---

# Member 2 — PCA / Eigenfaces Recognition

Face recognition with **eigenfaces** (Turk & Pentland 1991), written from
scratch in NumPy (`np.linalg.eigh` only; no sklearn / OpenCV).

## Files

| File / folder | What it is |
|---|---|
| `pca_recognizer.py` | `EigenfaceRecognizer` (`fit`, `transform`, `reconstruct`, `distances`, `predict`, `score`, `save`/`load`) + `train_test_split_per_class` |
| `run_pca.py` | Runs the experiments, saves results and figures |
| `output/pca/split.npz` | `train_idx`, `test_idx` (indices into `faces_dataset.npz`) |
| `output/pca/eigenface_model.npz` | The fitted recognizer (`EigenfaceRecognizer.load(...)`) |
| `output/pca/recognition_results.npz` | **Input for Member 3:** `distances` (248 × 500, test → every train face), `class_distances` (248 × 50, test → closest face of each person), `test_labels`, `train_labels`, `classes`, `pred`, `nn_dist`, `k`, accuracy-vs-k arrays |
| `output/pca/summary.txt` | All numbers below |
| `output/pca/figures/` | mean face + eigenfaces, eigenvalue spectrum / explained variance, reconstruction vs k, accuracy vs k, 2-D projection, example right / wrong matches |

## How to run

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # numpy, opencv-python, matplotlib
python run_detection.py           # Member 1, ~5 min (only if faces_dataset.npz is missing)
python run_pca.py                 # Member 2, ~10 s
```

```python
from pca_recognizer import EigenfaceRecognizer
rec = EigenfaceRecognizer.load("output/pca/eigenface_model.npz")
pred, dist = rec.predict(r["face"])                  # r = D.process_image(...)
pred, dist = rec.predict(r["face"], threshold=45.0)  # label -1 = unknown person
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
  accuracy is used. The test set is used once, at that k.

## Results

| | |
|---|---|
| Eigenvalues | 500 × 500 L → 499 non-zero |
| k for 90 / 95 / 99 % variance | 153 / 242 / 403 |
| **Chosen k (validation)** | **39** (70 % of the variance) |
| **Test accuracy (rank-1)** | **56.0 %** (139 / 248) |
| Same k, 10 different random splits | 56.5 % ± 1.7 % (53.2 – 59.7) |
| Test accuracy at k = 242 (95 % variance) | 54.8 % |
| Best test accuracy of any k (for reference, not used) | 58.1 % (k = 108) |
| Dropping first 1 / 2 / 3 eigenfaces | 52.0 / 50.0 / 51.6 % (worse) |
| Mean NN distance: correct / wrong matches | 40.3 / 48.3 |

- Accuracy rises fast up to k ≈ 30–40 and then stays flat: more eigenfaces
  only add noise, so 95 % variance (k = 242) is no better than k = 39.
- Dropping the first eigenfaces (a known trick for lighting) does **not**
  help here, because Member 1's crops are already normalised to mean 0 /
  std 1, which removes most of the global lighting change.
- Wrong matches have larger distances than correct ones, so a distance
  threshold can reject some of them (Member 3's ROC).

## Limitations

- ~56 % is typical for plain eigenfaces on Georgia Tech: the 15 photos of a
  person differ a lot in **pose, expression and lighting**, and PCA finds the
  directions of largest variance, which are mostly lighting / pose, not
  identity (see `projection_2d.png`: people are mixed in the first 2 dimensions).
- Recognition depends on alignment: of the 9 bad crops from detection, the
  3 that fall in the test set (s14/04, s24/03, s24/12) are all misrecognised;
  the other 6 are in the training set, where they add noise.
- Nearest neighbour with 10 photos per person; people never seen in training
  can only be rejected with a distance threshold.
