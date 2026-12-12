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
| `templates/face_model.npz` | Face templates learned from the dataset (used by the detector) |
| `templates/skin_model.npz` | Bayes skin-colour model (only used for a comparison figure) |
| `output/faces_dataset.npz` | **Input for Member 2:** `faces` (750, 100, 100), `labels` (750,), `paths`, `boxes` (x, y, w, h), `methods` |
| `output/faces/sXX/NN.png` | Every cropped face, for viewing |
| `output/figures/` | Pipeline stages, example detections, crops, learned templates |
| `gt_db/` | The dataset (download separately) |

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
- **Edge-direction template (HOG-style, main cue):** each 4×4-pixel cell gets
  a histogram of gradient directions (9 bins), normalised by its neighbours
  so it is robust to lighting and skin tone. The face template is the average
  of these features over the learned faces (and their mirror images).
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

| Test | Result |
|---|---|
| Faces found in the dataset | **750 / 750** |
| Correct crops (checked by eye, 120 crops of 8 people) | **118 / 120** |
| **People never seen while learning** (learned on subjects 1–25, tested on 26–50, including darkened, low-contrast, colour-shifted, grayscale, mirrored, close-up and small-face versions) | **about 91 % correct boxes** |
| Earlier brightness-only version, same test | 82.7 % (0 % on small faces) |
| Real faces wrongly rejected by the "no face" cut-off | about 2 % |
| Photos from the internet (4 people) | 4 / 4 found |
| Photos with no person (cats, app screenshot, shapes) | correctly "no face" |
| Speed | about 0.5 s per photo, about 5.5 min for the dataset |

The detector was tested on people it never learned from to make sure it
does **not just memorise the dataset** (no overfitting).

---

## Problems we still have

1. **Two bad crops in the dataset:** subject 5 photo 7 (box on the wooden
   wall) and subject 6 photo 1 (box on the bookshelf). The background there
   has strong face-like edges and skin-like colour.
2. **Boxes sometimes sit a bit high** on close-up photos and cut off part of
   the chin.
3. **False alarms on patterns:** a cartoon (Pink Panther) was reported as a
   face, with the box on the patterned shirt (score 0.52, just over the 0.5
   cut-off). Raising the cut-off would fix this but would also reject more
   real faces.
4. **Turned heads (side profile), strong shadows and very small faces** can be
   missed. The template is a frontal face, so this is a limit of the method.
5. **One face per photo:** the detector returns only the best face. Group
   photos give just one person.
6. **Dataset bias:** most people in Georgia Tech are light / medium skin tone,
   photographed in the same rooms and lighting. The skin thresholds and
   templates are learned from them, so the detector may be less reliable for
   darker skin tones and very different scenes. Using edges as the main cue
   reduces this but does not remove it.
7. **Speed:** about 0.5 s per photo in pure NumPy. Fine for one photo at a
   time, slow for video.
