# Object Size Measurement

Python/OpenCV pipeline that estimates object dimensions in centimeters and
millimeters from a photograph containing an object of known size. Tasks 1–3
(preprocessing, object detection, and measurement) are available as Python
functions and a Flask web workbench. The interface is named Object-SM and does
not require sign-in or login.

## Object-SM web workbench

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. If PowerShell blocks environment activation,
use the explicit interpreter commands below instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Always run pytest with the same interpreter:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
 The interface supports bundled samples, diskuploads, phone camera/gallery input, and browser camera capture. It uses the
existing core modules; no measurement math is duplicated in the web layer.
The workbench includes a Light / Dark toggle. The choice is stored in
`localStorage` under `object-sm-theme`; a first visit follows the browser's
system preference. Camera capture requires `localhost` or HTTPS and a browser
permission grant.

### Web endpoints

- `GET /` — Object-SM workbench.
- `GET /api/samples` — bundled sample image metadata.
- `GET /api/sample/<filename>` — load an existing sample preview.
- `POST /api/measure` — measure a multipart upload, JSON base64 image, or bundled sample.
- `GET /api/preview/<session_id>/<stage>` — original, edge, or annotated preview.
- `GET /api/export/image/<session_id>` — download the annotated PNG.
- `GET /api/export/json/<session_id>` — download a JSON measurement payload with scale, reference index, objects, and warnings.
- `GET /api/export/csv/<session_id>` — download CSV measurements.

`POST /api/measure` accepts `reference_width_cm` and optional
`reference_height_cm`, `min_size_cm`, `min_area`, and `reference_index` fields.
It returns `pixels_per_cm`, `reference_index`, `objects`, `warnings`, detected
count, and preview URLs. Invalid requests return JSON `error` responses.

Camera sessions use browser `getUserMedia` only. Captured frames are sent to
Flask and no camera lock is retained by the server. Uploaded images and exports
are kept only for the short-lived application session or HTTP response.

## Requirements and setup
Python 3.9 or later is recommended. Install compatible current releases with:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` specifies minimum versions rather than locking to a
particular operating system or Python patch release.

## Project layout

```text
object-size-measurement/
├── images_test/                 # Six sample photographs
├── results/                     # Generated CLI images and CSVs
├── preprocess.py                # Grayscale, blur, Canny, morphological close
├── detect.py                    # Contours and oriented rectangles
├── measure.py                   # Scale, dimensions, annotation, CSV export
├── app.py                       # Flask API and web app entrypoint
├── templates/index.html         # Object-SM workbench markup
├── static/styles.css            # Three-color responsive UI
├── static/app.js                # Source flows, canvas/table sync, exports
├── test_images.py               # Sample-image checks and CLI
├── test_final.py                # Preprocessing checks/comparison and CLI
├── test_detect.py               # Detection unit tests
├── test_measure.py              # Measurement and integration unit tests
├── test_pipeline_mesure.py      # End-to-end test and CLI
├── test_flask_app.py            # Flask routes and image/export tests
├── requirements.txt
└── README.md
```

Bundled samples: `objet_simple.jpg`, `objets_multiples.jpg`,
`objet reference.jpg`, `objects.jpg`, `objects2.jpg`, and `fond complexe.jpg`.
The image-check script checks all six. The preprocessing CLI and measurement
pipeline currently process `objects.jpg` and `objects2.jpg`.

Importing the Python modules or test scripts does not create result directories
or write output files. The standalone preprocessing and comparison CLIs create
their output directories only when run. The measurement CLI defaults to
`results/mesures`; pass `--output-dir` to choose another location.

## Pipeline and APIs

### 1. Preprocessing — `preprocess.py`

```python
gray, blurred, canny, cleaned = preprocess_steps(image)
edges = preprocess(image)
```

`preprocess(image)` runs grayscale conversion, a `(5, 5)` Gaussian blur,
Canny edge detection with thresholds `50` and `150`, then morphological closing
with a rectangular `(5, 5)` kernel. It returns a 2D `uint8` edge image with the
same width and height as the input. Grayscale, BGR, and BGRA images are
accepted as `uint8` arrays; empty, non-`uint8`, `None`, and unsupported image
shapes raise `ValueError`.

### 2. Detection — `detect.py`

```python
rectangles = detect_objects(edges, min_area=100)
```

The function validates that `edges` is a nonempty 2D `uint8` NumPy array,
applies Otsu binary thresholding, and calls `cv2.findContours` with `RETR_EXTERNAL` and
`CHAIN_APPROX_SIMPLE`. Contours below `min_area` are omitted. Each result is an
OpenCV `minAreaRect` tuple:

```text
((center_x, center_y), (width, height), angle)
```

Results are sorted by center x. The measurement workflow treats the leftmost
rectangle as the reference object. `RETR_EXTERNAL` may combine or omit nested,
overlapping, or background-connected shapes; segmentation quality therefore
depends on the photograph and preprocessing. Uniform black or white edge maps
produce no detections, as they do not contain separable edge information.

### 3. Measurement — `measure.py`

The compatibility interface is:

```python
from measure import compute_scale, measure

px_per_cm = compute_scale(ref_box, ref_size_cm)
length_cm, width_cm = measure(box, px_per_cm)
```

`measure` returns a `(length_cm, width_cm)` tuple, with the longer side first.
The richer original interfaces remain available:

```python
from measure import (
    compute_pixels_per_cm,
    find_reference_object,
    measure_object,
    measure_objects,
)

reference_index = find_reference_object(rectangles)
px_per_cm = compute_pixels_per_cm(ref_box, reference_width_cm,
                                  reference_height_cm=None)
dimensions = measure_object(box, px_per_cm)
result = measure_objects(rectangles, reference_width_cm,
                         reference_height_cm=None, min_size_cm=None,
                         reference_index=None)
```

For GUI selection, `measure_objects` also accepts `reference_index`, a
zero-based position in the input `rectangles` list. If omitted, the leftmost
rectangle is used. The chosen reference is never removed by `min_size_cm`;
`result["reference_index"]` points to its position in the filtered output
`objects` list.

`measure_objects` returns a mapping with:

- `pixels_per_cm`: computed scale;
- `reference_index`: index of the reference in the returned object list;
- `objects`: dictionaries containing `length_cm`, `width_cm`, millimeter
  values, center, angle, round/diameter details, error estimate, and rectangle;
- `warnings`: non-fatal notes, including when only the reference was found,
  when the reference is not square/round and lacks a height, or when small
  detections are ignored.

Missing rectangles, malformed boxes, rectangles with zero/negative sides, and
nonpositive or nonfinite reference sizes raise descriptive `TypeError` or
`ValueError`.
`draw_measurements(image, result)` returns an annotated image and accepts an
empty `objects` list; missing `is_reference` / `is_round` flags default to
false. `save_results_csv(result, path)` exports measurement rows, writes a
header for an empty list, and creates the requested parent directory only when
called. Invalid inputs and write failures are raised to the caller.

The scale is a single pixels-per-centimeter value. No perspective correction
is applied, so the reference and measured objects should be on the same plane
and viewed at similar depth/orientation relative to the camera. The default
reference-selection rule is the leftmost detected object; callers should
confirm this is appropriate for their images.

## Run and test

From the repository root:

```powershell
python -m pytest -q
python test_images.py
python test_final.py
python test_pipeline_mesure.py
```

`pytest` runs the unit, sample-image, preprocessing, and end-to-end checks.
Image and CSV outputs created by tests go into pytest's temporary directories.
The two standalone image-processing scripts write their visual outputs to
`results/`. To run the measurement pipeline without writing there:

```powershell
python test_pipeline_mesure.py --output-dir C:\temp\object-measurement-results
```

## Task 4 integration outline

The end-to-end call order is:

```python
edges = preprocess(image)
rectangles = detect_objects(edges)
result = measure_objects(
    rectangles,
    reference_width_cm=known_reference_width_cm,
    reference_height_cm=known_reference_height_cm,
)
annotated = draw_measurements(image, result)
```

A GUI should surface exceptions for invalid input/reference dimensions and
display any entries in `result["warnings"]`. It must obtain the physical
reference size from the user or a configured profile; the CLI's sample sizes
are specific to its test images.
