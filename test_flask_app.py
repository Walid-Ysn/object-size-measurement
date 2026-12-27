import io

import numpy as np
import pytest
from PIL import Image

import app as app_module
import measure as measure_module
from app import app, _decode_image_bytes, _SESSIONS


@pytest.fixture()
def client():
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def encode_png(image):
    if isinstance(image, np.ndarray):
        import cv2
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        return b"".join([encoded.tobytes()])
    raise TypeError("image must be a NumPy array")


def test_workbench_loads_without_login(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert b"Object-SM" in response.data
    assert b"Camera" in response.data
    assert b"Switch to dark mode" in response.data
    assert b'id="themeToggle"' in response.data
    assert b">Annotated<" in response.data
    assert b">Edges<" in response.data
    assert b">Original<" in response.data
    assert b"Measure objects" in response.data
    assert b"20261225-6" in response.data
    assert b'id="measureHint"' in response.data
    assert b'id="runState"' in response.data
    assert b'id="calibrationSummary"' in response.data
    assert b"Export CSV" in response.data


def test_sample_list_and_preview(client):
    response = client.get("/api/samples")

    assert response.status_code == 200
    assert len(response.get_json()["samples"])

    first = response.get_json()["samples"][0]["name"]
    preview = client.get(f"/api/sample/{first}")
    assert preview.status_code == 200
    assert preview.mimetype == "image/jpeg"


def test_measure_sample_success(client):
    response = client.post("/api/measure", data={
        "sample": "objects.jpg",
        "reference_width_cm": "2.426",
        "min_size_cm": "0.5",
        "min_area": "100",
        "reference_index": "0",
    })

    assert response.status_code == 200
    data = response.get_json()
    assert data["session_id"]
    assert data["pixels_per_cm"] > 0
    assert data["detected_count"] >= 1
    assert data["objects"]
    assert data["pipeline"] == ["preprocess", "detect_objects", "compute_scale", "measure"]
    assert data["objects"][0]["length_cm"] >= data["objects"][0]["width_cm"]
    assert data["previews"]["annotated"]
    assert data["reference_candidates"]
    assert data["reference_candidates"][0]["eligible"]


def test_workbench_calls_pipeline_stages_in_order(client, monkeypatch):
    calls = []
    original_preprocess = app_module.preprocess
    original_detect_base = app_module.detect_objects
    original_detect = app_module.detect_objects_diagnostics
    original_compute_scale = app_module.compute_scale
    original_measure = measure_module.measure

    def preprocess_stage(*args, **kwargs):
        calls.append("preprocess")
        return original_preprocess(*args, **kwargs)

    def detect_base_stage(*args, **kwargs):
        calls.append("detect_objects")
        return original_detect_base(*args, **kwargs)

    def diagnostics_stage(*args, **kwargs):
        calls.append("detection_diagnostics")
        return original_detect(*args, **kwargs)

    def scale_stage(*args, **kwargs):
        calls.append("compute_scale")
        return original_compute_scale(*args, **kwargs)

    def measure_stage(*args, **kwargs):
        calls.append("measure")
        return original_measure(*args, **kwargs)

    monkeypatch.setattr(app_module, "preprocess", preprocess_stage)
    monkeypatch.setattr(app_module, "detect_objects", detect_base_stage)
    monkeypatch.setattr(app_module, "detect_objects_diagnostics", diagnostics_stage)
    monkeypatch.setattr(app_module, "compute_scale", scale_stage)
    monkeypatch.setattr(measure_module, "measure", measure_stage)

    response = client.post("/api/measure", data={
        "sample": "objects.jpg",
        "reference_width_cm": "2.426",
        "reference_index": "0",
    })

    assert response.status_code == 200
    assert calls[:4] == ["preprocess", "detect_objects", "detection_diagnostics", "compute_scale"]
    assert calls.count("measure") == response.get_json()["detected_count"]


def test_measure_requires_explicit_reference_before_scale(client):
    response = client.post("/api/measure", data={
        "sample": "objects.jpg",
        "reference_width_cm": "2.426",
    })

    assert response.status_code == 200
    data = response.get_json()
    assert data["reference_required"] is True
    assert data["pixels_per_cm"] is None
    assert data["previews"]["annotated"]
    assert data["detected_objects"]
    assert data["reference_candidates"]
    assert all("eligible" in candidate for candidate in data["reference_candidates"])
    assert any("Sélectionnez explicitement" in warning for warning in data["warnings"])


def test_measure_rejects_missing_image(client):
    response = client.post("/api/measure", data={
        "reference_width_cm": "2.5",
    })

    assert response.status_code == 400
    assert "Choisissez une image" in response.get_json()["error"]


@pytest.mark.parametrize("value", ["0", "-2", "nan", "inf", ""])
def test_measure_rejects_invalid_reference_width(client, value):
    response = client.post("/api/measure", data={
        "sample": "objects.jpg",
        "reference_width_cm": value,
    })

    assert response.status_code == 400
    assert "largeur réelle de référence" in response.get_json()["error"]


def test_measure_rejects_reference_aspect_mismatch_in_french(client):
    response = client.post("/api/measure", data={
        "sample": "objects.jpg",
        "reference_width_cm": "2",
        "reference_height_cm": "0.1",
        "reference_index": "0",
    })

    assert response.status_code == 400
    message = response.get_json()["error"]
    assert "aspect" in message
    assert "20.00" in message


def test_measure_rejects_invalid_reference_index(client):
    response = client.post("/api/measure", data={
        "sample": "objects.jpg",
        "reference_width_cm": "2.426",
        "reference_index": "999",
    })

    assert response.status_code == 400
    assert "indice de référence" in response.get_json()["error"]


def test_uniform_image_returns_empty_detection(client):
    uniform = np.full((100, 100, 3), 127, dtype=np.uint8)

    response = client.post("/api/measure", data={
        "image": (io.BytesIO(encode_png(uniform)), "uniform.png"),
        "reference_width_cm": "2.5",
    }, content_type="multipart/form-data")

    assert response.status_code == 200
    data = response.get_json()
    assert data["detected_count"] == 0
    assert data["objects"] == []
    assert data["previews"]["annotated"] is None
    assert data["warnings"]


def test_json_base64_image_measurement(client):
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    import cv2
    cv2.rectangle(image, (20, 30), (70, 80), (255, 255, 255), 2)

    payload = {
        "image_base64": __import__("base64").b64encode(encode_png(image)).decode("ascii"),
        "reference_width_cm": 2.5,
        "min_area": 10,
    }
    response = client.post("/api/measure", json=payload)

    assert response.status_code == 200


def test_corrupt_upload_is_rejected(client):
    response = client.post("/api/measure", data={
        "image": (io.BytesIO(b"not an image"), "broken.jpg"),
        "reference_width_cm": "2.5",
    }, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "image lisible" in response.get_json()["error"]


def test_image_and_csv_exports(client):
    response = client.post("/api/measure", data={
        "sample": "objects.jpg",
        "reference_width_cm": "2.426",
        "reference_index": "0",
    })
    assert response.status_code == 200
    session_id = response.get_json()["session_id"]

    image_response = client.get(f"/api/export/image/{session_id}")
    assert image_response.status_code == 200
    assert image_response.mimetype == "image/png"

    csv_response = client.get(f"/api/export/csv/{session_id}")
    assert csv_response.status_code == 200
    assert csv_response.mimetype == "text/csv"
    assert b"index,is_reference,length_cm" in csv_response.data

    json_response = client.get(f"/api/export/json/{session_id}")
    assert json_response.status_code == 200
    assert json_response.mimetype == "application/json"
    payload = json_response.get_json()
    assert set(payload) == {
        "pixels_per_cm", "reference_index", "scale_details",
        "detection_diagnostics", "objects", "warnings",
    }
    assert payload["pixels_per_cm"] > 0
    assert payload["objects"]


def test_empty_detection_csv_header_only(client):
    uniform = np.full((100, 100, 3), 127, dtype=np.uint8)
    response = client.post("/api/measure", data={
        "image": (io.BytesIO(encode_png(uniform)), "uniform.png"),
        "reference_width_cm": "2.5",
    }, content_type="multipart/form-data")
    assert response.status_code == 200
    session_id = response.get_json()["session_id"]

    csv_response = client.get(f"/api/export/csv/{session_id}")
    assert csv_response.status_code == 200
    assert b"diameter_cm,error_cm" in csv_response.data


def test_decode_normalizes_rgb_rgba_and_grayscale():
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    rgba = np.zeros((20, 30, 4), dtype=np.uint8)
    gray = np.zeros((20, 30), dtype=np.uint8)

    for source in (rgb, rgba, gray):
        height, width = source.shape[:2]
        if source.ndim == 2:
            pil = Image.fromarray(source, mode="L")
        elif source.shape[2] == 3:
            pil = Image.fromarray(source, mode="RGB")
        else:
            pil = Image.fromarray(source, mode="RGBA")
        buffer = io.BytesIO()
        pil.save(buffer, format="PNG")

        decoded = _decode_image_bytes(buffer.getvalue())
        assert decoded.dtype == np.uint8
        assert decoded.shape[:2] == (height, width)


def test_sessions_are_not_persistent_files():
    before = set(_SESSIONS)
    with app.test_client() as client:
        client.post("/api/measure", data={
            "sample": "objects.jpg",
            "reference_width_cm": "2.426",
        })

    assert set(_SESSIONS) - before
