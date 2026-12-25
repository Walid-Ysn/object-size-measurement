from __future__ import annotations

import base64
import binascii
import io
import json
import math
import os
import tempfile
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageOps

from detect import detect_objects
from measure import draw_measurements, measure_objects, save_results_csv
from preprocess import preprocess

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "images_test"
MAX_SESSIONS = 12

app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=25 * 1024 * 1024,
    TEMPLATES_AUTO_RELOAD=True,
    SEND_FILE_MAX_AGE_DEFAULT=0,
)
_SESSIONS: OrderedDict[str, dict] = OrderedDict()


@app.after_request
def disable_local_ui_caching(response):
    """Keep the local workbench from mixing an old template with new JS bindings."""
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _finite(value, name: str, *, positive: bool = True):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number.") from error
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite.")
    if positive and parsed <= 0:
        raise ValueError(f"{name} must be strictly positive.")
    return parsed


def _optional_finite(value, name: str):
    if value is None or str(value).strip() == "":
        return None
    return _finite(value, name)


def _optional_integer(value, name: str):
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an integer.") from error
    return parsed


def _decode_image_bytes(payload: bytes):
    if not payload:
        raise ValueError("The image is empty.")
    try:
        pil_image = Image.open(io.BytesIO(payload))
        pil_image.load()
        pil_image = ImageOps.exif_transpose(pil_image)
    except Exception as error:
        raise ValueError("The uploaded file is not a readable image.") from error

    if pil_image.mode == "L":
        image = np.array(pil_image, dtype=np.uint8)
    elif pil_image.mode in ("RGBA", "LA"):
        rgba = pil_image.convert("RGBA")
        image = cv2.cvtColor(np.array(rgba, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)
    else:
        rgb = pil_image.convert("RGB")
        image = cv2.cvtColor(np.array(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    if image is None or image.size == 0:
        raise ValueError("The decoded image is empty.")
    return image


def _decode_request_image():
    if "image" in request.files:
        return _decode_image_bytes(request.files["image"].read())

    payload = request.get_json(silent=True) if request.is_json else None
    if payload:
        sample_name = payload.get("sample")
        if sample_name:
            return _decode_sample(sample_name)
        image_data = payload.get("image_base64")
        if image_data:
            if "," in image_data:
                image_data = image_data.split(",", 1)[1]
            try:
                return _decode_image_bytes(base64.b64decode(image_data, validate=True))
            except binascii.Error as error:
                raise ValueError("image_base64 is not valid base64.") from error

    sample_name = request.form.get("sample")
    if sample_name:
        return _decode_sample(sample_name)
    raise ValueError("Choose an image, a sample, or capture a frame first.")


def _decode_sample(sample_name: str):
    allowed = {path.name: path for path in SAMPLE_DIR.glob("*") if path.is_file()}
    if sample_name not in allowed:
        raise ValueError("Unknown sample image.")
    with allowed[sample_name].open("rb") as file:
        return _decode_image_bytes(file.read())


def _form_values():
    payload = request.get_json(silent=True) if request.is_json else None
    source = payload if isinstance(payload, dict) else request.form

    reference_width = _finite(source.get("reference_width_cm"), "reference_width_cm")
    reference_height = _optional_finite(source.get("reference_height_cm"), "reference_height_cm")
    min_size = _optional_finite(source.get("min_size_cm"), "min_size_cm")

    min_area_value = source.get("min_area", 100)
    if min_area_value is None or str(min_area_value).strip() == "":
        min_area = 100
    else:
        min_area = _finite(min_area_value, "min_area", positive=False)

    reference_index = _optional_integer(source.get("reference_index"), "reference_index")
    if reference_index is not None and reference_index < 0:
        raise ValueError("reference_index must be zero or greater.")

    return reference_width, reference_height, min_size, min_area, reference_index


def _serialize_rectangle(rectangle):
    (center_x, center_y), (width, height), angle = rectangle
    box = cv2.boxPoints(rectangle).astype(float).tolist()
    return {
        "center": [round(float(center_x), 1), round(float(center_y), 1)],
        "size": [round(float(width), 1), round(float(height), 1)],
        "angle": round(float(angle), 1),
        "points": box,
    }


def _serialize_object(obj: dict):
    rectangle = obj["rectangle"]
    (center_x, center_y), (width, height), angle = rectangle
    box = cv2.boxPoints(rectangle).astype(float).tolist()
    return {
        "index": obj["index"],
        "is_reference": obj["is_reference"],
        "length_cm": obj["length_cm"],
        "width_cm": obj["width_cm"],
        "length_mm": obj["length_mm"],
        "width_mm": obj["width_mm"],
        "is_round": obj["is_round"],
        "diameter_cm": obj["diameter_cm"],
        "diameter_mm": obj["diameter_mm"],
        "error_cm": obj["error_cm"],
        "center": {"x": round(float(center_x), 1), "y": round(float(center_y), 1)},
        "angle": round(float(angle), 1),
        "rectangle_px": {
            "center": [round(float(center_x), 1), round(float(center_y), 1)],
            "size": [round(float(width), 1), round(float(height), 1)],
            "angle": round(float(angle), 1),
            "points": box,
        },
    }


def _remember_session(session_id: str, state: dict):
    _SESSIONS[session_id] = state
    _SESSIONS.move_to_end(session_id)
    while len(_SESSIONS) > MAX_SESSIONS:
        _SESSIONS.popitem(last=False)


def _encode_png(image: np.ndarray):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode preview image.")
    return encoded.tobytes()


@app.route("/")
def index():
    return render_template("index.html", app_name="Object-SM")


@app.route("/api/samples")
def samples():
    items = []
    for path in sorted(SAMPLE_DIR.glob("*.jpg"), key=lambda item: item.name.lower()):
        items.append({"name": path.name, "url": f"/api/sample/{path.name}"})
    return jsonify({"samples": items})


@app.route("/api/sample/<path:filename>")
def sample_preview(filename: str):
    path = SAMPLE_DIR / filename
    if filename not in {item.name for item in SAMPLE_DIR.glob("*.jpg")}:
        return jsonify({"error": "Unknown sample image."}), 404
    return send_file(path, mimetype="image/jpeg", as_attachment=False)


@app.route("/api/measure", methods=["POST"])
def measure():
    try:
        image = _decode_request_image()
        reference_width, reference_height, min_size, min_area, reference_index = _form_values()

        edges = preprocess(image)
        rectangles = detect_objects(edges, min_area=min_area)

        if not rectangles:
            session_id = str(uuid.uuid4())
            state = {"image": image, "edges": edges, "result": None, "annotated": None, "stem": "object-measurement"}
            _remember_session(session_id, state)
            return jsonify({
                "session_id": session_id,
                "pixels_per_cm": None,
                "reference_index": None,
                "objects": [],
                "warnings": ["No objects were detected. Check image contrast or reduce min_area."],
                "ambiguous_reference": False,
                "pipeline": ["preprocess", "detect_objects", "compute_scale", "measure"],
                "detected_count": 0,
                "detected_objects": [],
                "previews": {
                    "original": f"/api/preview/{session_id}/original",
                    "edges": f"/api/preview/{session_id}/edges",
                    "annotated": None,
                },
            })

        result = measure_objects(
            rectangles,
            reference_width,
            reference_height,
            min_size_cm=min_size,
            reference_index=reference_index,
        )
        if reference_index is None and len(rectangles) > 1:
            result["warnings"].insert(
                0,
                "Multiple objects detected: confirm the reference box before trusting the measurements.",
            )
        annotated = draw_measurements(image, result)

        session_id = str(uuid.uuid4())
        state = {"image": image, "edges": edges, "result": result, "annotated": annotated, "stem": "object-measurement"}
        _remember_session(session_id, state)

        serialized = [_serialize_object(obj) for obj in result["objects"]]
        return jsonify({
            "session_id": session_id,
            "pixels_per_cm": result["pixels_per_cm"],
            "reference_index": result["reference_index"],
            "objects": serialized,
            "warnings": result["warnings"],
            "ambiguous_reference": reference_index is None and len(rectangles) > 1,
            "pipeline": ["preprocess", "detect_objects", "compute_scale", "measure"],
            "detected_count": len(rectangles),
            "detected_objects": [_serialize_rectangle(rectangle) for rectangle in rectangles],
            "previews": {
                "original": f"/api/preview/{session_id}/original",
                "edges": f"/api/preview/{session_id}/edges",
                "annotated": f"/api/preview/{session_id}/annotated",
            },
        })
    except (ValueError, TypeError, cv2.error, RuntimeError) as error:
        return jsonify({"error": str(error)}), 400


@app.route("/api/preview/<session_id>/<stage>")
def preview(session_id: str, stage: str):
    state = _SESSIONS.get(session_id)
    if state is None:
        return jsonify({"error": "Session expired. Run measurement again."}), 404

    if stage == "original":
        image = state["image"]
    elif stage == "edges":
        image = state["edges"]
    elif stage == "annotated" and state["annotated"] is not None:
        image = state["annotated"]
    else:
        return jsonify({"error": "Preview unavailable."}), 404

    return send_file(io.BytesIO(_encode_png(image)), mimetype="image/png", as_attachment=False)


@app.route("/api/export/image/<session_id>")
def export_image(session_id: str):
    state = _SESSIONS.get(session_id)
    if state is None:
        return jsonify({"error": "Session expired. Run measurement again."}), 404
    if state["result"] is None or state["annotated"] is None:
        return jsonify({"error": "No measured image is available."}), 404

    try:
        ok, encoded = cv2.imencode(".png", state["annotated"])
        if not ok:
            raise RuntimeError("Could not encode annotated image.")
        buffer = io.BytesIO(encoded.tobytes())
        buffer.seek(0)
        return send_file(buffer, mimetype="image/png", as_attachment=True, download_name="Object-SM_measured.png")
    except (OSError, RuntimeError) as error:
        return jsonify({"error": str(error)}), 500


@app.route("/api/export/csv/<session_id>")
def export_csv(session_id: str):
    state = _SESSIONS.get(session_id)
    if state is None:
        return jsonify({"error": "Session expired. Run measurement again."}), 404
    result = state["result"] if state["result"] is not None else {"objects": []}

    fd, output_path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        save_results_csv(result, output_path)
        with open(output_path, "rb") as file:
            csv_bytes = file.read()
        os.unlink(output_path)
        return send_file(
            io.BytesIO(csv_bytes),
            mimetype="text/csv",
            as_attachment=True,
            download_name="Object-SM_measurements.csv",
        )
    except (OSError, ValueError) as error:
        try:
            os.unlink(output_path)
        except FileNotFoundError:
            pass
        return jsonify({"error": str(error)}), 500


@app.route("/api/export/json/<session_id>")
def export_json(session_id: str):
    state = _SESSIONS.get(session_id)
    if state is None:
        return jsonify({"error": "Session expired. Run measurement again."}), 404

    result = state["result"]
    if result is None:
        payload = {
            "pixels_per_cm": None,
            "reference_index": None,
            "objects": [],
            "warnings": ["No objects were detected."],
        }
    else:
        payload = {
            "pixels_per_cm": result["pixels_per_cm"],
            "reference_index": result["reference_index"],
            "objects": [_serialize_object(obj) for obj in result["objects"]],
            "warnings": result["warnings"],
        }

    buffer = io.BytesIO(json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))
    return send_file(
        buffer,
        mimetype="application/json",
        as_attachment=True,
        download_name="Object-SM_measurements.json",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
