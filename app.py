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

from detect import detect_objects, detect_objects_diagnostics, rank_reference_candidates, validate_reference_box
from measure import compute_scale, draw_measurements, measure_objects, rectangle_angle_deg, save_results_csv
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
    """Évite d'utiliser un ancien modèle HTML avec les nouveaux scripts JS."""
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _finite(value, name: str, *, positive: bool = True):
    names = {
        "reference_width_cm": "La largeur réelle de référence (cm)",
        "reference_height_cm": "La hauteur réelle de référence (cm)",
        "min_size_cm": "La taille minimale (cm)",
        "min_area": "La surface minimale (px)",
    }
    label = names.get(name, name)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} doit être numérique.") from error
    if not math.isfinite(parsed):
        raise ValueError(f"{label} doit être une valeur finie.")
    if positive and parsed <= 0:
        raise ValueError(f"{label} doit être supérieur à zéro.")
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
        labels = {"reference_index": "L'indice de la référence"}
        raise ValueError(f"{labels.get(name, name)} doit être un entier.") from error
    return parsed


def _decode_image_bytes(payload: bytes):
    if not payload:
        raise ValueError("Le fichier image est vide.")
    try:
        pil_image = Image.open(io.BytesIO(payload))
        pil_image.load()
        pil_image = ImageOps.exif_transpose(pil_image)
    except Exception as error:
        raise ValueError("Le fichier envoyé ne contient pas une image lisible.") from error

    if pil_image.mode == "L":
        image = np.array(pil_image, dtype=np.uint8)
    elif pil_image.mode in ("RGBA", "LA"):
        rgba = pil_image.convert("RGBA")
        image = cv2.cvtColor(np.array(rgba, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)
    else:
        rgb = pil_image.convert("RGB")
        image = cv2.cvtColor(np.array(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    if image is None or image.size == 0:
        raise ValueError("L'image décodée est vide.")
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
                raise ValueError("image_base64 ne contient pas un encodage base64 valide.") from error

    sample_name = request.form.get("sample")
    if sample_name:
        return _decode_sample(sample_name)
    raise ValueError("Choisissez une image, un exemple ou capturez une image.")


def _decode_sample(sample_name: str):
    allowed = {path.name: path for path in SAMPLE_DIR.glob("*") if path.is_file()}
    if sample_name not in allowed:
        raise ValueError("L'image exemple demandée est inconnue.")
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
        raise ValueError("L'indice de la référence doit être supérieur ou égal à zéro.")

    return reference_width, reference_height, min_size, min_area, reference_index


def _serialize_rectangle(rectangle):
    (center_x, center_y), (width, height), angle = rectangle
    box = cv2.boxPoints(rectangle).astype(float).tolist()
    return {
        "center": [round(float(center_x), 1), round(float(center_y), 1)],
        "size": [round(float(width), 1), round(float(height), 1)],
        "angle": round(rectangle_angle_deg(rectangle), 1),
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
            "angle": round(rectangle_angle_deg(rectangle), 1),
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
        raise RuntimeError("Impossible d'encoder l'aperçu de l'image.")
    return encoded.tobytes()


def _draw_detection_candidates(image, rectangles, diagnostics=None):
    """Dessine les boîtes Stage 2 avant toute calibration."""
    output = image.copy()
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
    for index, rectangle in enumerate(rectangles):
        points = cv2.boxPoints(rectangle).astype(np.int32)
        cv2.drawContours(output, [points], -1, (0, 165, 255), 2)
        x = int(points[:, 0].min())
        y = max(int(points[:, 1].min()) - 8, 16)
        cv2.putText(
            output,
            f"BOX {index + 1}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
    for candidate in (diagnostics or {}).get("partial_border_candidates", []):
        x1, y1, x2, y2 = candidate["bbox"]
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 70, 230), 2)
        cv2.putText(
            output,
            "PARTIEL · BORD",
            (x1, max(y1 - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 70, 230),
            2,
            cv2.LINE_AA,
        )
    return output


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
        return jsonify({"error": "L'image exemple demandée est inconnue."}), 404
    return send_file(path, mimetype="image/jpeg", as_attachment=False)


@app.route("/api/measure", methods=["POST"])
def measure():
    try:
        image = _decode_request_image()
        reference_width, reference_height, min_size, min_area, reference_index = _form_values()

        edges = preprocess(image)
        baseline_rectangles = detect_objects(edges, min_area=min_area)
        detection = detect_objects_diagnostics(
            edges,
            min_area=min_area,
            baseline_rectangles=baseline_rectangles,
            source_image=image,
        )
        rectangles = detection["rectangles"]
        diagnostics = detection["diagnostics"]
        reference_candidates = rank_reference_candidates(
            rectangles, reference_width, reference_height
        )

        if not rectangles:
            session_id = str(uuid.uuid4())
            state = {
                "image": image,
                "edges": edges,
                "result": None,
                "annotated": None,
                "diagnostics": diagnostics,
                "stem": "object-measurement",
            }
            _remember_session(session_id, state)
            warnings = ["Aucun objet exploitable n'a été détecté. Vérifiez le contraste ou réduisez min_area."]
            if diagnostics["rejected_border"]:
                warnings.append(f"{diagnostics['rejected_border']} contour(s) touchant le bord ont été rejetés.")
            if diagnostics["rejected_thin"]:
                warnings.append(f"{diagnostics['rejected_thin']} contour(s) trop fin(s) ont été rejetés.")
            if diagnostics["rejected_shape"]:
                warnings.append(f"{diagnostics['rejected_shape']} contour(s) très allongé(s) et de petite taille ont été rejetés comme détails.")
            if diagnostics["rejected_area"]:
                warnings.append(f"{diagnostics['rejected_area']} contour(s) sous min_area ont été rejetés.")
            if diagnostics["split_contours"]:
                warnings.append(f"{diagnostics['split_contours']} contour(s) fusionné(s) ont été séparés par watershed.")
            if diagnostics["partial_border_candidates"]:
                warnings.append(f"{len(diagnostics['partial_border_candidates'])} objet(s) sombre(s) probable(s) touche(nt) le bord; dimension complète non mesurable.")
            return jsonify({
                "session_id": session_id,
                "pixels_per_cm": None,
                "reference_index": None,
                "objects": [],
                "warnings": warnings,
                "ambiguous_reference": False,
                "reference_required": False,
                "pipeline": ["preprocess", "detect_objects"],
                "detected_count": diagnostics["accepted_count"],
                "raw_detected_count": diagnostics["raw_count"],
                "detection_diagnostics": diagnostics,
                "reference_candidates": reference_candidates,
                "detected_objects": [],
                "previews": {
                    "original": f"/api/preview/{session_id}/original",
                    "edges": f"/api/preview/{session_id}/edges",
                    "annotated": None,
                },
            })

        if reference_index is None:
            session_id = str(uuid.uuid4())
            candidate_overlay = _draw_detection_candidates(image, rectangles, diagnostics)
            state = {
                "image": image,
                "edges": edges,
                "result": None,
                "annotated": candidate_overlay,
                "diagnostics": diagnostics,
                "stem": "object-measurement",
            }
            _remember_session(session_id, state)
            warnings = [
                "Sélectionnez explicitement la boîte de référence avant de calculer l'échelle.",
                f"{diagnostics['accepted_count']} boîte(s) candidate(s) disponible(s) dans l'image.",
            ]
            if diagnostics["rejected_border"]:
                warnings.append(f"{diagnostics['rejected_border']} contour(s) touchant le bord ont été rejetés.")
            if diagnostics["rejected_thin"]:
                warnings.append(f"{diagnostics['rejected_thin']} contour(s) trop fin(s) ont été rejetés.")
            if diagnostics["rejected_shape"]:
                warnings.append(f"{diagnostics['rejected_shape']} contour(s) très allongé(s) et de petite taille ont été rejetés comme détails.")
            if diagnostics["rejected_area"]:
                warnings.append(f"{diagnostics['rejected_area']} contour(s) sous min_area ont été rejetés.")
            if diagnostics["split_contours"]:
                warnings.append(f"{diagnostics['split_contours']} contour(s) fusionné(s) ont été séparés par watershed.")
            if diagnostics["partial_border_candidates"]:
                warnings.append(f"{len(diagnostics['partial_border_candidates'])} objet(s) sombre(s) probable(s) touche(nt) le bord; dimension complète non mesurable.")
            return jsonify({
                "session_id": session_id,
                "pixels_per_cm": None,
                "reference_index": None,
                "objects": [],
                "warnings": warnings,
                "ambiguous_reference": diagnostics["accepted_count"] > 1,
                "reference_required": True,
                "pipeline": ["preprocess", "detect_objects"],
                "detected_count": diagnostics["accepted_count"],
                "raw_detected_count": diagnostics["raw_count"],
                "detected_objects": [_serialize_rectangle(rectangle) for rectangle in rectangles],
                "detection_diagnostics": diagnostics,
                "reference_candidates": reference_candidates,
                "previews": {
                    "original": f"/api/preview/{session_id}/original",
                    "edges": f"/api/preview/{session_id}/edges",
                    "annotated": f"/api/preview/{session_id}/annotated",
                },
            })

        if reference_index >= len(rectangles):
            raise ValueError("L'indice de référence doit désigner une boîte détectée.")
        reference_ok, reference_message = validate_reference_box(
            rectangles[reference_index],
            image.shape,
            min_area=min_area,
            reference_width_cm=reference_width,
            reference_height_cm=reference_height,
        )
        if not reference_ok:
            raise ValueError(reference_message)

        pixels_per_cm = compute_scale(
            rectangles[reference_index],
            reference_width,
            reference_height,
        )
        result = measure_objects(
            rectangles,
            reference_width,
            reference_height,
            min_size_cm=min_size,
            reference_index=reference_index,
            calibrated_scale=pixels_per_cm,
        )
        result["warnings"].insert(0, "Boîte de référence choisie par l'utilisateur.")
        for geometry in diagnostics["circular_measurements"]:
            if geometry["ellipse_axis_ratio"] > 1.10:
                result["warnings"].append(
                    "Un contour de pièce est elliptique dans l'image "
                    f"(axes {geometry['ellipse_axis_ratio']:.2f}:1) : vérifier le plan et la perspective."
                )
        if diagnostics["partial_border_candidates"]:
            result["warnings"].append(
                f"{len(diagnostics['partial_border_candidates'])} objet(s) sombre(s) probable(s) touche(nt) le bord; dimension complète non mesurable."
            )
        annotated = draw_measurements(image, result)

        session_id = str(uuid.uuid4())
        state = {
            "image": image,
            "edges": edges,
            "result": result,
            "annotated": annotated,
            "diagnostics": diagnostics,
            "stem": "object-measurement",
        }
        _remember_session(session_id, state)

        serialized = [_serialize_object(obj) for obj in result["objects"]]
        return jsonify({
            "session_id": session_id,
            "pixels_per_cm": result["pixels_per_cm"],
            "reference_index": result["reference_index"],
            "objects": serialized,
            "warnings": result["warnings"],
            "ambiguous_reference": False,
            "reference_required": False,
            "pipeline": ["preprocess", "detect_objects", "compute_scale", "measure"],
            "detected_count": len(rectangles),
            "raw_detected_count": diagnostics["raw_count"],
            "detected_objects": [_serialize_rectangle(rectangle) for rectangle in rectangles],
            "detection_diagnostics": diagnostics,
            "reference_candidates": reference_candidates,
            "scale_details": result.get("scale_details"),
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
        return jsonify({"error": "La session a expiré. Relancez l'analyse."}), 404

    if stage == "original":
        image = state["image"]
    elif stage == "edges":
        image = state["edges"]
    elif stage == "annotated" and state["annotated"] is not None:
        image = state["annotated"]
    else:
        return jsonify({"error": "Cet aperçu n'est pas disponible."}), 404

    return send_file(io.BytesIO(_encode_png(image)), mimetype="image/png", as_attachment=False)


@app.route("/api/export/image/<session_id>")
def export_image(session_id: str):
    state = _SESSIONS.get(session_id)
    if state is None:
        return jsonify({"error": "La session a expiré. Relancez l'analyse."}), 404
    if state["result"] is None or state["annotated"] is None:
        return jsonify({"error": "Aucune image mesurée n'est disponible."}), 404

    try:
        ok, encoded = cv2.imencode(".png", state["annotated"])
        if not ok:
            raise RuntimeError("Impossible d'encoder l'image annotée.")
        buffer = io.BytesIO(encoded.tobytes())
        buffer.seek(0)
        return send_file(buffer, mimetype="image/png", as_attachment=True, download_name="Object-SM_measured.png")
    except (OSError, RuntimeError) as error:
        return jsonify({"error": str(error)}), 500


@app.route("/api/export/csv/<session_id>")
def export_csv(session_id: str):
    state = _SESSIONS.get(session_id)
    if state is None:
        return jsonify({"error": "La session a expiré. Relancez l'analyse."}), 404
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
        return jsonify({"error": "La session a expiré. Relancez l'analyse."}), 404

    result = state["result"]
    if result is None:
        payload = {
            "pixels_per_cm": None,
            "reference_index": None,
            "objects": [],
            "scale_details": None,
            "detection_diagnostics": state.get("diagnostics", {}),
            "warnings": ["Aucune mesure disponible : sélectionnez une référence puis relancez l'analyse."],
        }
    else:
        payload = {
            "pixels_per_cm": result["pixels_per_cm"],
            "reference_index": result["reference_index"],
            "scale_details": result.get("scale_details"),
            "detection_diagnostics": state.get("diagnostics", {}),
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
