"""Rapport reproductible pour une photo locale et une référence connue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from detect import detect_objects, detect_objects_diagnostics, validate_reference_box
from measure import compute_scale, measure
from preprocess import preprocess


def evaluate(image_path: Path, reference_index: int, reference_diameter_cm: float):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image illisible : {image_path}")
    edges = preprocess(image)
    baseline = detect_objects(edges, min_area=100)
    detection = detect_objects_diagnostics(
        edges,
        min_area=100,
        baseline_rectangles=baseline,
        source_image=image,
    )
    rectangles = detection["rectangles"]
    if not 0 <= reference_index < len(rectangles):
        raise ValueError("L'indice de référence est hors limites après les filtres.")

    reference = rectangles[reference_index]
    valid, reason = validate_reference_box(
        reference,
        image.shape,
        min_area=100,
        reference_width_cm=reference_diameter_cm,
    )
    if not valid:
        raise ValueError(reason)
    scale = compute_scale(reference, reference_diameter_cm)
    measurements = [measure(rectangle, scale) for rectangle in rectangles]
    reference_measurement = measurements[reference_index][0]
    absolute_error_cm = abs(reference_measurement - reference_diameter_cm)
    return {
        "image": str(image_path),
        "image_px": [int(image.shape[1]), int(image.shape[0])],
        "baseline_candidate_count": len(baseline),
        "filtered_candidate_count": len(rectangles),
        "detection_diagnostics": detection["diagnostics"],
        "reference_index": reference_index,
        "reference_diameter_cm": reference_diameter_cm,
        "reference_box_px": [round(float(value), 2) for value in reference[1]],
        "pixels_per_cm": round(scale, 4),
        "measurements_cm": [[length, width] for length, width in measurements],
        "reference_diameter_measured_cm": reference_measurement,
        "reference_error_cm": round(absolute_error_cm, 4),
        "reference_error_percent": round(absolute_error_cm / reference_diameter_cm * 100, 3),
        "reference_error_is_self_calibrated": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--reference-index", required=True, type=int)
    parser.add_argument("--reference-diameter-cm", required=True, type=float)
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.image, args.reference_index, args.reference_diameter_cm)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
