"""Évalue un export COCO sans modifier le pipeline principal.

Exemple :
    python evaluate_coco.py C:\\Users\\LOQ\\Downloads\\money_rec.v7i.coco.zip
    python evaluate_coco.py archive.zip --run-detection

Le script lit l'archive directement. Il ne l'extrait pas et n'écrit aucun
fichier sauf si ``--json`` est demandé explicitement.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from detect import bbox_iou, detect_objects, rectangle_to_bbox
from preprocess import preprocess


TARGET_CATEGORIES = {"coin", "ruler"}
SPLITS = ("train", "valid")


def _member_for(zf: zipfile.ZipFile, relative_name: str) -> str | None:
    wanted = PurePosixPath(relative_name).as_posix().lower()
    for member in zf.namelist():
        if PurePosixPath(member).as_posix().lower() == wanted:
            return member
    return None


def _read_json(zf: zipfile.ZipFile, member: str):
    try:
        return json.loads(zf.read(member).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError) as error:
        raise ValueError(f"JSON COCO illisible : {member}") from error


def _clip_xyxy(box, width: int, height: int):
    x1, y1, x2, y2 = map(float, box)
    return (
        max(0.0, min(x1, width)),
        max(0.0, min(y1, height)),
        max(0.0, min(x2, width)),
        max(0.0, min(y2, height)),
    )


def _annotation_box(annotation, image):
    bbox = annotation.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        x, y, width, height = map(float, bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        return None
    image_width = int(image.get("width", 0))
    image_height = int(image.get("height", 0))
    if image_width <= 0 or image_height <= 0 or width <= 0 or height <= 0:
        return None
    return _clip_xyxy((x, y, x + width, y + height), image_width, image_height)


def _decode_image(data: bytes):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def _crop_sanity(image, box):
    if image is None or box is None:
        return {"valid": False, "width": 0, "height": 0, "area_ratio": None}
    x1, y1, x2, y2 = map(int, map(round, box))
    height, width = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    crop_width, crop_height = max(0, x2 - x1), max(0, y2 - y1)
    area_ratio = (crop_width * crop_height) / (width * height) if width and height else None
    return {
        "valid": crop_width > 0 and crop_height > 0,
        "width": crop_width,
        "height": crop_height,
        "area_ratio": round(area_ratio, 6) if area_ratio is not None else None,
    }


def _detection_iou_summary(image, target_boxes):
    if image is None:
        return {"error": "image illisible"}
    try:
        edges = preprocess(image)
        rectangles = detect_objects(edges)
    except (TypeError, ValueError, cv2.error) as error:
        return {"error": str(error)}
    detected_boxes = [rectangle_to_bbox(rectangle) for rectangle in rectangles]
    best_scores = []
    for target_box in target_boxes:
        best_scores.append(max((bbox_iou(target_box, box) for box in detected_boxes), default=0.0))
    return {
        "detections": len(detected_boxes),
        "ground_truth_boxes": len(target_boxes),
        "best_iou": [round(float(score), 4) for score in best_scores],
        "mean_best_iou": round(float(np.mean(best_scores)), 4) if best_scores else None,
        "matched_iou_50": sum(score >= 0.5 for score in best_scores),
    }


def _roi_detection_iou_summary(image, target_boxes):
    """Évalue les boîtes candidates après une ROI centrée sur chaque annotation.

    L'annotation COCO sert uniquement à cadrer le crop de benchmark. Les cm ne
    sont ni lus ni déduits de ces boîtes.
    """
    if image is None:
        return {"error": "image illisible"}
    image_height, image_width = image.shape[:2]
    best_scores = []
    detection_counts = []
    for target in target_boxes:
        x1, y1, x2, y2 = map(float, target)
        width, height = x2 - x1, y2 - y1
        margin = 0.15 * max(width, height)
        left = max(0, int(math.floor(x1 - margin)))
        top = max(0, int(math.floor(y1 - margin)))
        right = min(image_width, int(math.ceil(x2 + margin)))
        bottom = min(image_height, int(math.ceil(y2 + margin)))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            best_scores.append(0.0)
            detection_counts.append(0)
            continue
        try:
            edges = preprocess(crop)
            rectangles = detect_objects(edges, min_area=20)
        except (TypeError, ValueError, cv2.error) as error:
            return {"error": str(error)}
        candidates = []
        for rectangle in rectangles:
            bx1, by1, bx2, by2 = rectangle_to_bbox(rectangle)
            candidates.append((bx1 + left, by1 + top, bx2 + left, by2 + top))
        best_scores.append(max((bbox_iou(target, box) for box in candidates), default=0.0))
        detection_counts.append(len(candidates))
    return {
        "best_iou": [round(float(score), 4) for score in best_scores],
        "mean_best_iou": round(float(np.mean(best_scores)), 4) if best_scores else None,
        "matched_iou_50": sum(score >= 0.5 for score in best_scores),
        "mean_candidates_per_roi": round(float(np.mean(detection_counts)), 2) if detection_counts else 0.0,
    }


def evaluate_split(zf: zipfile.ZipFile, split: str, *, run_detection: bool = False):
    annotation_member = _member_for(zf, f"{split}/_annotations.coco.json")
    if annotation_member is None:
        return {"error": f"Annotation COCO absente pour le split {split}."}

    coco = _read_json(zf, annotation_member)
    images = {int(image["id"]): image for image in coco.get("images", []) if "id" in image}
    categories = {int(category["id"]): category.get("name", "") for category in coco.get("categories", []) if "id" in category}
    annotations = [annotation for annotation in coco.get("annotations", []) if annotation.get("image_id") in images]
    annotations_by_image = defaultdict(list)
    for annotation in annotations:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    category_counts = Counter(categories.get(int(annotation.get("category_id", -1)), "unknown") for annotation in annotations)
    annotated_images = {int(annotation["image_id"]) for annotation in annotations}
    target_boxes = 0
    valid_crops = 0
    invalid_crops = 0
    crop_area_ratios = []
    detection_summaries = []
    roi_detection_summaries = []
    unreadable_images = []

    for image_id, image_info in images.items():
        image_member = _member_for(zf, f"{split}/{image_info.get('file_name', '')}")
        image_data = zf.read(image_member) if image_member else None
        image = _decode_image(image_data) if image_data else None
        if image is None:
            unreadable_images.append(image_info.get("file_name", str(image_id)))

        image_target_boxes = []
        for annotation in annotations_by_image.get(image_id, []):
            category_name = categories.get(int(annotation.get("category_id", -1)), "unknown")
            if category_name not in TARGET_CATEGORIES:
                continue
            target_boxes += 1
            box = _annotation_box(annotation, image_info)
            crop = _crop_sanity(image, box)
            if crop["valid"]:
                valid_crops += 1
                if crop["area_ratio"] is not None:
                    crop_area_ratios.append(crop["area_ratio"])
                image_target_boxes.append(box)
            else:
                invalid_crops += 1
        if run_detection and image_target_boxes:
            detection_summaries.append(_detection_iou_summary(image, image_target_boxes))
            roi_detection_summaries.append(_roi_detection_iou_summary(image, image_target_boxes))

    duplicate_names = []
    members_by_basename = defaultdict(list)
    for image_info in images.values():
        members_by_basename[Path(image_info.get("file_name", "")).name.lower()].append(image_info.get("file_name", ""))
    duplicate_names = sorted(name for name, values in members_by_basename.items() if len(values) > 1)

    result = {
        "images": len(images),
        "annotations": len(annotations),
        "annotated_images": len(annotated_images),
        "unlabeled_images": len(images) - len(annotated_images),
        "categories": dict(sorted(category_counts.items())),
        "declared_categories": sorted(categories.values()),
        "empty_declared_categories": sorted(name for name in categories.values() if category_counts.get(name, 0) == 0),
        "target_categories": sorted(TARGET_CATEGORIES),
        "target_boxes": target_boxes,
        "crop_sanity": {
            "valid": valid_crops,
            "invalid": invalid_crops,
            "mean_area_ratio": round(float(np.mean(crop_area_ratios)), 6) if crop_area_ratios else None,
        },
        "duplicate_filenames": duplicate_names,
        "unreadable_images": unreadable_images,
    }
    if run_detection:
        valid_detection = [summary for summary in detection_summaries if "error" not in summary]
        all_scores = [score for summary in valid_detection for score in summary.get("best_iou", [])]
        result["baseline_detection"] = {
            "images_evaluated": len(valid_detection),
            "image_errors": len(detection_summaries) - len(valid_detection),
            "target_boxes": len(all_scores),
            "mean_best_iou": round(float(np.mean(all_scores)), 4) if all_scores else None,
            "recall_iou_50": round(sum(score >= 0.5 for score in all_scores) / len(all_scores), 4) if all_scores else None,
        }
        valid_roi = [summary for summary in roi_detection_summaries if "error" not in summary]
        roi_scores = [score for summary in valid_roi for score in summary.get("best_iou", [])]
        result["roi_crop_detection"] = {
            "images_evaluated": len(valid_roi),
            "image_errors": len(roi_detection_summaries) - len(valid_roi),
            "target_boxes": len(roi_scores),
            "mean_best_iou": round(float(np.mean(roi_scores)), 4) if roi_scores else None,
            "recall_iou_50": round(sum(score >= 0.5 for score in roi_scores) / len(roi_scores), 4) if roi_scores else None,
            "mean_candidates_per_roi": round(float(np.mean([
                summary["mean_candidates_per_roi"] for summary in valid_roi
            ])), 2) if valid_roi else None,
            "roi_margin_fraction": 0.15,
        }
    return result


def evaluate_archive(archive_path: Path, *, splits=SPLITS, run_detection=False):
    """Retourne un rapport JSON sérialisable pour l'archive COCO."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive introuvable : {archive_path}")
    with zipfile.ZipFile(archive_path) as zf:
        members = [member for member in zf.namelist() if not member.endswith("/")]
        hashes = defaultdict(list)
        for member in members:
            if member.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                hashes[hashlib.sha256(zf.read(member)).hexdigest()].append(member)
        duplicate_content = sorted(sorted(values) for values in hashes.values() if len(values) > 1)
        report = {
            "archive": str(archive_path),
            "splits": {split: evaluate_split(zf, split, run_detection=run_detection) for split in splits},
            "duplicate_content": duplicate_content,
            "read_only": True,
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit COCO et benchmark optionnel du détecteur OpenCV.")
    parser.add_argument("archive", type=Path, help="Chemin vers money_rec.v7i.coco.zip")
    parser.add_argument("--split", choices=SPLITS, action="append", help="Split à évaluer, répétable")
    parser.add_argument("--run-detection", action="store_true", help="Lancer preprocess + detect_objects sur les ROI coin/ruler")
    parser.add_argument("--json", type=Path, help="Écrire le rapport JSON à cet emplacement")
    args = parser.parse_args(argv)
    try:
        report = evaluate_archive(args.archive, splits=tuple(args.split or SPLITS), run_detection=args.run_detection)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 2
    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.json:
        args.json.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
