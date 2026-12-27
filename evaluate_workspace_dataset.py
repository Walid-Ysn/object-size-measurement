"""Audit des images 2D et des métadonnées locales, sans inventer de cm."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from detect import detect_objects_diagnostics
from preprocess import preprocess


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def audit_workspace_dataset(dataset_dir: Path = DATA_DIR / "dataset_objets_2d"):
    """Vérifie les fichiers et lance Stage 1–2 une fois par MD5 unique."""
    dataset_dir = Path(dataset_dir)
    archive = dataset_dir / "dataset_objets_2d.zip"
    metadata_path = dataset_dir / "dataset_mesures.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not archive.is_file():
        raise FileNotFoundError(archive)

    decoded = {}
    missing = []
    unsafe = []
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            path = PurePosixPath(member.filename.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts:
                unsafe.append(member.filename)
                continue
            decoded[path.as_posix()] = zf.read(member)

    rows = metadata.get("images", [])
    unique = {}
    mismatch = []
    for row in rows:
        rel = PurePosixPath(str(row.get("path", ""))).as_posix()
        payload = decoded.get(rel)
        if payload is None:
            missing.append(rel)
            continue
        digest = hashlib.md5(payload).hexdigest()
        if digest != row.get("md5"):
            mismatch.append(rel)
        unique.setdefault(digest, (rel, payload))

    image_results = []
    for digest, (rel, payload) in unique.items():
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            image_results.append({"path": rel, "error": "Image illisible."})
            continue
        detection = detect_objects_diagnostics(
            preprocess(image), min_area=100, source_image=image
        )
        image_results.append({
            "path": rel,
            "md5": digest,
            "dimensions_px": [int(image.shape[1]), int(image.shape[0])],
            "detections": detection["diagnostics"]["accepted_count"],
            "diagnostics": detection["diagnostics"],
            "ground_truth_cm": None,
        })

    duplicate_hashes = Counter(row.get("md5") for row in rows)
    return {
        "files_declared": len(rows),
        "unique_md5": len(unique),
        "duplicate_files": sum(count - 1 for count in duplicate_hashes.values()),
        "metadata_missing_cm": sum(
            row.get("reference_object", {}).get("real_width_cm") is None
            and row.get("reference_object", {}).get("real_height_cm") is None
            for row in rows
        ),
        "missing_archive_entries": missing,
        "md5_mismatches": mismatch,
        "unsafe_archive_paths": unsafe,
        "unique_image_results": image_results,
        "cm_error_reported": False,
    }


if __name__ == "__main__":
    print(json.dumps(audit_workspace_dataset(), ensure_ascii=False, indent=2))
