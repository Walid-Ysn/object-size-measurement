import json
import zipfile

import cv2
import numpy as np

from evaluate_coco import evaluate_archive


def _image_bytes():
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 8), (30, 28), (255, 255, 255), 2)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def _write_split(archive, split, annotations):
    archive.writestr(f"{split}/image.jpg", _image_bytes())
    archive.writestr(
        f"{split}/_annotations.coco.json",
        json.dumps({
            "images": [{"id": 1, "file_name": "image.jpg", "width": 60, "height": 40}],
            "categories": [
                {"id": 1, "name": "coin"},
                {"id": 2, "name": "money"},
                {"id": 3, "name": "ruler"},
            ],
            "annotations": annotations,
        }),
    )


def test_coco_archive_parser_reports_counts_and_crop_sanity(tmp_path):
    archive_path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_split(archive, "train", [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 8, 20, 20]}])
        _write_split(archive, "valid", [])

    report = evaluate_archive(archive_path, run_detection=True)

    assert report["read_only"] is True
    assert report["splits"]["train"]["images"] == 1
    assert report["splits"]["train"]["categories"] == {"coin": 1}
    assert report["splits"]["train"]["target_boxes"] == 1
    assert report["splits"]["train"]["crop_sanity"]["valid"] == 1
    assert report["splits"]["train"]["roi_crop_detection"]["target_boxes"] == 1
    assert report["splits"]["train"]["roi_crop_detection"]["images_evaluated"] == 1
    assert report["splits"]["valid"]["unlabeled_images"] == 1
