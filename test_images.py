"""Check that each bundled sample image can be read by OpenCV."""

from pathlib import Path

import cv2
import pytest

IMAGE_DIR = Path(__file__).resolve().parent / "images_test"
IMAGES = (
    "objet_simple.jpg",
    "objets_multiples.jpg",
    "objet reference.jpg",
    "objects.jpg",
    "objects2.jpg",
    "fond complexe.jpg",
)


@pytest.mark.parametrize("image_name", IMAGES)
def test_sample_image_loads(image_name):
    image = cv2.imread(str(IMAGE_DIR / image_name))
    assert image is not None, f"Impossible de charger {image_name}"
    assert image.ndim == 3
    assert image.shape[2] == 3


def main():
    succeeded = 0
    for image_name in IMAGES:
        image_path = IMAGE_DIR / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Erreur : impossible de charger {image_name}")
            print(f"Chemin vérifié : {image_path}")
            continue

        height, width, channels = image.shape
        print(f"Image chargée : {image_name}")
        print(f"Dimensions : {width} x {height}; canaux : {channels}")
        succeeded += 1

    print(f"Résultat : {succeeded}/{len(IMAGES)} images chargées.")
    if succeeded != len(IMAGES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
