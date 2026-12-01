"""Validation and visual comparisons for the preprocessing pipeline."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from preprocess import (
    apply_gaussian_blur,
    convert_to_grayscale,
    detect_edges,
    preprocess,
)

BASE_DIR = Path(__file__).resolve().parent
DOSSIER_IMAGES = BASE_DIR / "images_test"
DOSSIER_TESTS = BASE_DIR / "results" / "tests"
IMAGES = ("objects.jpg", "objects2.jpg")


def preparer_apercu(image, titre):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    hauteur, largeur = image.shape[:2]
    nouvelle_largeur = 400
    nouvelle_hauteur = int(hauteur * nouvelle_largeur / largeur)
    apercu = cv2.resize(image, (nouvelle_largeur, nouvelle_hauteur))
    cv2.putText(
        apercu,
        titre,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    return apercu


def comparer_image(image):
    cleaned = preprocess(image)
    assert cleaned.ndim == 2
    assert cleaned.dtype == np.uint8
    assert cleaned.shape == image.shape[:2]
    assert np.all(np.isin(np.unique(cleaned), [0, 255]))

    gray = convert_to_grayscale(image)
    canny = detect_edges(apply_gaussian_blur(gray))
    comparison = cv2.hconcat(
        [
            preparer_apercu(image, "Original"),
            preparer_apercu(canny, "Canny"),
            preparer_apercu(cleaned, "Nettoyage"),
        ]
    )
    return cleaned, comparison


def test_preprocess_and_save_comparisons(tmp_path):
    for image_name in IMAGES:
        image = cv2.imread(str(DOSSIER_IMAGES / image_name))
        assert image is not None, f"Image introuvable : {image_name}"

        cleaned, comparison = comparer_image(image)
        assert cv2.countNonZero(cleaned) > 0

        output = tmp_path / f"{Path(image_name).stem}_comparaison.png"
        assert cv2.imwrite(str(output), comparison)


@pytest.mark.parametrize(
    "image",
    [None, [], np.zeros((10, 10, 1), dtype=np.uint8)],
)
def test_preprocess_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        preprocess(image)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((0, 10), dtype=np.uint8),
        np.zeros((10, 0, 3), dtype=np.uint8),
        np.zeros((10, 10, 0), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
    ],
)
def test_preprocess_rejects_empty_or_unsupported_images(image):
    with pytest.raises(ValueError):
        preprocess(image)


@pytest.mark.parametrize(
    "channels",
    [3, 4],
)
def test_preprocess_handles_non_contiguous_images(channels):
    image = np.zeros((20, 40, channels), dtype=np.uint8)[:, ::2]
    assert not image.flags.c_contiguous

    result = preprocess(image)

    assert result.shape == (20, 20)
    assert result.dtype == np.uint8


def test_preprocess_handles_non_contiguous_grayscale_image():
    image = np.zeros((20, 40), dtype=np.uint8)[:, ::2]
    assert not image.flags.c_contiguous

    result = preprocess(image)

    assert result.shape == (20, 20)
    assert result.dtype == np.uint8


@pytest.mark.parametrize("shape", [(1, 1), (1, 64), (64, 1)])
def test_preprocess_handles_small_extreme_aspect_ratios(shape):
    image = np.zeros(shape, dtype=np.uint8)

    result = preprocess(image)

    assert result.shape == shape
    assert result.dtype == np.uint8


def main():
    DOSSIER_TESTS.mkdir(parents=True, exist_ok=True)
    succeeded = 0

    for image_name in IMAGES:
        image = cv2.imread(str(DOSSIER_IMAGES / image_name))
        if image is None:
            print(f"ERREUR : image introuvable ({image_name})")
            continue

        try:
            cleaned, comparison = comparer_image(image)
            output = DOSSIER_TESTS / f"{Path(image_name).stem}_comparaison.png"
            if not cv2.imwrite(str(output), comparison):
                raise RuntimeError(f"Sauvegarde impossible : {output}")
            print(f"{image_name} : {cv2.countNonZero(cleaned)} pixels de contour")
            print(f"Comparaison créée : {output.name}")
            succeeded += 1
        except (AssertionError, cv2.error, RuntimeError) as error:
            print(f"ERREUR pendant le test ({image_name}) : {error}")

    print(f"Résultat : {succeeded}/{len(IMAGES)} tests réussis")
    if succeeded != len(IMAGES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
