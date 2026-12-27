import cv2
import numpy as np

from preprocess import detect_edges, preprocess, preprocess_steps


def test_preprocess_keeps_binary_output_shape_for_a_low_contrast_object():
    image = np.full((160, 220, 3), 42, dtype=np.uint8)
    cv2.rectangle(image, (45, 40), (175, 120), (86, 86, 86), thickness=-1)

    gray, bilateral, canny, cleaned = preprocess_steps(image)
    edges = preprocess(image)

    assert gray.shape == image.shape[:2]
    assert bilateral.dtype == np.uint8
    assert canny.dtype == np.uint8
    assert cleaned.shape == image.shape[:2]
    assert np.count_nonzero(edges) > 0
    assert set(np.unique(edges)).issubset({0, 255})


def test_detect_edges_rejects_invalid_intermediate_image():
    try:
        detect_edges(np.zeros((0, 20), dtype=np.uint8))
    except ValueError as error:
        assert "image 2D" in str(error)
    else:
        raise AssertionError("Une image intermédiaire vide doit être refusée.")
