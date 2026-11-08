import cv2
import numpy as np
import pytest

from detect import detect_objects


def make_edges(*rectangles, image_size=(300, 400)):
    """Crée une image synthétique avec des rectangles dessinés en blanc."""
    edges = np.zeros(image_size, dtype=np.uint8)

    for x, y, width, height in rectangles:
        cv2.rectangle(
            edges,
            (x, y),
            (x + width, y + height),
            color=255,
            thickness=2,
        )

    return edges


def test_detect_objects_returns_list():
    edges = make_edges((40, 60, 70, 90))

    result = detect_objects(edges)

    assert isinstance(result, list)


def test_detect_objects_finds_rectangle():
    edges = make_edges((40, 60, 70, 90))

    result = detect_objects(edges)

    assert len(result) == 1


def test_detect_objects_are_sorted_left_to_right():
    edges = make_edges(
        (240, 60, 50, 70),
        (40, 60, 50, 70),
        (140, 60, 50, 70),
    )

    result = detect_objects(edges)

    assert len(result) == 3
    centers_x = [rect[0][0] for rect in result]
    assert centers_x == sorted(centers_x)


def test_empty_image_returns_empty_list():
    edges = np.zeros((300, 400), dtype=np.uint8)

    assert detect_objects(edges) == []


def test_invalid_input_is_rejected():
    with pytest.raises(TypeError):
        detect_objects(None)
