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


@pytest.mark.parametrize(
    "edges",
    [np.zeros((20, 30), dtype=np.uint8), np.full((20, 30), 255, dtype=np.uint8)],
)
def test_uniform_edge_maps_return_no_objects(edges):
    assert detect_objects(edges) == []


def test_no_contours_passing_min_area_returns_empty_list():
    edges = make_edges((40, 60, 10, 10))

    assert detect_objects(edges, min_area=10_000) == []


def test_invalid_input_is_rejected():
    with pytest.raises(TypeError):
        detect_objects(None)


def test_invalid_min_area_is_rejected():
    with pytest.raises(TypeError):
        detect_objects(make_edges(), "100")
    with pytest.raises(ValueError):
        detect_objects(make_edges(), float("nan"))
    with pytest.raises(TypeError, match="uint8"):
        detect_objects(np.zeros((10, 10), dtype=np.float32))
