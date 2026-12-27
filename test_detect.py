import cv2
import numpy as np
import pytest
from pathlib import Path

from detect import (
    bbox_iou,
    detect_objects,
    detect_objects_diagnostics,
    detect_objects_with_reference_gate,
    rectangle_to_bbox,
    rank_reference_candidates,
    select_reference_candidate,
    validate_reference_box,
)
from preprocess import preprocess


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


def test_reference_roi_selector_can_choose_non_leftmost_candidate():
    rectangles = [
        ((70.0, 100.0), (60.0, 60.0), 0.0),
        ((270.0, 100.0), (80.0, 40.0), 0.0),
    ]

    selection = select_reference_candidate(rectangles, reference_roi=(230, 80, 80, 40))

    assert selection["index"] == 1
    assert selection["method"] == "roi_iou"
    assert not selection["fallback"]


def test_reference_roi_selector_blocks_when_roi_is_ambiguous_or_missing():
    rectangles = [
        ((70.0, 100.0), (60.0, 60.0), 0.0),
        ((270.0, 100.0), (60.0, 60.0), 0.0),
    ]

    missing = select_reference_candidate(rectangles)
    ambiguous = select_reference_candidate(rectangles, reference_roi=(40, 70, 260, 60), min_iou=0.1)

    assert missing["index"] is None
    assert missing["method"] == "explicit_required"
    assert ambiguous["index"] is None
    assert ambiguous["method"] == "roi_rejected"


def test_reference_roi_selector_blocks_when_overlap_is_too_low():
    rectangles = [((70.0, 100.0), (60.0, 60.0), 0.0), ((270.0, 100.0), (60.0, 60.0), 0.0)]

    selection = select_reference_candidate(rectangles, reference_roi=(500, 500, 20, 20))

    assert selection["index"] is None
    assert selection["method"] == "roi_rejected"
    assert selection["confidence"] == 0.0


def test_reference_gate_preserves_detection_output_shape():
    edges = make_edges((40, 60, 70, 90), (240, 60, 50, 70))

    gated = detect_objects_with_reference_gate(edges, reference_roi=(230, 50, 80, 100))

    assert len(gated["rectangles"]) == 2
    assert gated["reference_index"] == 1
    assert bbox_iou(rectangle_to_bbox(gated["rectangles"][1]), (230, 50, 310, 150)) > 0.4


def test_detection_diagnostics_reports_border_and_thin_rejections():
    edges = make_edges((0, 40, 80, 80), (180, 50, 3, 60), (280, 70, 60, 60))

    result = detect_objects_diagnostics(edges, min_area=100, border_margin=2, min_side_px=6)

    assert result["diagnostics"]["rejected_border"] >= 1
    assert result["diagnostics"]["rejected_thin"] >= 1
    assert result["diagnostics"]["contour_count"] >= result["diagnostics"]["raw_count"]


def test_detection_diagnostics_separates_touching_round_objects():
    edges = np.zeros((300, 500), dtype=np.uint8)
    cv2.circle(edges, (100, 150), 45, 255, 2)
    cv2.circle(edges, (170, 150), 45, 255, 2)

    result = detect_objects_diagnostics(edges, min_area=100)

    assert result["diagnostics"]["split_contours"] == 1
    assert len(result["rectangles"]) == 2
    assert result["diagnostics"]["contour_count"] == 1


def test_near_circular_detection_uses_enclosing_diameter():
    edges = np.zeros((220, 220), dtype=np.uint8)
    cv2.ellipse(edges, (110, 110), (45, 42), 18, 0, 360, 255, 2)

    result = detect_objects_diagnostics(edges, min_area=100)

    assert len(result["rectangles"]) == 1
    _, (width, height), _ = result["rectangles"][0]
    assert width == pytest.approx(height)
    geometry = result["diagnostics"]["circular_measurements"][0]
    assert geometry["diameter_px"] == pytest.approx(width, abs=0.01)
    assert geometry["contour_aspect"] > 1.0


def test_reference_candidates_are_ranked_but_not_selected_implicitly():
    rectangles = [
        ((50.0, 50.0), (100.0, 40.0), 0.0),
        ((200.0, 50.0), (50.0, 48.0), 0.0),
    ]

    ranked = rank_reference_candidates(rectangles, 2.0)

    assert [item["index"] for item in ranked] == [1, 0]
    assert ranked[0]["eligible"]
    assert not ranked[1]["eligible"]


def test_detection_does_not_split_a_single_elongated_object():
    edges = make_edges((40, 120, 280, 24))

    result = detect_objects_diagnostics(edges, min_area=100)

    assert len(result["rectangles"]) == 1
    assert result["diagnostics"]["split_contours"] == 0


def test_diagnostics_reject_small_elongated_text_like_component():
    edges = make_edges((30, 70, 220, 80), (300, 90, 45, 12), image_size=(300, 420))

    result = detect_objects_diagnostics(edges, min_area=100)

    assert result["diagnostics"]["rejected_shape"] == 1
    assert len(result["rectangles"]) == 1
    assert max(result["rectangles"][0][1]) > 200


def test_closed_wallet_outline_suppresses_inner_pocket_seam():
    edges = np.zeros((260, 360), dtype=np.uint8)
    cv2.rectangle(edges, (45, 55), (300, 205), 255, 2)
    cv2.line(edges, (120, 190), (220, 85), 255, 2)
    cv2.line(edges, (120, 190), (200, 190), 255, 2)

    result = detect_objects_diagnostics(edges, min_area=100)

    assert len(result["rectangles"]) == 1
    assert result["diagnostics"]["contour_count"] == 1


def test_dark_body_from_text_seed_is_reported_as_partial_at_frame_edge():
    source = np.full((220, 320, 3), 48, dtype=np.uint8)
    cv2.rectangle(source, (70, 80), (319, 150), (30, 30, 30), -1)
    cv2.putText(source, "SM", (240, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 210, 210), 2)
    edges = np.zeros((220, 320), dtype=np.uint8)
    cv2.rectangle(edges, (238, 108), (286, 116), 255, -1)

    result = detect_objects_diagnostics(edges, min_area=100, source_image=source)

    assert result["diagnostics"]["rejected_shape"] == 1
    partial = result["diagnostics"]["partial_border_candidates"]
    assert len(partial) == 1
    assert partial[0]["bbox"][2] == 320
    assert not result["rectangles"]


def test_reference_box_rejects_incompatible_aspect_ratio():
    rectangle = ((100.0, 100.0), (120.0, 60.0), 0.0)

    valid, reason = validate_reference_box(
        rectangle,
        (300, 400),
        reference_width_cm=8.56,
        reference_height_cm=5.398,
    )

    assert not valid
    assert "aspect" in reason


def test_reference_box_catches_2_55_vs_20_aspect_before_scale():
    rectangle = ((180.0, 120.0), (255.0, 100.0), 0.0)

    valid, reason = validate_reference_box(
        rectangle,
        (400, 500),
        reference_width_cm=2.0,
        reference_height_cm=0.1,
    )

    assert not valid
    assert "2.55 observé contre 20.00 attendu" in reason


def test_single_elongated_coin_with_flat_distance_ridge_is_not_split():
    image = cv2.imread(str(Path(__file__).with_name("images_test") / "objects.jpg"))
    edges = preprocess(image)

    result = detect_objects_diagnostics(edges, min_area=100, source_image=image)

    assert result["diagnostics"]["split_contours"] == 0
    assert result["diagnostics"]["accepted_count"] == 6
    capsule = [
        rectangle for rectangle in result["rectangles"]
        if max(rectangle[1]) > 100 and 1.8 <= max(rectangle[1]) / min(rectangle[1]) <= 2.5
    ]
    assert len(capsule) == 1
