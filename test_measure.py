import cv2
import numpy as np
import pytest

from detect import detect_objects
from measure import (
    compute_pixels_per_cm,
    draw_measurements,
    find_reference_object,
    is_round,
    measure_object,
    measure_objects,
    pixels_to_cm,
    pixels_to_mm,
    save_results_csv,
)

PPCM = 40.0  # dans les tests : 40 pixels = 1 cm


def make_edges(*rectangles, image_size=(300, 500)):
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


def rect(cx, cy, width, height, angle=0.0):
    """Rectangle au même format que detect_objects()."""
    return ((cx, cy), (width, height), angle)


# --- Tache 1 : objet de référence -----------------------------------------

def test_reference_is_leftmost_even_if_not_sorted():
    rectangles = [rect(300, 50, 50, 50), rect(60, 50, 100, 100), rect(500, 50, 20, 20)]

    assert find_reference_object(rectangles) == 1


def test_reference_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        find_reference_object([])
    with pytest.raises(TypeError):
        find_reference_object(None)
    with pytest.raises(ValueError):
        find_reference_object([(1, 2, 3)])


# --- Tache 2 : facteur pixels/cm ------------------------------------------

def test_pixels_per_cm_square_reference():
    assert compute_pixels_per_cm(rect(0, 0, 100, 100), 2.5) == pytest.approx(PPCM)


def test_pixels_per_cm_card_reference():
    card = rect(0, 0, 8.56 * PPCM, 5.398 * PPCM)

    assert compute_pixels_per_cm(card, 8.56, 5.398) == pytest.approx(PPCM)


def test_pixels_per_cm_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        compute_pixels_per_cm(rect(0, 0, 100, 100), 0)
    with pytest.raises(TypeError):
        compute_pixels_per_cm(rect(0, 0, 100, 100), "2.5")
    with pytest.raises(ValueError):
        compute_pixels_per_cm(rect(0, 0, 0, 0), 2.5)


# --- Tache 3 : conversion pixels vers cm/mm --------------------------------

def test_conversions():
    assert pixels_to_cm(200, PPCM) == pytest.approx(5.0)
    assert pixels_to_mm(200, PPCM) == pytest.approx(50.0)
    with pytest.raises(ValueError):
        pixels_to_cm(10, 0)
    with pytest.raises(ValueError):
        pixels_to_cm(-5, PPCM)


# --- Tache 4 : longueur et largeur ----------------------------------------

def test_length_is_longest_side():
    measure = measure_object(rect(0, 0, 120, 200, 90), PPCM)

    assert measure["length_cm"] == pytest.approx(5.0)
    assert measure["width_cm"] == pytest.approx(3.0)
    assert measure["length_mm"] == pytest.approx(50.0)


def test_pipeline_with_detect_objects():
    # Référence 2,5 x 2,5 cm à gauche, objet 5 x 3 cm à droite (40 px/cm)
    edges = make_edges((20, 50, 100, 100), (200, 50, 200, 120))

    rectangles = detect_objects(edges)
    result = measure_objects(rectangles, reference_width_cm=2.5)

    assert result["reference_index"] == 0
    reference, objet = result["objects"]
    assert reference["is_reference"]
    assert not objet["is_reference"]
    assert objet["length_cm"] == pytest.approx(5.0, abs=0.1)
    assert objet["width_cm"] == pytest.approx(3.0, abs=0.1)


def test_tilted_object_is_measured():
    edges = np.zeros((400, 600), dtype=np.uint8)
    cv2.rectangle(edges, (20, 50), (120, 150), 255, 2)  # référence 2,5 cm
    box = cv2.boxPoints(((400, 220), (160, 80), 30)).astype(np.int32)  # 4 x 2 cm incliné
    cv2.polylines(edges, [box], True, 255, 2)

    result = measure_objects(detect_objects(edges), reference_width_cm=2.5)

    objet = result["objects"][1]
    assert objet["length_cm"] == pytest.approx(4.0, abs=0.15)
    assert objet["width_cm"] == pytest.approx(2.0, abs=0.15)


# --- Diamètre (objets ronds) --------------------------------------------

def test_round_object_has_diameter():
    edges = np.zeros((300, 500), dtype=np.uint8)
    cv2.rectangle(edges, (20, 50), (120, 150), 255, 2)  # référence 2,5 cm
    cv2.circle(edges, (300, 150), 60, 255, 2)            # disque de 3 cm de diamètre

    result = measure_objects(detect_objects(edges), reference_width_cm=2.5)

    disque = result["objects"][1]
    assert disque["is_round"]
    assert disque["diameter_cm"] == pytest.approx(3.0, abs=0.1)
    assert disque["diameter_mm"] == pytest.approx(30.0, abs=1.0)


def test_long_object_has_no_diameter():
    measure = measure_object(rect(0, 0, 200, 120), PPCM)

    assert not measure["is_round"]
    assert measure["diameter_cm"] is None
    assert is_round(rect(0, 0, 100, 95))


# --- Gestion des erreurs de mesure ------------------------------------------

def test_error_margin_in_cm():
    measure = measure_object(rect(0, 0, 200, 120), PPCM)

    assert measure["error_cm"] == pytest.approx(0.05)  # 2 px / 40 px par cm


def test_warning_when_only_reference():
    result = measure_objects([rect(60, 50, 100, 100)], reference_width_cm=2.5)

    assert len(result["objects"]) == 1
    assert any("aucun objet" in w for w in result["warnings"])


def test_warning_when_reference_is_not_square():
    rectangles = [rect(60, 50, 200, 100), rect(300, 50, 80, 80)]

    result = measure_objects(rectangles, reference_width_cm=8.56)

    assert any("reference_height_cm" in w for w in result["warnings"])


def test_warning_for_tiny_object():
    rectangles = [rect(60, 50, 100, 100), rect(300, 50, 6, 6)]

    result = measure_objects(rectangles, reference_width_cm=2.5)

    assert any("peu fiable" in w for w in result["warnings"])


def test_no_warning_in_normal_case():
    edges = make_edges((20, 50, 100, 100), (200, 50, 200, 120))

    result = measure_objects(detect_objects(edges), reference_width_cm=2.5)

    assert result["warnings"] == []


def test_negative_size_is_rejected():
    with pytest.raises(ValueError):
        measure_object(rect(0, 0, -10, 20), PPCM)
    with pytest.raises(ValueError):
        measure_objects([rect(0, 0, 100, 100)], reference_width_cm=-2.5)


def test_min_size_removes_noise():
    rectangles = [rect(60, 50, 100, 100), rect(300, 50, 200, 120), rect(450, 50, 80, 6)]

    result = measure_objects(rectangles, reference_width_cm=2.5, min_size_cm=0.5)

    assert len(result["objects"]) == 2
    assert result["objects"][0]["is_reference"]
    assert [o["index"] for o in result["objects"]] == [0, 1]
    assert any("ignoré" in w for w in result["warnings"])


def test_min_size_never_removes_reference():
    rectangles = [rect(60, 50, 100, 10), rect(300, 50, 200, 120)]

    result = measure_objects(rectangles, 2.5, 0.25, min_size_cm=0.5)

    assert result["objects"][result["reference_index"]]["is_reference"]


# --- Outils pour le Membre 4 -----------------------------------------------

def test_csv_and_drawing(tmp_path):
    edges = make_edges((20, 50, 100, 100), (200, 50, 200, 120))
    result = measure_objects(detect_objects(edges), reference_width_cm=2.5)

    path = tmp_path / "mesures.csv"
    save_results_csv(result, str(path))
    lines = path.read_text(encoding="utf-8").strip().splitlines()

    assert lines[0] == (
        "index,is_reference,length_cm,width_cm,length_mm,width_mm,diameter_cm,error_cm"
    )
    assert len(lines) == 3
    assert draw_measurements(edges, result).shape == (300, 500, 3)
