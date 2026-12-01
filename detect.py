"""Détection d'objets à partir d'une image de contours."""

import math
from numbers import Real

import cv2
import numpy as np


def detect_objects(edges, min_area=100):
    """Return external contours as oriented rectangles, left-to-right.

    Rectangles use OpenCV's ``((center_x, center_y), (width, height), angle)``
    format. The pipeline assumes the leftmost detected object is the reference
    object. It does not correct perspective, so measurements assume objects
    share a plane with that reference. ``RETR_EXTERNAL`` can merge or hide
    nested, overlapping, or background-connected contours.
    """

    if not isinstance(edges, np.ndarray):
        raise TypeError("edges doit être un tableau NumPy.")

    if edges.size == 0:
        raise ValueError("edges ne doit pas être vide.")

    if edges.ndim != 2:
        raise ValueError("edges doit être une image en niveaux de gris (2D).")

    if edges.dtype != np.uint8:
        raise TypeError("edges doit utiliser le type uint8.")

    if isinstance(min_area, bool) or not isinstance(min_area, Real):
        raise TypeError("min_area doit être un nombre positif ou nul.")
    if not math.isfinite(float(min_area)) or min_area < 0:
        raise ValueError("min_area doit être un nombre fini, positif ou nul.")

    # [Tache 1] Extraction des contours — 1 h
    # Recherche les contours présents dans l'image de bords.
    binary = cv2.threshold(
        edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]
    foreground_pixels = cv2.countNonZero(binary)
    if foreground_pixels == 0 or foreground_pixels == binary.size:
        return []

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    rectangles = []

    for contour in contours:
        # [Tache 2] Détection des objets — 1 h 30
        # Écarte les contours trop petits, souvent dus au bruit.
        if cv2.contourArea(contour) < min_area:
            continue

        # [Tache 3] Calcul des Bounding Boxes — 1 h
        # Calcule le rectangle orienté minimal qui contient le contour.
        rectangle = cv2.minAreaRect(contour)
        rectangles.append(rectangle)

    # [Tache 4] Identification et localisation des objets — 1 h
    # Trie les rectangles selon la coordonnée horizontale de leur centre.
    rectangles.sort(key=lambda rect: rect[0][0])

    return rectangles


#  Tests et corrections — 1 h
# Cette tâche se réalise dans test_detect.py en lançant :
# python -m pytest -q
