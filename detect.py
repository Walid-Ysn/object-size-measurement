"""Détection d'objets à partir d'une image de contours."""

import cv2
import numpy as np


def detect_objects(edges, min_area=100):
    """Détecte les objets et renvoie leurs rectangles orientés,
    triés de gauche à droite.

    Chaque rectangle est au format OpenCV :
    ((centre_x, centre_y), (largeur, hauteur), angle).
    """

    if not isinstance(edges, np.ndarray):
        raise TypeError("edges doit être un tableau NumPy.")

    if edges.size == 0:
        raise ValueError("edges ne doit pas être vide.")

    if edges.ndim != 2:
        raise ValueError("edges doit être une image en niveaux de gris (2D).")

    if min_area < 0:
        raise ValueError("min_area doit être positif ou nul.")

    # [Tache 1] Extraction des contours — 1 h
    # Recherche les contours présents dans l'image de bords.
    binary = cv2.threshold(
        edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]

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
