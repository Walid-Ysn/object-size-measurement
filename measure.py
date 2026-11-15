"""Mesure des dimensions réelles des objets détectés (Membre 3).

Entrée : la liste renvoyée par detect_objects() du Membre 2, c'est-à-dire
des rectangles orientés OpenCV ((centre_x, centre_y), (largeur, hauteur), angle)
triés de gauche à droite.

L'objet de référence (taille réelle connue, par ex. une pièce ou un carré
de 2,5 cm) doit être l'objet le plus à gauche de la photo.
"""

import csv

import cv2
import numpy as np

# Un objet est considéré rond (ou carré) si ses deux côtés diffèrent de moins de 10 %
ROUND_TOLERANCE = 0.10

# Erreur de mesure due aux pixels : environ ±1 pixel sur chaque bord, donc ±2 pixels
PIXEL_ERROR_PX = 2.0

# En dessous de cette taille (en pixels), la mesure est peu fiable
MIN_RELIABLE_SIZE_PX = 10.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _check_rectangle(rectangle):
    """Vérifie qu'un rectangle a bien le format ((cx, cy), (w, h), angle)."""
    try:
        (cx, cy), (w, h), angle = rectangle
        float(cx), float(cy), float(w), float(h), float(angle)
    except (TypeError, ValueError):
        raise ValueError(
            "Un rectangle doit avoir le format ((cx, cy), (largeur, hauteur), angle)."
        )
    if w < 0 or h < 0:
        raise ValueError("La largeur et la hauteur d'un rectangle doivent être positives.")


def _check_rectangles(rectangles):
    if not isinstance(rectangles, (list, tuple)):
        raise TypeError("rectangles doit être une liste.")
    if len(rectangles) == 0:
        raise ValueError("Aucun objet détecté : il faut au moins l'objet de référence.")
    for rectangle in rectangles:
        _check_rectangle(rectangle)


def _check_positive(value, name):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} doit être un nombre.")
    if value <= 0:
        raise ValueError(f"{name} doit être strictement positif.")


def rectangle_size_px(rectangle):
    """Renvoie (longueur_px, largeur_px) : la longueur est toujours le plus grand côté."""
    _check_rectangle(rectangle)
    (_, _), (w, h), _ = rectangle
    return float(max(w, h)), float(min(w, h))


# ---------------------------------------------------------------------------
# [Tache 1] Détection de l'objet de référence — 1 h
# ---------------------------------------------------------------------------

def find_reference_object(rectangles):
    """Renvoie l'indice de l'objet de référence : l'objet le plus à gauche.

    On ne suppose pas que la liste est déjà triée : on prend le rectangle
    dont le centre a la plus petite coordonnée x.
    """
    _check_rectangles(rectangles)
    centers_x = [rectangle[0][0] for rectangle in rectangles]
    return int(np.argmin(centers_x))


# ---------------------------------------------------------------------------
# [Tache 2] Calcul du facteur pixels/cm — 1 h
# ---------------------------------------------------------------------------

def compute_pixels_per_cm(reference_rectangle, reference_width_cm, reference_height_cm=None):
    """Calcule le nombre de pixels qui correspondent à 1 cm.

    - Référence carrée ou ronde (pièce) : on donne seulement reference_width_cm,
      comparée au plus grand côté du rectangle.
    - Référence rectangulaire (ex : carte bancaire 8,56 x 5,398 cm) : on donne
      les deux dimensions et on fait la moyenne des deux côtés (plus précis).
    """
    _check_positive(reference_width_cm, "reference_width_cm")
    length_px, width_px = rectangle_size_px(reference_rectangle)
    if length_px == 0:
        raise ValueError("L'objet de référence a une taille nulle en pixels.")

    if reference_height_cm is None:
        return length_px / reference_width_cm

    _check_positive(reference_height_cm, "reference_height_cm")
    real_length = max(reference_width_cm, reference_height_cm)
    real_width = min(reference_width_cm, reference_height_cm)
    return (length_px / real_length + width_px / real_width) / 2


# ---------------------------------------------------------------------------
# [Tache 3] Conversion pixels vers cm/mm — 1 h
# ---------------------------------------------------------------------------

def pixels_to_cm(pixels, pixels_per_cm):
    """Convertit une distance en pixels en centimètres."""
    _check_positive(pixels_per_cm, "pixels_per_cm")
    if pixels < 0:
        raise ValueError("pixels doit être positif ou nul.")
    return pixels / pixels_per_cm


def pixels_to_mm(pixels, pixels_per_cm):
    """Convertit une distance en pixels en millimètres."""
    return pixels_to_cm(pixels, pixels_per_cm) * 10


# ---------------------------------------------------------------------------
# [Tache 4] Calcul longueur et largeur — 1 h
# ---------------------------------------------------------------------------

def is_round(rectangle, tolerance=ROUND_TOLERANCE):
    """Vrai si les deux côtés sont presque égaux (objet rond, ex : pièce)."""
    length_px, width_px = rectangle_size_px(rectangle)
    if length_px == 0:
        return False
    return (length_px - width_px) / length_px <= tolerance


def measure_object(rectangle, pixels_per_cm):
    """Renvoie les dimensions réelles d'un objet sous forme de dictionnaire.

    - length_cm / width_cm : longueur (plus grand côté) et largeur.
    - diameter_cm : diamètre si l'objet est rond (côtés presque égaux), sinon None.
      Remarque : un carré a aussi deux côtés égaux, le diamètre est alors son côté.
    - error_cm : marge d'erreur (±) due à la précision d'un pixel.
    """
    length_px, width_px = rectangle_size_px(rectangle)
    length_cm = pixels_to_cm(length_px, pixels_per_cm)
    width_cm = pixels_to_cm(width_px, pixels_per_cm)
    round_object = is_round(rectangle)
    diameter_cm = (length_cm + width_cm) / 2 if round_object else None
    (cx, cy), _, angle = rectangle
    return {
        "length_cm": round(length_cm, 2),
        "width_cm": round(width_cm, 2),
        "length_mm": round(length_cm * 10, 1),
        "width_mm": round(width_cm * 10, 1),
        "is_round": round_object,
        "diameter_cm": round(diameter_cm, 2) if round_object else None,
        "diameter_mm": round(diameter_cm * 10, 1) if round_object else None,
        "error_cm": round(pixels_to_cm(PIXEL_ERROR_PX, pixels_per_cm), 2),
        "center": (round(float(cx), 1), round(float(cy), 1)),
        "angle": round(float(angle), 1),
        "rectangle": rectangle,
    }


def measure_objects(rectangles, reference_width_cm, reference_height_cm=None, min_size_cm=None):
    """Fonction principale à appeler après detect_objects().

    min_size_cm (optionnel) : les objets dont la largeur réelle est plus petite
    sont considérés comme du bruit (texture du fond, reflets...) et retirés.

    Renvoie un dictionnaire :
        {
            "pixels_per_cm": float,
            "reference_index": int,
            "objects": [ {index, is_reference, length_cm, width_cm, length_mm,
                          width_mm, is_round, diameter_cm, diameter_mm, error_cm,
                          center, angle, rectangle}, ... ],
            "warnings": [str, ...]   # problèmes de mesure à afficher à l'utilisateur
        }

    Les erreurs bloquantes (aucun objet, taille de référence <= 0, référence
    de taille nulle...) lèvent ValueError ou TypeError. Les problèmes non
    bloquants sont ajoutés dans "warnings".
    """
    reference_index = find_reference_object(rectangles)
    reference = rectangles[reference_index]
    pixels_per_cm = compute_pixels_per_cm(reference, reference_width_cm, reference_height_cm)

    warnings = []
    if len(rectangles) == 1:
        warnings.append("Seul l'objet de référence a été détecté : aucun objet à mesurer.")
    if reference_height_cm is None and not is_round(reference):
        warnings.append(
            "La référence n'est ni ronde ni carrée : donnez aussi reference_height_cm "
            "pour une mesure correcte."
        )

    if min_size_cm is not None:
        _check_positive(min_size_cm, "min_size_cm")

    objects = []
    ignored = 0
    for position, rectangle in enumerate(rectangles):
        measure = measure_object(rectangle, pixels_per_cm)
        is_reference = position == reference_index

        # Retire le bruit : objet trop fin en taille réelle (jamais la référence)
        if not is_reference and min_size_cm is not None and measure["width_cm"] < min_size_cm:
            ignored += 1
            continue

        index = len(objects)
        if is_reference:
            new_reference_index = index
        measure["index"] = index
        measure["is_reference"] = is_reference
        objects.append(measure)

        if rectangle_size_px(rectangle)[1] < MIN_RELIABLE_SIZE_PX:
            warnings.append(f"Objet {index} très petit sur l'image : mesure peu fiable.")

    if ignored:
        warnings.append(f"{ignored} objet(s) plus petit(s) que {min_size_cm} cm ignoré(s) (bruit).")
    reference_index = new_reference_index

    return {
        "pixels_per_cm": round(pixels_per_cm, 4),
        "reference_index": reference_index,
        "objects": objects,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Outils pour l'intégration (Membre 4) : export CSV et dessin
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "index", "is_reference", "length_cm", "width_cm", "length_mm", "width_mm",
    "diameter_cm", "error_cm",
]


def save_results_csv(result, path):
    """Enregistre les mesures dans un fichier CSV."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["objects"])


def draw_measurements(image, result):
    """Dessine les rectangles et les dimensions sur une copie de l'image.

    Référence en bleu, autres objets en vert.
    """
    output = image.copy()
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    for obj in result["objects"]:
        color = (255, 0, 0) if obj["is_reference"] else (0, 255, 0)
        box = cv2.boxPoints(obj["rectangle"]).astype(np.int32)
        cv2.drawContours(output, [box], -1, color, 2)

        if obj["is_round"]:
            label = f"D = {obj['diameter_cm']:.1f} cm"
        else:
            label = f"{obj['length_cm']:.1f} x {obj['width_cm']:.1f} cm"
        if obj["is_reference"]:
            label = "REF " + label
        x = int(box[:, 0].min())
        y = max(int(box[:, 1].min()) - 8, 12)
        cv2.putText(output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return output


#  [Tache 5] Tests et corrections — 1 h
# Cette tâche se réalise dans test_measure.py en lançant :
# python -m pytest -q
