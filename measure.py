"""Mesure des dimensions réelles des objets détectés (Membre 3).

Entrée : la liste renvoyée par detect_objects() du Membre 2, c'est-à-dire
des rectangles orientés OpenCV ((centre_x, centre_y), (largeur, hauteur), angle)
triés de gauche à droite.

L'objet de référence (taille réelle connue, par ex. une pièce ou un carré
de 2,5 cm) doit être sélectionné explicitement par l'interface. La sélection
« objet le plus à gauche » reste uniquement pour les appels historiques directs.
"""

import csv
import math
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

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
    except (TypeError, ValueError):
        raise ValueError(
            "Un rectangle doit avoir le format ((cx, cy), (largeur, hauteur), angle)."
        )
    values = (cx, cy, w, h, angle)
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise ValueError("Les coordonnées, dimensions et angle du rectangle doivent être numériques.")
    try:
        finite_values = all(math.isfinite(float(value)) for value in values)
    except OverflowError:
        finite_values = False
    if not finite_values:
        raise ValueError("Les coordonnées, dimensions et angle du rectangle doivent être finis.")
    if w <= 0 or h <= 0:
        raise ValueError("La largeur et la hauteur d'un rectangle doivent être strictement positives.")


def _check_rectangles(rectangles):
    if not isinstance(rectangles, (list, tuple)):
        raise TypeError("rectangles doit être une liste.")
    if len(rectangles) == 0:
        raise ValueError("Aucun objet détecté : il faut au moins l'objet de référence.")
    for rectangle in rectangles:
        _check_rectangle(rectangle)


def _check_positive(value, name):
    labels = {
        "reference_width_cm": "la largeur réelle de référence",
        "reference_height_cm": "la hauteur réelle de référence",
        "pixels_per_cm": "l'échelle en pixels par cm",
        "min_size_cm": "la taille minimale en cm",
        "anisotropy_tolerance": "la tolérance d'anisotropie",
        "calibrated_scale": "l'échelle calculée",
    }
    label = labels.get(name, name)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} doit être un nombre.")
    try:
        finite = math.isfinite(float(value))
    except OverflowError:
        finite = False
    if not finite or value <= 0:
        raise ValueError(f"{label} doit être un nombre fini strictement positif.")


def rectangle_size_px(rectangle):
    """Renvoie (longueur_px, largeur_px) : la longueur est toujours le plus grand côté."""
    _check_rectangle(rectangle)
    (_, _), (w, h), _ = rectangle
    return float(max(w, h)), float(min(w, h))


def rectangle_angle_deg(rectangle):
    """Renvoie l'angle du grand côté dans une convention stable [-90, 90)."""
    _check_rectangle(rectangle)
    (_, _), (w, h), angle = rectangle
    normalized = float(angle) + (90.0 if w < h else 0.0)
    while normalized >= 90.0:
        normalized -= 180.0
    while normalized < -90.0:
        normalized += 180.0
    return normalized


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
    return compute_scale_details(
        reference_rectangle,
        reference_width_cm,
        reference_height_cm,
    )["pixels_per_cm"]


def compute_scale_details(
    reference_rectangle,
    reference_width_cm,
    reference_height_cm=None,
    *,
    anisotropy_tolerance=0.08,
):
    """Calcule l'échelle et expose les deux axes de calibration.

    Une boîte rectangulaire ne peut pas être calibrée avec une seule dimension
    réelle : le calcul est bloqué au lieu de produire une échelle plausible.
    Pour une référence carrée ou ronde, la largeur seule reste suffisante.
    """
    _check_positive(reference_width_cm, "reference_width_cm")
    _check_positive(anisotropy_tolerance, "anisotropy_tolerance")
    length_px, width_px = rectangle_size_px(reference_rectangle)

    if reference_height_cm is None:
        if not is_round(reference_rectangle):
            raise ValueError(
                "Une référence rectangulaire nécessite sa hauteur réelle en cm."
            )
        px_per_length = length_px / float(reference_width_cm)
        px_per_width = width_px / float(reference_width_cm)
    else:
        _check_positive(reference_height_cm, "reference_height_cm")
        real_length = max(float(reference_width_cm), float(reference_height_cm))
        real_width = min(float(reference_width_cm), float(reference_height_cm))
        px_per_length = length_px / real_length
        px_per_width = width_px / real_width

    pixels_per_cm = (px_per_length + px_per_width) / 2
    anisotropy_ratio = max(px_per_length, px_per_width) / min(px_per_length, px_per_width)
    warnings = []
    if anisotropy_ratio - 1 > float(anisotropy_tolerance):
        warnings.append(
            "Les deux axes de la référence donnent une échelle différente "
            f"({px_per_length:.2f} contre {px_per_width:.2f} px/cm) : vérifier la perspective."
        )
    return {
        "pixels_per_cm": float(pixels_per_cm),
        "px_per_length_cm": float(px_per_length),
        "px_per_width_cm": float(px_per_width),
        "anisotropy_ratio": float(anisotropy_ratio),
        "warnings": warnings,
    }


def compute_scale(ref_box, ref_size_cm, ref_height_cm=None):
    """Calcule les pixels par cm à partir d'une boîte de référence validée."""
    return compute_pixels_per_cm(ref_box, ref_size_cm, ref_height_cm)


# ---------------------------------------------------------------------------
# [Tache 3] Conversion pixels vers cm/mm — 1 h
# ---------------------------------------------------------------------------

def pixels_to_cm(pixels, pixels_per_cm):
    """Convertit une distance en pixels en centimètres."""
    _check_positive(pixels_per_cm, "pixels_per_cm")
    if isinstance(pixels, bool) or not isinstance(pixels, Real):
        raise TypeError("pixels doit être un nombre.")
    try:
        finite = math.isfinite(float(pixels))
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("pixels doit être un nombre fini.")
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
    length_cm, width_cm = measure(rectangle, pixels_per_cm)
    length_cm_raw = pixels_to_cm(length_px, pixels_per_cm)
    width_cm_raw = pixels_to_cm(width_px, pixels_per_cm)
    round_object = is_round(rectangle)
    diameter_cm = (length_cm_raw + width_cm_raw) / 2 if round_object else None
    (cx, cy), _, _ = rectangle
    return {
        "length_cm": round(length_cm, 2),
        "width_cm": round(width_cm, 2),
        "length_mm": round(length_cm_raw * 10, 1),
        "width_mm": round(width_cm_raw * 10, 1),
        "is_round": round_object,
        "diameter_cm": round(diameter_cm, 2) if round_object else None,
        "diameter_mm": round(diameter_cm * 10, 1) if round_object else None,
        "error_cm": round(pixels_to_cm(PIXEL_ERROR_PX, pixels_per_cm), 2),
        "center": (round(float(cx), 1), round(float(cy), 1)),
        "angle": round(rectangle_angle_deg(rectangle), 1),
        "rectangle": rectangle,
    }


def measure(box, px_per_cm):
    """Compatibility API returning ``(length_cm, width_cm)``."""
    length_px, width_px = rectangle_size_px(box)
    return (
        round(pixels_to_cm(length_px, px_per_cm), 2),
        round(pixels_to_cm(width_px, px_per_cm), 2),
    )


def measure_objects(
    rectangles,
    reference_width_cm,
    reference_height_cm=None,
    min_size_cm=None,
    reference_index=None,
    *,
    allow_legacy_leftmost=False,
    calibrated_scale=None,
):
    """Fonction principale à appeler après detect_objects().

    min_size_cm (optionnel) : les objets dont la largeur réelle est plus petite
    sont considérés comme du bruit (texture du fond, reflets...) et retirés.
    reference_index : position, à partir de zéro, du rectangle de référence
    dans la liste d'entrée. Il est obligatoire pour éviter une calibration
    silencieuse sur un objet arbitraire.
    allow_legacy_leftmost : garde de compatibilité explicite pour les anciens
    scripts qui ne peuvent pas encore transmettre l'indice.
    calibrated_scale : échelle déjà calculée par compute_scale dans l'interface.
    Elle est vérifiée contre les dimensions de la boîte avant d'être utilisée.

    reference_index est la position de la référence dans la liste retournée
    après filtrage, tandis que l'argument optionnel est une position d'entrée.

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
    _check_rectangles(rectangles)
    if reference_index is None:
        if not isinstance(allow_legacy_leftmost, bool):
            raise TypeError("L'option de compatibilité doit être un booléen.")
        if not allow_legacy_leftmost:
            raise ValueError(
                "Choisissez explicitement la boîte de référence."
            )
        reference_index = find_reference_object(rectangles)
    elif isinstance(reference_index, bool) or not isinstance(reference_index, Integral):
        raise TypeError("L'indice de référence doit être un entier.")
    elif not 0 <= reference_index < len(rectangles):
        raise ValueError("L'indice de référence doit désigner une boîte de la liste.")
    else:
        reference_index = int(reference_index)

    reference = rectangles[reference_index]
    scale_details = compute_scale_details(reference, reference_width_cm, reference_height_cm)
    if calibrated_scale is None:
        pixels_per_cm = scale_details["pixels_per_cm"]
    else:
        _check_positive(calibrated_scale, "calibrated_scale")
        pixels_per_cm = float(calibrated_scale)
    if not math.isclose(pixels_per_cm, scale_details["pixels_per_cm"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("L'échelle transmise ne correspond pas aux dimensions de la référence.")

    warnings = list(scale_details["warnings"])

    if min_size_cm is not None:
        _check_positive(min_size_cm, "min_size_cm")

    objects = []
    ignored = 0
    for position, rectangle in enumerate(rectangles):
        measured = measure_object(rectangle, pixels_per_cm)
        is_reference = position == reference_index

        width_cm = rectangle_size_px(rectangle)[1] / pixels_per_cm
        if not is_reference and min_size_cm is not None and width_cm < min_size_cm:
            ignored += 1
            continue

        index = len(objects)
        if is_reference:
            new_reference_index = index
        measured["index"] = index
        measured["is_reference"] = is_reference
        objects.append(measured)

        if rectangle_size_px(rectangle)[1] < MIN_RELIABLE_SIZE_PX:
            warnings.append(f"Objet {index} très petit sur l'image : mesure peu fiable.")

    if ignored:
        warnings.append(f"{ignored} objet(s) plus petit(s) que {min_size_cm} cm ignoré(s) (bruit).")
    if len(objects) == 1:
        warnings.append("Seul l'objet de référence a été conservé : aucun objet à mesurer.")
    reference_index = new_reference_index

    return {
        "pixels_per_cm": round(pixels_per_cm, 4),
        "scale_details": {
            "px_per_length_cm": round(scale_details["px_per_length_cm"], 4),
            "px_per_width_cm": round(scale_details["px_per_width_cm"], 4),
            "anisotropy_ratio": round(scale_details["anisotropy_ratio"], 4),
        },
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
    """Écrit les mesures en CSV et crée le dossier parent au besoin."""
    if not isinstance(result, Mapping) or not isinstance(result.get("objects"), list):
        raise ValueError("result doit contenir une liste 'objects'.")
    if any(not isinstance(obj, Mapping) for obj in result["objects"]):
        raise ValueError("Chaque mesure doit être un dictionnaire.")
    try:
        output_path = Path(path)
    except (TypeError, ValueError) as error:
        raise ValueError("path doit désigner un fichier CSV valide.") from error

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(result["objects"])
    except OSError as error:
        raise OSError(f"Impossible d'écrire le fichier CSV '{output_path}': {error}") from error


def draw_measurements(image, result):
    """Draw rectangles and labels on a copy of the input image.

    Objects may omit ``is_reference`` and ``is_round``; these default to false.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image doit être un tableau NumPy non vide.")
    if image.dtype != np.uint8:
        raise TypeError("image doit utiliser le type uint8.")
    if image.ndim == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        output = image.copy()
    elif image.ndim == 3 and image.shape[2] == 4:
        output = image.copy()
    else:
        raise ValueError("image doit être en niveaux de gris, BGR ou BGRA.")
    if not isinstance(result, Mapping) or not isinstance(result.get("objects"), list):
        raise ValueError("result doit contenir une liste 'objects'.")

    color_channels = output.shape[2]
    blue = (255, 0, 0, 255) if color_channels == 4 else (255, 0, 0)
    green = (0, 255, 0, 255) if color_channels == 4 else (0, 255, 0)

    for obj in result["objects"]:
        if not isinstance(obj, Mapping):
            raise ValueError("Chaque mesure doit être un dictionnaire.")
        if "rectangle" not in obj:
            raise ValueError("Chaque mesure doit contenir un rectangle.")
        _check_rectangle(obj["rectangle"])
        if "length_cm" not in obj or "width_cm" not in obj:
            raise ValueError("Chaque mesure doit contenir length_cm et width_cm.")
        lengths = (obj["length_cm"], obj["width_cm"])
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in lengths):
            raise TypeError("length_cm et width_cm doivent être numériques.")
        try:
            finite_lengths = all(math.isfinite(float(value)) for value in lengths)
        except OverflowError:
            finite_lengths = False
        if not finite_lengths or any(value < 0 for value in lengths):
            raise ValueError("length_cm et width_cm doivent être finis et positifs ou nuls.")

        is_reference = obj.get("is_reference", False)
        is_round_object = obj.get("is_round", False)
        if not isinstance(is_reference, bool) or not isinstance(is_round_object, bool):
            raise TypeError("is_reference et is_round doivent être booléens.")
        color = blue if is_reference else green
        box = cv2.boxPoints(obj["rectangle"]).astype(np.int32)
        cv2.drawContours(output, [box], -1, color, 2)

        diameter = obj.get("diameter_cm")
        if is_round_object and diameter is not None:
            if isinstance(diameter, bool) or not isinstance(diameter, Real):
                raise TypeError("diameter_cm doit être numérique.")
            try:
                finite_diameter = math.isfinite(float(diameter))
            except OverflowError:
                finite_diameter = False
            if not finite_diameter or diameter < 0:
                raise ValueError("diameter_cm doit être fini et positif ou nul.")
            label = f"D = {diameter:.1f} cm"
        else:
            label = f"{obj['length_cm']:.1f} x {obj['width_cm']:.1f} cm"
        if is_reference:
            label = "REF " + label
        x = int(box[:, 0].min())
        y = max(int(box[:, 1].min()) - 8, 12)
        cv2.putText(output, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return output


#  [Tache 5] Tests et corrections — 1 h
# Cette tâche se réalise dans test_measure.py en lançant :
# python -m pytest -q
