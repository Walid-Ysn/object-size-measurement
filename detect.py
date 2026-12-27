"""Détection d'objets à partir d'une image de contours."""

import math
from numbers import Real

import cv2
import numpy as np


def _validate_reference_roi(reference_roi):
    """Valide une ROI COCO sous la forme ``(x, y, largeur, hauteur)``."""
    if not isinstance(reference_roi, (list, tuple)) or len(reference_roi) != 4:
        raise TypeError("reference_roi doit être une séquence (x, y, largeur, hauteur).")
    values = tuple(float(value) for value in reference_roi)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("reference_roi doit contenir des valeurs finies.")
    x, y, width, height = values
    if width <= 0 or height <= 0:
        raise ValueError("La largeur et la hauteur de reference_roi doivent être positives.")
    return values


def rectangle_to_bbox(rectangle):
    """Convertit un ``minAreaRect`` en boîte axis-aligned ``(x1, y1, x2, y2)``."""
    if not isinstance(rectangle, (list, tuple)) or len(rectangle) != 3:
        raise ValueError("Un rectangle doit suivre le format OpenCV de minAreaRect.")
    try:
        points = cv2.boxPoints(rectangle)
    except (TypeError, ValueError, cv2.error) as error:
        raise ValueError("Rectangle OpenCV invalide.") from error
    x_values = points[:, 0]
    y_values = points[:, 1]
    return float(x_values.min()), float(y_values.min()), float(x_values.max()), float(y_values.max())


def bbox_iou(box_a, box_b):
    """Calcule l'IoU entre deux boîtes ``(x1, y1, x2, y2)``."""
    if len(box_a) != 4 or len(box_b) != 4:
        raise ValueError("Une boîte doit contenir quatre coordonnées.")
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def select_reference_candidate(rectangles, reference_roi=None, *, min_iou=0.20, min_margin=0.05):
    """Propose une référence à partir d'une ROI, sans deviner en silence.

    Une référence sans ROI explicite est une information manquante, pas un
    objet que l'on peut choisir par sa position dans l'image. L'ancien repli
    « objet le plus à gauche » est donc conservé uniquement dans l'API
    historique où l'appelant fournissait lui-même un indice.
    """
    if not isinstance(rectangles, (list, tuple)):
        raise TypeError("rectangles doit être une liste ou un tuple.")
    if isinstance(min_iou, bool) or not isinstance(min_iou, Real) or not math.isfinite(float(min_iou)):
        raise ValueError("min_iou doit être un nombre fini.")
    if isinstance(min_margin, bool) or not isinstance(min_margin, Real) or not math.isfinite(float(min_margin)):
        raise ValueError("min_margin doit être un nombre fini.")
    if not 0 <= float(min_iou) <= 1 or not 0 <= float(min_margin) <= 1:
        raise ValueError("min_iou et min_margin doivent être compris entre 0 et 1.")

    if not rectangles:
        return {
            "index": None,
            "confidence": 0.0,
            "method": "none",
            "fallback": False,
            "reason": "Aucun rectangle détecté.",
            "scores": [],
        }

    if reference_roi is None:
        return {
            "index": None,
            "confidence": 0.0,
            "method": "explicit_required",
            "fallback": False,
            "reason": "Sélection explicite de la boîte de référence requise.",
            "scores": [],
        }

    roi = _validate_reference_roi(reference_roi)
    x, y, width, height = roi
    roi_box = (x, y, x + width, y + height)
    scores = [bbox_iou(rectangle_to_bbox(rectangle), roi_box) for rectangle in rectangles]
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    best_index, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    low_overlap = best_score < float(min_iou)
    ambiguous = len(ranked) > 1 and (best_score - second_score) < float(min_margin)
    if low_overlap or ambiguous:
        reason = "ROI peu fiable : sélection de la référence bloquée."
        if ambiguous and not low_overlap:
            reason = "Plusieurs rectangles correspondent à la ROI : sélection bloquée."
        return {
            "index": None,
            "confidence": round(float(best_score), 4),
            "method": "roi_rejected",
            "fallback": False,
            "reason": reason,
            "scores": [round(float(score), 4) for score in scores],
        }

    return {
        "index": int(best_index),
        "confidence": round(float(best_score), 4),
        "method": "roi_iou",
        "fallback": False,
        "reason": "ROI sélectionnée par IoU avec un rectangle détecté.",
        "scores": [round(float(score), 4) for score in scores],
    }


def rank_reference_candidates(rectangles, reference_width_cm, reference_height_cm=None):
    """Classe les boîtes par compatibilité d'aspect, sans choisir la référence.

    Le score est un indice géométrique de tri, pas une probabilité. L'utilisateur
    doit toujours confirmer la boîte avant le calcul de l'échelle.
    """
    if not isinstance(rectangles, (list, tuple)):
        raise TypeError("rectangles doit être une liste ou un tuple.")
    width = float(reference_width_cm)
    height = None if reference_height_cm is None else float(reference_height_cm)
    if not math.isfinite(width) or width <= 0:
        raise ValueError("La largeur réelle de référence doit être positive.")
    if height is not None and (not math.isfinite(height) or height <= 0):
        raise ValueError("La hauteur réelle de référence doit être positive.")
    expected = 1.0 if height is None else max(width, height) / min(width, height)
    ranked = []
    for index, rectangle in enumerate(rectangles):
        rectangle_to_bbox(rectangle)  # valide le format du rectangle OpenCV
        _, (side_a, side_b), _ = rectangle
        observed = max(float(side_a), float(side_b)) / min(float(side_a), float(side_b))
        error = abs(observed / expected - 1.0)
        ranked.append({
            "index": index,
            "observed_aspect": round(observed, 4),
            "expected_aspect": round(expected, 4),
            "aspect_error": round(error, 4),
            "score": round(max(0.0, 1.0 - error), 4),
            "eligible": error <= 0.20,
        })
    return sorted(ranked, key=lambda item: (-item["score"], item["index"]))


def detect_objects_with_reference_gate(
    edges,
    min_area=100,
    reference_roi=None,
    *,
    min_iou=0.20,
    min_margin=0.05,
):
    """Exécute Stage 2 avec le sélecteur ROI optionnel.

    La fonction historique ``detect_objects(edges, min_area)`` n'est pas
    modifiée. Cette variante renvoie les mêmes rectangles, plus le choix de
    référence à transmettre ensuite à ``measure_objects(reference_index=...)``.
    Sans ROI, ``reference_index`` vaut ``None`` : aucun scale ne doit être
    calculé.
    """
    rectangles = detect_objects(edges, min_area=min_area)
    selection = select_reference_candidate(
        rectangles,
        reference_roi=reference_roi,
        min_iou=min_iou,
        min_margin=min_margin,
    )
    return {
        "rectangles": rectangles,
        "reference_index": selection["index"],
        "reference_selection": selection,
    }


def _rectangle_touches_border(rectangle, image_shape, margin=2):
    """Retourne vrai si une boîte est collée au bord de l'image."""
    if image_shape is None:
        return False
    if len(image_shape) < 2:
        raise ValueError("image_shape doit contenir au moins hauteur et largeur.")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_shape doit avoir des dimensions positives.")
    x1, y1, x2, y2 = rectangle_to_bbox(rectangle)
    return (
        x1 <= margin or y1 <= margin
        or x2 >= width - 1 - margin or y2 >= height - 1 - margin
    )


def _markers_are_separated_by_a_neck(distance, markers, marker_count, *, max_neck_ratio=0.80):
    """Vrai si les deux pics principaux sont séparés par un étranglement.

    Un objet unique allongé (gélule, pièce vue de biais) a une crête de distance
    presque constante : plusieurs maxima alignés n'indiquent pas deux objets.
    Deux disques qui se touchent ont deux pics nets et une distance au bord qui
    chute entre eux. Sans cette chute, le watershed ne doit pas couper.
    """
    peaks = []
    for label in range(1, marker_count):
        ys, xs = np.where(markers == label)
        if len(xs) == 0:
            continue
        peaks.append((float(distance[ys, xs].max()), float(xs.mean()), float(ys.mean())))
    if len(peaks) < 2:
        return False

    peaks.sort(key=lambda item: (-item[0], item[1], item[2]))
    strongest = peaks[0]
    similar = [
        item for item in peaks[1:]
        if item[0] >= strongest[0] * 0.80
    ]
    if not similar:
        return False
    partner = max(
        similar,
        key=lambda item: math.hypot(item[1] - strongest[1], item[2] - strongest[2]),
    )
    span = math.hypot(partner[1] - strongest[1], partner[2] - strongest[2])
    if span < 4.0:
        return False

    samples = max(2, int(math.ceil(span)) + 1)
    neck = math.inf
    for step in range(samples):
        ratio = step / (samples - 1)
        x = strongest[1] + (partner[1] - strongest[1]) * ratio
        y = strongest[2] + (partner[2] - strongest[2]) * ratio
        value = float(distance[int(round(y)), int(round(x))])
        neck = min(neck, value)
    reference_peak = min(strongest[0], partner[0])
    return neck < reference_peak * float(max_neck_ratio)


def _split_touching_contour(contour, image_shape, min_area):
    """Sépare prudemment un contour rempli ayant plusieurs maxima de distance."""
    area = cv2.contourArea(contour)
    rectangle = cv2.minAreaRect(contour)
    _, (width, height), _ = rectangle
    short_side = min(width, height)
    aspect = max(width, height) / max(short_side, 1.0)
    perimeter = cv2.arcLength(contour, True)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
    solidity = area / hull_area if hull_area else 0.0
    # Une paire de disques donne un contour assez rond mais concave. On évite
    # les capsules, les textures et les grands objets irréguliers.
    if (
        area < float(min_area) * 4
        or short_side < 20
        or aspect < 1.35
        or aspect > 2.5
        or circularity < 0.55
        or solidity > 0.96
    ):
        return [contour], 0

    mask = np.zeros(tuple(image_shape[:2]), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    maximum = float(distance.max())
    if maximum < 8:
        return [contour], 0

    window = max(11, min(51, int(short_side * 0.35) | 1))
    local_maxima = cv2.dilate(distance, np.ones((window, window), dtype=np.uint8))
    markers_mask = np.uint8((distance >= local_maxima - 1e-6) & (distance > maximum * 0.22)) * 255
    marker_count, markers = cv2.connectedComponents(markers_mask)
    if marker_count <= 2:
        return [contour], 0

    if not _markers_are_separated_by_a_neck(distance, markers, marker_count):
        return [contour], 0

    markers += 1
    # OpenCV réserve 1 au fond et 0 aux pixels inconnus à propager.
    markers[mask == 0] = 1
    markers[(mask > 0) & (markers == 1)] = 0
    watershed_input = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.watershed(watershed_input, markers)
    parts = []
    for label in range(2, marker_count + 1):
        part_mask = np.uint8(markers == label) * 255
        part_contours, _ = cv2.findContours(part_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        parts.extend(
            part for part in part_contours
            if cv2.contourArea(part) >= float(min_area)
        )
    return (parts, 1) if len(parts) >= 2 else ([contour], 0)


def detect_objects_diagnostics(
    edges,
    min_area=100,
    *,
    border_margin=2,
    min_side_px=6,
    baseline_rectangles=None,
    source_image=None,
):
    """Détecte les rectangles et conserve les causes de rejet de Stage 2.

    Cette variante est utilisée par Membre 4. Les contours touchant le bord
    et les rectangles trop fins sont exclus avant la calibration. Les comptes
    restent séparés afin que l'interface n'affiche pas une alerte vague.
    """
    _validate_detection_input(edges, min_area)
    if baseline_rectangles is not None and not isinstance(baseline_rectangles, (list, tuple)):
        raise TypeError("baseline_rectangles doit être une liste ou un tuple.")
    if source_image is not None:
        if not isinstance(source_image, np.ndarray) or source_image.dtype != np.uint8:
            raise TypeError("source_image doit être une image NumPy uint8.")
        if source_image.shape[:2] != edges.shape or source_image.ndim not in (2, 3):
            raise ValueError("source_image doit avoir les mêmes dimensions que edges.")
        if source_image.ndim == 3 and source_image.shape[2] not in (3, 4):
            raise ValueError("source_image doit être en niveaux de gris, BGR ou BGRA.")
    if isinstance(border_margin, bool) or not isinstance(border_margin, Real):
        raise TypeError("border_margin doit être un entier positif ou nul.")
    if not math.isfinite(float(border_margin)) or border_margin < 0:
        raise ValueError("border_margin doit être un entier positif ou nul.")
    if isinstance(min_side_px, bool) or not isinstance(min_side_px, Real):
        raise TypeError("min_side_px doit être un nombre strictement positif.")
    if not math.isfinite(float(min_side_px)) or min_side_px <= 0:
        raise ValueError("min_side_px doit être un nombre strictement positif.")

    binary = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rejected_area = sum(cv2.contourArea(contour) < float(min_area) for contour in contours)
    image_shape = edges.shape
    candidates = []
    circular_geometry = []
    split_contours = 0
    for contour in contours:
        if cv2.contourArea(contour) < float(min_area):
            continue
        parts, split_count = _split_touching_contour(contour, image_shape, min_area)
        for part in parts:
            rectangle = cv2.minAreaRect(part)
            (_, _), (width, height), _ = rectangle
            long_side = max(width, height)
            short_side = min(width, height)
            aspect = long_side / max(short_side, 1e-6)
            perimeter = cv2.arcLength(part, True)
            area = cv2.contourArea(part)
            circularity = (4 * math.pi * area / (perimeter * perimeter)) if perimeter else 0.0
            # Pour une silhouette presque circulaire, les coins du minAreaRect
            # dépendent du bruit et de l'angle du contour. Le cercle englobant
            # donne un diamètre stable; l'aspect d'origine reste exposé pour
            # signaler une éventuelle projection oblique.
            if aspect <= 1.16 and circularity >= 0.68:
                if len(part) >= 5:
                    (center_x, center_y), (axis_a, axis_b), _ = cv2.fitEllipse(part)
                    diameter = math.sqrt(float(axis_a) * float(axis_b))
                    ellipse_axis_ratio = max(float(axis_a), float(axis_b)) / min(float(axis_a), float(axis_b))
                    circle_method = "fitEllipse_geometric_mean"
                else:
                    (center_x, center_y), radius = cv2.minEnclosingCircle(part)
                    diameter = 2.0 * float(radius)
                    ellipse_axis_ratio = float(aspect)
                    circle_method = "minEnclosingCircle"
                rectangle = ((float(center_x), float(center_y)), (diameter, diameter), 0.0)
                circular_geometry.append({
                    "center": [round(float(center_x), 2), round(float(center_y), 2)],
                    "diameter_px": round(diameter, 2),
                    "contour_aspect": round(float(aspect), 4),
                    "ellipse_axis_ratio": round(float(ellipse_axis_ratio), 4),
                    "method": circle_method,
                    "circularity": round(float(circularity), 4),
                })
            candidates.append(rectangle)
        split_contours += split_count
    candidates.sort(key=lambda rect: rect[0][0])
    rectangles = candidates
    accepted = []
    rejected_border = 0
    rejected_thin = 0
    rejected_shape = 0
    fragment_seeds = []
    candidate_boxes = [rectangle_to_bbox(rectangle) for rectangle in rectangles]
    candidate_areas = [float(rectangle[1][0] * rectangle[1][1]) for rectangle in rectangles]
    for index, rectangle in enumerate(rectangles):
        _, (width, height), _ = rectangle
        if min(width, height) < float(min_side_px):
            rejected_thin += 1
            continue
        long_side = max(width, height)
        short_side = min(width, height)
        aspect = long_side / max(short_side, 1e-6)
        image_height, image_width = image_shape[:2]
        text_like_limit = max(18.0, min(image_height, image_width) * 0.025)
        text_like = (
            short_side <= text_like_limit
            and aspect >= 2.4
            and long_side <= 0.14 * math.hypot(image_width, image_height)
        )
        x1, y1, x2, y2 = candidate_boxes[index]
        enclosed_detail = False
        if aspect >= 2.8 and short_side <= text_like_limit:
            for parent_index, (px1, py1, px2, py2) in enumerate(candidate_boxes):
                if parent_index == index or candidate_areas[parent_index] < candidate_areas[index] * 3:
                    continue
                if px1 <= x1 + 3 and py1 <= y1 + 3 and px2 >= x2 - 3 and py2 >= y2 - 3:
                    enclosed_detail = True
                    break
        if text_like or enclosed_detail:
            rejected_shape += 1
            if text_like and not enclosed_detail:
                fragment_seeds.append((index, rectangle))
            continue
        if _rectangle_touches_border(rectangle, image_shape, margin=border_margin):
            rejected_border += 1
            continue
        accepted.append(rectangle)
    accepted_circular_geometry = []
    for index, rectangle in enumerate(accepted):
        center = rectangle[0]
        for geometry in circular_geometry:
            if math.dist(center, geometry["center"]) < 1.0:
                accepted_circular_geometry.append({**geometry, "index": index})
    partial_border_candidates = []
    if source_image is not None and fragment_seeds:
        if source_image.ndim == 2:
            source_gray = source_image
        elif source_image.shape[2] == 4:
            source_gray = cv2.cvtColor(source_image, cv2.COLOR_BGRA2GRAY)
        else:
            source_gray = cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
        local_background = cv2.GaussianBlur(source_gray, (0, 0), 15)
        darkness_residual = source_gray.astype(np.int16) - local_background.astype(np.int16)
        dark_regions = np.uint8(darkness_residual < -7) * 255
        bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dark_regions = cv2.morphologyEx(dark_regions, cv2.MORPH_CLOSE, bridge_kernel)
        dark_contours, _ = cv2.findContours(dark_regions, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for seed_index, seed_rectangle in fragment_seeds:
            seed_x, seed_y = seed_rectangle[0]
            seed_area = max(1.0, float(seed_rectangle[1][0] * seed_rectangle[1][1]))
            proposals = []
            for contour in dark_contours:
                x, y, width, height = cv2.boundingRect(contour)
                area = float(cv2.contourArea(contour))
                aspect = max(width, height) / max(1, min(width, height))
                if (
                    x - 2 <= seed_x <= x + width + 2
                    and y - 2 <= seed_y <= y + height + 2
                    and area >= seed_area * 3
                    and aspect >= 2.0
                ):
                    proposals.append((area, x, y, width, height))
            if not proposals:
                continue
            area, x, y, width, height = max(proposals)
            if (
                x <= border_margin
                or y <= border_margin
                or x + width >= edges.shape[1] - 1 - border_margin
                or y + height >= edges.shape[0] - 1 - border_margin
            ):
                partial_border_candidates.append({
                    "seed_index": seed_index,
                    "bbox": [int(x), int(y), int(x + width), int(y + height)],
                    "area_px": round(area, 1),
                    "reason": "L'objet sombre probable touche le bord de l'image; sa dimension complète est indéterminée.",
                })
    return {
        "rectangles": accepted,
        "diagnostics": {
            "raw_count": len(rectangles),
            "contour_count": len(contours),
            "rejected_area": int(rejected_area),
            "split_contours": int(split_contours),
            "accepted_count": len(accepted),
            "rejected_border": rejected_border,
            "rejected_thin": rejected_thin,
            "circular_measurements": accepted_circular_geometry,
            "rejected_shape": rejected_shape,
            "baseline_candidate_count": None if baseline_rectangles is None else len(baseline_rectangles),
            "partial_border_candidates": partial_border_candidates,
            "min_area_px": float(min_area),
            "border_margin_px": int(border_margin),
            "min_side_px": float(min_side_px),
        },
    }


def validate_reference_box(
    rectangle,
    image_shape,
    *,
    min_area=100,
    border_margin=2,
    reference_width_cm=None,
    reference_height_cm=None,
    aspect_tolerance=0.20,
):
    """Valide une boîte choisie par l'utilisateur avant ``compute_scale``."""
    if cv2.contourArea(cv2.boxPoints(rectangle).astype(np.float32)) < float(min_area):
        return False, "La boîte de référence est sous le seuil de surface."
    if _rectangle_touches_border(rectangle, image_shape, margin=border_margin):
        return False, "La boîte de référence touche le bord de l'image."
    _, (width, height), _ = rectangle
    if min(width, height) < 6:
        return False, "La boîte de référence est trop fine pour une calibration fiable."
    observed_aspect = max(width, height) / min(width, height)
    if reference_height_cm is None:
        if observed_aspect > 1.15:
            return False, "Une référence rectangulaire nécessite sa hauteur réelle en cm."
    else:
        if reference_width_cm is None:
            raise ValueError("reference_width_cm est nécessaire pour contrôler l'aspect.")
        if isinstance(reference_height_cm, bool) or float(reference_height_cm) <= 0:
            return False, "La hauteur réelle de la référence doit être positive."
        expected_aspect = max(float(reference_width_cm), float(reference_height_cm)) / min(
            float(reference_width_cm), float(reference_height_cm)
        )
        aspect_error = abs(observed_aspect / expected_aspect - 1.0)
        if aspect_error > float(aspect_tolerance):
            return False, (
                "L'aspect de la boîte de référence ne correspond pas aux dimensions saisies "
                f"({observed_aspect:.2f} observé contre {expected_aspect:.2f} attendu)."
            )
    return True, "Boîte de référence valide."


def _validate_detection_input(edges, min_area):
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


def detect_objects(edges, min_area=100):
    """Renvoie les contours externes sous forme de boîtes orientées.

    Le contrat historique reste une liste de ``minAreaRect`` triés de gauche
    à droite. Les garde-fous supplémentaires de l'interface sont exposés par
    ``detect_objects_diagnostics``.
    """
    _validate_detection_input(edges, min_area)
    binary = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    foreground_pixels = cv2.countNonZero(binary)
    if foreground_pixels == 0 or foreground_pixels == binary.size:
        return []

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rectangles = [
        cv2.minAreaRect(contour)
        for contour in contours
        if cv2.contourArea(contour) >= float(min_area)
    ]
    rectangles.sort(key=lambda rectangle: rectangle[0][0])
    return rectangles
