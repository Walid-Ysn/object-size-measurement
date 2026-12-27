
import cv2
import numpy as np
from pathlib import Path

# ==========================================
# CONFIGURATION DU PROJET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DOSSIER_IMAGES = BASE_DIR / "images_test"

DOSSIER_GRAY = BASE_DIR / "results" / "grayscale"
DOSSIER_BLUR = BASE_DIR / "results" / "blur"
DOSSIER_CANNY = BASE_DIR / "results" / "canny"
DOSSIER_CLEAN = BASE_DIR / "results" / "clean_edges"

# ==========================================
# TACHE 2 : CONVERSION GRAYSCALE
# ==========================================

def convert_to_grayscale(image):

    if image is None:
        raise ValueError("Image invalide")

    if not isinstance(image, np.ndarray):
        raise ValueError("Format d'image non pris en charge")

    if image.size == 0:
        raise ValueError("Image invalide : ses dimensions doivent être non nulles.")

    if image.dtype != np.uint8:
        raise ValueError("L'image doit utiliser le type uint8.")

    if image.ndim == 2:
        return image.copy()

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(
            image, cv2.COLOR_BGRA2GRAY
        )

    raise ValueError("Format d'image non pris en charge")


# ==========================================
# TACHE 3 : REDUCTION DU BRUIT
# ==========================================

def apply_gaussian_blur(gray):

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    return blur


def apply_bilateral_filter(gray):
    """Réduit le bruit de texture sans effacer les bords des objets."""
    return cv2.bilateralFilter(gray, 7, 45, 45)


# ==========================================
# TACHE 4 : CANNY FIXE ET ADAPTATIF
# ==========================================

def detect_edges(blur):
    """Fusionne Canny fixe et adaptatif pour garder les contours peu contrastés."""
    if not isinstance(blur, np.ndarray) or blur.dtype != np.uint8 or blur.ndim != 2 or blur.size == 0:
        raise ValueError("blur doit être une image 2D non vide de type uint8.")

    fixed = cv2.Canny(blur, 40, 120)
    median = float(np.median(blur))
    lower = int(np.clip(0.66 * median, 25, 80))
    upper = int(np.clip(1.33 * median, max(lower + 25, 70), 220))
    adaptive = cv2.Canny(blur, lower, upper)
    return cv2.bitwise_or(fixed, adaptive)


# ==========================================
# TACHE 5 : FERMETURE MORPHOLOGIQUE
# ==========================================

def close_edges(edges):

    # Le noyau 3x3 ferme les petits trous sans relier deux objets voisins.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    # Dilatation puis erosion
    cleaned = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return cleaned


# ==========================================
# TACHE 6 : PIPELINE COMPLET
# ==========================================

def preprocess_steps(image):

    # Etape 1 : Grayscale
    gray = convert_to_grayscale(image)

    # Etape 2 : filtre bilatéral
    # Le fond texturé et les reflets sont lissés sans étaler les contours utiles.
    blur = apply_bilateral_filter(gray)

    # Etape 3 : Canny
    edges = detect_edges(blur)

    # Etape 4 : Nettoyage morphologique
    cleaned = close_edges(edges)

    return gray, blur, edges, cleaned


# Fonction utilisée par le membre 2
def preprocess(image):

    gray, blur, edges, cleaned = preprocess_steps(image)

    return cleaned


# ==========================================
# Images traitées par le CLI de prétraitement
# ==========================================

images = [
    "objects.jpg",
    "objects2.jpg"
]


if __name__ == "__main__":

    for dossier in [
        DOSSIER_GRAY,
        DOSSIER_BLUR,
        DOSSIER_CANNY,
        DOSSIER_CLEAN
    ]:
        dossier.mkdir(parents=True, exist_ok=True)

    compteur = 0

    for nom_image in images:

        print(f"\nTraitement : {nom_image}")

        chemin = DOSSIER_IMAGES / nom_image

        # Charger l'image originale
        image = cv2.imread(str(chemin))

        if image is None:
            print("ERREUR : image introuvable")
            continue

        # Executer toutes les etapes
        gray, blur, edges, cleaned = preprocess_steps(image)

        nom = Path(nom_image).stem

        # Chemins des fichiers de sortie
        sortie_gray = DOSSIER_GRAY / f"{nom}_gray.jpg"
        sortie_blur = DOSSIER_BLUR / f"{nom}_blur.jpg"
        sortie_canny = DOSSIER_CANNY / f"{nom}_canny.png"
        sortie_clean = DOSSIER_CLEAN / f"{nom}_clean.png"

        # Enregistrement des resultats
        sauvegardes = [
            cv2.imwrite(str(sortie_gray), gray),
            cv2.imwrite(str(sortie_blur), blur),
            cv2.imwrite(str(sortie_canny), edges),
            cv2.imwrite(str(sortie_clean), cleaned)
        ]

        if not all(sauvegardes):
            print("ERREUR : sauvegarde impossible")
            continue

        # Informations sur les bords
        pixels_canny = cv2.countNonZero(edges)
        pixels_clean = cv2.countNonZero(cleaned)


        print("Grayscale : OK")
        print("Gaussian Blur : OK")
        print("Canny : OK")
        print("Fermeture morphologique : OK")

        print(f"Pixels Canny : {pixels_canny}")
        print(f"Pixels apres nettoyage : {pixels_clean}")

        print(f"Resultat final : {sortie_clean.name}")

        compteur += 1

    print("\n================================")
    print(f"RESULTAT : {compteur}/{len(images)} images traitees")
    print("================================")
