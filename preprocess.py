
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


# ==========================================
# TACHE 4 : DETECTION CANNY CORRIGEE (seuils 50 / 150)
# ==========================================

def detect_edges(blur):

    # Seuils 50 / 150 (avant : 30 / 90).
    # Avec 30 / 90, les veines du bois du fond étaient détectées comme des bords
    # et se collaient aux objets (faux objets, comprimé marron mal mesuré).
    edges = cv2.Canny(
        blur,
        50,
        150
    )

    return edges


# ==========================================
# TACHE 5 : FERMETURE MORPHOLOGIQUE
# ==========================================

def close_edges(edges):

    # Noyau rectangulaire 5x5 (avant : 3x3).
    # Avec des seuils Canny plus hauts, les bords des objets ont quelques trous :
    # un noyau plus grand les referme pour garder des contours complets.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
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

    # Etape 2 : Gaussian Blur
    blur = apply_gaussian_blur(gray)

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
