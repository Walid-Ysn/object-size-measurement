
import cv2
import numpy as np
from pathlib import Path

# Dossier principal
BASE_DIR = Path(__file__).resolve().parent

# Images originales
DOSSIER_IMAGES = BASE_DIR / "images_test"

# Dossiers des résultats
DOSSIER_GRAY = BASE_DIR / "results" / "grayscale"
DOSSIER_BLUR = BASE_DIR / "results" / "blur"
DOSSIER_CANNY = BASE_DIR / "results" / "canny"
DOSSIER_CLEAN = BASE_DIR / "results" / "clean_edges"

for dossier in [
    DOSSIER_GRAY,
    DOSSIER_BLUR,
    DOSSIER_CANNY,
    DOSSIER_CLEAN
]:
    dossier.mkdir(parents=True, exist_ok=True)


# TACHE 2 : Niveaux de gris
def convert_to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# TACHE 3 : Gaussian Blur
def apply_gaussian_blur(gray):
    return cv2.GaussianBlur(gray, (5, 5), 0)


# TACHE 4 : Detection Canny
def detect_edges(blur):
    return cv2.Canny(blur, 100, 200)


# TACHE 5 : Fermeture morphologique
def close_edges(edges):

    # Noyau de taille 3x3
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (3, 3)
    )

    # Dilatation suivie d'une erosion
    cleaned = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return cleaned


# Fonction finale de pretraitement
def preprocess(image):
    gray = convert_to_grayscale(image)
    blur = apply_gaussian_blur(gray)
    edges = detect_edges(blur)
    cleaned = close_edges(edges)

    return cleaned


# Liste des images
images = [
    "objet_simple.jpg",
    "objets_multiples.jpg",
    "fond complexe.jpg",
    "objet reference.jpg"
]


if __name__ == "__main__":

    compteur = 0

    for nom_image in images:

        chemin = DOSSIER_IMAGES / nom_image

        image = cv2.imread(str(chemin))

        if image is None:
            print(f"Erreur : {nom_image}")
            continue

        # Etape 1 : Niveaux de gris
        gray = convert_to_grayscale(image)

        # Etape 2 : Gaussian Blur
        blur = apply_gaussian_blur(gray)

        # Etape 3 : Canny
        edges = detect_edges(blur)

        # Etape 4 : Fermeture morphologique
        cleaned = close_edges(edges)

        # Nom de l'image
        nom = Path(nom_image).stem

        # Sauvegarde des resultats
        resultats = [
            (DOSSIER_GRAY / f"{nom}_gray.jpg", gray),
            (DOSSIER_BLUR / f"{nom}_blur.jpg", blur),
            (DOSSIER_CANNY / f"{nom}_canny.png", edges),
            (DOSSIER_CLEAN / f"{nom}_clean.png", cleaned)
        ]

        sauvegardes_ok = all(
            cv2.imwrite(str(fichier), resultat)
            for fichier, resultat in resultats
        )

        if sauvegardes_ok:
            print(f"Image traitee : {nom_image}")
            print(f"Fermeture reussie : {nom}_clean.png")

            # Comparer Canny et fermeture
            difference = cv2.absdiff(edges, cleaned)
            pixels_changes = np.count_nonzero(difference)

            print(f"Pixels modifies : {pixels_changes}")
            print("--------------------------")

            compteur += 1
        else:
            print(f"Erreur de sauvegarde : {nom_image}")

    print(
        f"\nResultat : {compteur}/{len(images)} images traitees."
    )
