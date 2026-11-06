
import cv2
from pathlib import Path

# Dossier principal
BASE_DIR = Path(__file__).resolve().parent

# Images originales
DOSSIER_IMAGES = BASE_DIR / "images_test"

# Dossiers des résultats
DOSSIER_GRAY = BASE_DIR / "results" / "grayscale"
DOSSIER_BLUR = BASE_DIR / "results" / "blur"

DOSSIER_GRAY.mkdir(parents=True, exist_ok=True)
DOSSIER_BLUR.mkdir(parents=True, exist_ok=True)


# TÂCHE 2 : Conversion en niveaux de gris
def convert_to_grayscale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


# TÂCHE 3 : Réduction du bruit avec Gaussian Blur
def apply_gaussian_blur(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return blur


# Les quatre images de test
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

        # 1. Charger l'image originale
        image = cv2.imread(str(chemin))

        if image is None:
            print(f"Erreur de chargement : {nom_image}")
            continue

        # 2. Conversion en niveaux de gris
        gray = convert_to_grayscale(image)

        # 3. Réduction du bruit
        blur = apply_gaussian_blur(gray)

        # 4. Noms des fichiers de sortie
        nom = Path(nom_image).stem
        chemin_gray = DOSSIER_GRAY / f"{nom}_gray.jpg"
        chemin_blur = DOSSIER_BLUR / f"{nom}_blur.jpg"

        # 5. Sauvegarder les résultats
        ok_gray = cv2.imwrite(str(chemin_gray), gray)
        ok_blur = cv2.imwrite(str(chemin_blur), blur)

        if ok_gray and ok_blur:
            print(f"Image traitée avec succès : {nom_image}")
            print(f"Niveaux de gris : {chemin_gray.name}")
            print(f"Gaussian Blur : {chemin_blur.name}")
            print("----------------------------")
            compteur += 1
        else:
            print(f"Erreur de sauvegarde : {nom_image}")

    print(f"\nRésultat : {compteur}/{len(images)} images traitées.")
