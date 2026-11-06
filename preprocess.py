
import cv2
from pathlib import Path

# Dossier principal du projet
BASE_DIR = Path(__file__).resolve().parent

# Dossier des images originales
DOSSIER_IMAGES = BASE_DIR / "images_test"

# Dossiers des résultats
DOSSIER_GRAY = BASE_DIR / "results" / "grayscale"
DOSSIER_BLUR = BASE_DIR / "results" / "blur"
DOSSIER_CANNY = BASE_DIR / "results" / "canny"

# Créer les dossiers automatiquement
for dossier in [DOSSIER_GRAY, DOSSIER_BLUR, DOSSIER_CANNY]:
    dossier.mkdir(parents=True, exist_ok=True)


# TÂCHE 2 : Conversion en niveaux de gris
def convert_to_grayscale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


# TÂCHE 3 : Réduction du bruit
def apply_gaussian_blur(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return blur


# TÂCHE 4 : Détection des bords avec Canny
def detect_edges(blur):
    edges = cv2.Canny(blur, 100, 200)
    return edges


# Pipeline de prétraitement
def preprocess(image):
    gray = convert_to_grayscale(image)
    blur = apply_gaussian_blur(gray)
    edges = detect_edges(blur)
    return edges


# Liste des images à traiter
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

        # 1. Charger l'image
        image = cv2.imread(str(chemin))

        if image is None:
            print(f"Erreur de chargement : {nom_image}")
            continue

        # 2. Conversion en gris
        gray = convert_to_grayscale(image)

        # 3. Gaussian Blur
        blur = apply_gaussian_blur(gray)

        # 4. Détection Canny
        edges = detect_edges(blur)

        # 5. Noms des résultats
        nom = Path(nom_image).stem

        chemin_gray = DOSSIER_GRAY / f"{nom}_gray.jpg"
        chemin_blur = DOSSIER_BLUR / f"{nom}_blur.jpg"
        chemin_canny = DOSSIER_CANNY / f"{nom}_canny.png"

        # 6. Sauvegarder les images
        ok_gray = cv2.imwrite(str(chemin_gray), gray)
        ok_blur = cv2.imwrite(str(chemin_blur), blur)
        ok_canny = cv2.imwrite(str(chemin_canny), edges)

        if ok_gray and ok_blur and ok_canny:
            print(f"Image traitée avec succès : {nom_image}")
            print(f"Canny : {chemin_canny.name}")
            print(f"Dimensions : {edges.shape}")
            print("---------------------------")
            compteur += 1
        else:
            print(f"Erreur de sauvegarde : {nom_image}")

    print(f"\nRésultat : {compteur}/{len(images)} images traitées.")
