
import cv2
from pathlib import Path

# Dossier principal du projet
BASE_DIR = Path(__file__).resolve().parent

# Dossier des images originales
DOSSIER_IMAGES = BASE_DIR / "images_test"

# Dossier des résultats
DOSSIER_RESULTATS = BASE_DIR / "results" / "grayscale"

# Créer automatiquement le dossier des résultats
DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)


# Fonction de conversion en niveaux de gris
def convert_to_grayscale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


# Liste des images à traiter
images = [
    "objet_simple.jpg",
    "objets_multiples.jpg",
    "fond complexe.jpg",
    "objet reference.jpg"
]


# Traitement de chaque image
if __name__ == "__main__":

    compteur = 0

    for nom_image in images:

        chemin = DOSSIER_IMAGES / nom_image

        # Lire l'image originale
        image = cv2.imread(str(chemin))

        if image is None:
            print(f"Erreur de chargement : {nom_image}")
            continue

        # Conversion en niveaux de gris
        gray = convert_to_grayscale(image)

        # Nom du fichier résultat
        nom_resultat = Path(nom_image).stem + "_gray.jpg"

        # Chemin de sauvegarde
        sortie = DOSSIER_RESULTATS / nom_resultat

        # Sauvegarder l'image convertie
        if cv2.imwrite(str(sortie), gray):
            print(f"Conversion réussie : {nom_image}")
            print(f"Image sauvegardée : {nom_resultat}")
            print(f"Dimensions : {gray.shape}")
            print("---------------------------")
            compteur += 1
        else:
            print(f"Erreur de sauvegarde : {nom_resultat}")

    print(f"\nRésultat : {compteur}/{len(images)} images converties.")
