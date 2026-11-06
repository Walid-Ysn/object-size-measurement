
import cv2
from pathlib import Path

# Dossier contenant les images
dossier = Path(__file__).resolve().parent / "images_test"

# Liste des 4 images
images = [
    "objet_simple.jpg",
    "objets_multiples.jpg",
    "fond complexe.jpg",
    "objet reference.jpg"
]

# Compteur des images chargées
compteur = 0

for nom_image in images:

    chemin = dossier / nom_image

    # Charger l'image
    image = cv2.imread(str(chemin))

    if image is not None:
        print(f"Image chargée avec succès : {nom_image}")

        hauteur, largeur, canaux = image.shape

        print(f"Dimensions : {largeur} x {hauteur}")
        print(f"Canaux : {canaux}")
        print("---------------------------")

        compteur += 1

    else:
        print(f"Erreur : impossible de charger {nom_image}")
        print(f"Chemin vérifié : {chemin}")

# Résultat final
print(f"\nRésultat : {compteur}/{len(images)} images chargées avec succès.")
