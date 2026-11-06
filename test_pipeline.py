
import cv2
import numpy as np
from pathlib import Path

# Importer le pipeline du membre 1
from preprocess import preprocess

# Dossier principal du projet
BASE_DIR = Path(__file__).resolve().parent

# Images originales
DOSSIER_IMAGES = BASE_DIR / "images_test"

# Dossier des résultats du pipeline
DOSSIER_RESULTATS = BASE_DIR / "results" / "pipeline"

DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)

# Liste des images de test
images = [
    "objet_simple.jpg",
    "objets_multiples.jpg",
    "fond complexe.jpg",
    "objet reference.jpg"
]

compteur = 0

for nom_image in images:

    print(f"\nTest de l'image : {nom_image}")

    # 1. Charger l'image
    chemin = DOSSIER_IMAGES / nom_image
    image = cv2.imread(str(chemin))

    if image is None:
        print("ERREUR : image introuvable")
        continue

    # 2. Exécuter le pipeline complet
    resultat = preprocess(image)

    # 3. Vérifier le résultat
    if resultat is None:
        print("ERREUR : aucun résultat")
        continue

    if resultat.ndim != 2:
        print("ERREUR : le résultat doit être en niveaux de gris")
        continue

    if resultat.shape != image.shape[:2]:
        print("ERREUR : dimensions incorrectes")
        continue

    if resultat.dtype != np.uint8:
        print("ERREUR : type de données incorrect")
        continue

    valeurs = np.unique(resultat)

    if not np.all(np.isin(valeurs, [0, 255])):
        print("ERREUR : le résultat n'est pas binaire")
        continue

    # 4. Compter les pixels des bords
    pixels_blancs = cv2.countNonZero(resultat)

    print("Dimensions :", resultat.shape)
    print("Pixels blancs :", pixels_blancs)

    if pixels_blancs == 0:
        print("ATTENTION : aucun bord détecté")

    # 5. Sauvegarder l'image finale
    nom = Path(nom_image).stem
    sortie = DOSSIER_RESULTATS / f"{nom}_final.png"

    if cv2.imwrite(str(sortie), resultat):
        print("Pipeline exécuté avec succès")
        print("Résultat sauvegardé :", sortie.name)
        compteur += 1
    else:
        print("ERREUR : sauvegarde impossible")

# Bilan
print("\n------------------------------")
print(f"Résultat : {compteur}/{len(images)} images traitées")
print("------------------------------")
