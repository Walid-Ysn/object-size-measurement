"""Test du pipeline complet sur les vraies images :
preprocess (Membre 1) -> detect_objects (Membre 2) -> measure_objects (Membre 3).

Lancer avec : python test_pipeline_mesure.py
L'objet de référence doit être l'objet le plus à gauche de chaque photo.
"""

import cv2
from pathlib import Path

from preprocess import preprocess
from detect import detect_objects
from measure import measure_objects, draw_measurements, save_results_csv

BASE_DIR = Path(__file__).resolve().parent

DOSSIER_IMAGES = BASE_DIR / "images_test"
DOSSIER_MESURES = BASE_DIR / "results" / "mesures"

DOSSIER_MESURES.mkdir(parents=True, exist_ok=True)

# Pour chaque image : taille réelle de l'objet de référence (le plus à gauche), en cm.
# (largeur_cm, hauteur_cm) : hauteur_cm = None si la référence est ronde ou carrée.
REFERENCES = {
    "objects.jpg": (2.426, None),   # pièce américaine de 25 cents : 24,26 mm
    "objects2.jpg": (2.3, None),    # pièce de 5 roupies : environ 23 mm, à vérifier avec une règle
}

# Les objets plus fins que cette taille sont considérés comme du bruit
TAILLE_MIN_CM = 0.5

# Mêmes images que dans preprocess.py (Membre 1)
images = list(REFERENCES)

# Le "if __name__" évite que pytest lance ce script en collectant les tests
if __name__ == "__main__":

    compteur = 0

    for nom_image in images:

        print(f"\nTEST : {nom_image}")

        chemin = DOSSIER_IMAGES / nom_image
        image = cv2.imread(str(chemin))

        if image is None:
            print("ERREUR : image introuvable")
            continue

        try:
            edges = preprocess(image)
            rectangles = detect_objects(edges)
            print("Objets détectés :", len(rectangles))

            largeur_cm, hauteur_cm = REFERENCES[nom_image]
            resultat = measure_objects(
                rectangles,
                largeur_cm,
                hauteur_cm,
                min_size_cm=TAILLE_MIN_CM
            )

            print(f"Facteur : {resultat['pixels_per_cm']:.2f} pixels/cm")

            for objet in resultat["objects"]:
                nom = " (référence)" if objet["is_reference"] else ""
                print(
                    f"  Objet {objet['index']}{nom} : "
                    f"{objet['length_cm']} x {objet['width_cm']} cm "
                    f"({objet['length_mm']} x {objet['width_mm']} mm) "
                    f"± {objet['error_cm']} cm"
                )
                if objet["is_round"]:
                    print(f"    Diamètre : {objet['diameter_cm']} cm")

            for avertissement in resultat["warnings"]:
                print("  ATTENTION :", avertissement)

            nom = Path(nom_image).stem

            save_results_csv(resultat, str(DOSSIER_MESURES / f"{nom}_mesures.csv"))

            sortie = DOSSIER_MESURES / f"{nom}_mesures.png"

            if not cv2.imwrite(str(sortie), draw_measurements(image, resultat)):
                raise RuntimeError("Sauvegarde impossible")

            print("Image annotée créée :", sortie.name)

            compteur += 1

        except (ValueError, TypeError, cv2.error, RuntimeError) as e:
            print("ERREUR pendant le test :", str(e))

    print("\n------------------------------")
    print(f"Résultat : {compteur}/{len(images)} tests réussis")
    print("------------------------------")
