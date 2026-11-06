
import cv2
import numpy as np
from pathlib import Path

from preprocess import (
    preprocess,
    convert_to_grayscale,
    apply_gaussian_blur,
    detect_edges
)

BASE_DIR = Path(__file__).resolve().parent

DOSSIER_IMAGES = BASE_DIR / "images_test"
DOSSIER_TESTS = BASE_DIR / "results" / "tests"

DOSSIER_TESTS.mkdir(parents=True, exist_ok=True)

images = [
    "objet_simple.jpg",
    "objets_multiples.jpg",
    "fond complexe.jpg",
    "objet reference.jpg"
]


# Préparer une image pour la comparaison
def preparer_apercu(image, titre):

    if image.ndim == 2:
        image = cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR
        )

    hauteur, largeur = image.shape[:2]
    nouvelle_largeur = 400
    nouvelle_hauteur = int(
        hauteur * nouvelle_largeur / largeur
    )

    apercu = cv2.resize(
        image,
        (nouvelle_largeur, nouvelle_hauteur)
    )

    cv2.putText(
        apercu,
        titre,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    return apercu


compteur = 0

for nom_image in images:

    print(f"\nTEST : {nom_image}")

    chemin = DOSSIER_IMAGES / nom_image
    image = cv2.imread(str(chemin))

    if image is None:
        print("ERREUR : image introuvable")
        continue

    try:
        # Pipeline final
        cleaned = preprocess(image)

        # Vérifications techniques
        assert cleaned is not None
        assert cleaned.ndim == 2
        assert cleaned.dtype == np.uint8
        assert cleaned.shape == image.shape[:2]
        assert np.all(
            np.isin(np.unique(cleaned), [0, 255])
        )

        # Vérifier les bords détectés
        pixels_blancs = cv2.countNonZero(cleaned)
        print("Pixels blancs :", pixels_blancs)

        if pixels_blancs == 0:
            print("ATTENTION : aucun bord détecté")

        # Obtenir le résultat avant nettoyage
        gray = convert_to_grayscale(image)
        blur = apply_gaussian_blur(gray)
        canny = detect_edges(blur)

        # Compter les pixels modifiés
        difference = cv2.absdiff(canny, cleaned)
        pixels_modifies = cv2.countNonZero(difference)

        print("Pixels modifiés :", pixels_modifies)

        # Comparaison visuelle
        original_vue = preparer_apercu(
            image, "Original"
        )

        canny_vue = preparer_apercu(
            canny, "Canny"
        )

        cleaned_vue = preparer_apercu(
            cleaned, "Nettoyage"
        )

        comparaison = cv2.hconcat([
            original_vue,
            canny_vue,
            cleaned_vue
        ])

        nom = Path(nom_image).stem

        sortie = DOSSIER_TESTS / f"{nom}_comparaison.png"

        if not cv2.imwrite(str(sortie), comparaison):
            raise RuntimeError("Sauvegarde impossible")

        print("Test technique réussi")
        print("Comparaison créée :", sortie.name)

        compteur += 1

    except (AssertionError, cv2.error, RuntimeError) as e:
        print("ERREUR pendant le test :", str(e))

print("\n------------------------------")
print(f"Résultat : {compteur}/{len(images)} tests réussis")
print("------------------------------")
