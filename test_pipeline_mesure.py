"""End-to-end CLI and test for preprocessing, detection, and measurement."""

import argparse
from pathlib import Path

import cv2

from detect import detect_objects
from measure import draw_measurements, measure_objects, save_results_csv
from preprocess import preprocess

BASE_DIR = Path(__file__).resolve().parent
DOSSIER_IMAGES = BASE_DIR / "images_test"
DOSSIER_MESURES = BASE_DIR / "results" / "mesures"

# Known physical dimensions of the selected reference object, in centimeters.
REFERENCES = {
    "objects.jpg": (2.426, None),
    "objects2.jpg": (2.3, None),
}
TAILLE_MIN_CM = 0.5


def run_pipeline(output_dir):
    """Exécute le flux de mesure et enregistre les résultats dans ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    succeeded = 0

    for image_name, (reference_width_cm, reference_height_cm) in REFERENCES.items():
        print(f"\nTEST : {image_name}")
        image_path = DOSSIER_IMAGES / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"ERREUR : image introuvable ({image_path})")
            continue

        try:
            edges = preprocess(image)
            rectangles = detect_objects(edges)
            print("Objets détectés :", len(rectangles))

            result = measure_objects(
                rectangles,
                reference_width_cm,
                reference_height_cm,
                min_size_cm=TAILLE_MIN_CM,
                reference_index=0,
            )
            print(f"Facteur : {result['pixels_per_cm']:.2f} pixels/cm")

            for obj in result["objects"]:
                reference_label = " (référence)" if obj["is_reference"] else ""
                print(
                    f"  Objet {obj['index']}{reference_label} : "
                    f"{obj['length_cm']} x {obj['width_cm']} cm "
                    f"({obj['length_mm']} x {obj['width_mm']} mm) "
                    f"± {obj['error_cm']} cm"
                )
                if obj["is_round"]:
                    print(f"    Diamètre : {obj['diameter_cm']} cm")

            for warning in result["warnings"]:
                print("  ATTENTION :", warning)

            stem = Path(image_name).stem
            csv_path = output_dir / f"{stem}_mesures.csv"
            image_output = output_dir / f"{stem}_mesures.png"
            save_results_csv(result, str(csv_path))
            if not cv2.imwrite(str(image_output), draw_measurements(image, result)):
                raise RuntimeError(f"Sauvegarde impossible : {image_output}")

            print("Image annotée créée :", image_output.name)
            succeeded += 1
        except (ValueError, TypeError, cv2.error, RuntimeError) as error:
            print(f"ERREUR pendant le traitement ({image_name}) : {error}")

    print(f"\nRésultat : {succeeded}/{len(REFERENCES)} images traitées.")
    return succeeded


def test_pipeline_measures_sample_images(tmp_path):
    assert run_pipeline(tmp_path) == len(REFERENCES)
    assert len(list(tmp_path.glob("*_mesures.csv"))) == len(REFERENCES)
    assert len(list(tmp_path.glob("*_mesures.png"))) == len(REFERENCES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DOSSIER_MESURES,
        help="Dossier de sortie (défaut : results/mesures).",
    )
    args = parser.parse_args()
    if run_pipeline(args.output_dir) != len(REFERENCES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
