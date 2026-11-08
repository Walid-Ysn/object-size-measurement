# Module M1 — Prétraitement des images

**Projet : Object Size Measurement — Vision par ordinateur**

**Responsable : Membre 1 | Branche GitHub : M1**

## 1. Objectif du module

Le module M1 prépare les images pour faciliter la détection des objets et la mesure de leurs dimensions.

Il reçoit une image et applique successivement :

1. Conversion en niveaux de gris (Grayscale).
2. Réduction du bruit (Gaussian Blur).
3. Détection des bords (Canny).
4. Fermeture morphologique (dilatation et érosion).

Le résultat est une image binaire des bords nettoyés, transmise au membre 2 pour la détection des objets.

## 2. Bibliothèques utilisées

| Bibliothèque | Rôle |
|---|---|
| OpenCV (`cv2`) | Traitement d'images, détection des bords, filtrage et sauvegarde |
| NumPy (`numpy`) | Manipulation et vérification des pixels dans les tests |
| Pathlib (`Path`) | Gestion des chemins des fichiers et dossiers |

**Installation :**

```powershell
python -m pip install opencv-python numpy
```

`pathlib` est déjà inclus dans Python.

## 3. Description des tâches réalisées

| Tâche | Description |
|---|---|
| Préparation des images | Création d'un dossier contenant quatre images de test |
| Grayscale | Conversion des images couleur en niveaux de gris |
| Gaussian Blur | Atténuation du bruit avec un noyau 5 × 5 |
| Canny | Détection des bords, avec des seuils initiaux de 30 et 90 |
| Fermeture morphologique | Connexion de petites interruptions des bords avec un noyau 3 × 3 |
| Pipeline | Regroupement des traitements dans `preprocess(image)` |
| Tests et corrections | Vérification des sorties et amélioration des paramètres |

## 4. Organisation des fichiers

```text
object-size-measurement/
│
├── images_test/
│   ├── objet_simple.jpg
│   ├── objets_multiples.jpg
│   ├── fond complexe.jpg
│   └── objet reference.jpg
│
├── results/
│   ├── grayscale/
│   ├── blur/
│   ├── canny/
│   ├── clean_edges/
│   ├── pipeline/
│   └── tests/
│
├── preprocess.py
├── test_images.py
├── test_pipeline.py
├── test_final.py
└── README.md
```

## 5. Rôle des fichiers Python

**`test_images.py` — Chargement des images**

Premier fichier à exécuter. Il vérifie la présence et la lecture des quatre images, puis affiche leurs dimensions.

**`preprocess.py` — Module principal**

Contient les fonctions de conversion Grayscale, Gaussian Blur, Canny, fermeture morphologique et le pipeline complet `preprocess(image)`.

**`test_pipeline.py` — Vérification du pipeline**

Teste la fonction `preprocess(image)` sur les quatre images, contrôle le format des résultats et sauvegarde les images finales.

**`test_final.py` — Tests finaux**

Vérifie les résultats et génère une comparaison visuelle : Original / Canny / Nettoyage.

## 6. Ordre d'exécution des fichiers

Ouvrir le terminal VS Code à la racine du projet.

**Étape 1 — Vérifier le chargement**

```powershell
python test_images.py
```

**Étape 2 — Exécuter le prétraitement**

```powershell
python preprocess.py
```

**Étape 3 — Tester le pipeline**

```powershell
python test_pipeline.py
```

**Étape 4 — Effectuer les tests finaux**

```powershell
python test_final.py
```

Les quatre images doivent pouvoir être traitées sans erreur. Les résultats doivent aussi être vérifiés visuellement.

## 7. Fonctionnement du pipeline

```python
def preprocess(image):
    gray = convert_to_grayscale(image)
    blur = apply_gaussian_blur(gray)
    edges = detect_edges(blur)
    cleaned = close_edges(edges)

    return cleaned
```

**Entrée :** image originale fournie sous forme de tableau OpenCV.

**Sortie :** image binaire contenant les bords nettoyés, avec des pixels noirs (0) et blancs (255).

## 8. Intégration avec les autres membres

Le membre 4 s'occupe de l'importation de l'image depuis l'interface.

Le module M1 reçoit cette image, la prétraite et fournit le résultat au membre 2.

Exemple d'utilisation :

```python
from preprocess import preprocess

edges_clean = preprocess(image)
```

Le membre 2 utilise ensuite `edges_clean` pour extraire les contours avec `cv2.findContours()`.

Le membre 3 s'occupe du calcul des dimensions réelles en cm/mm.

## 9. Résultats et limites

Les images de test permettent de vérifier les différentes étapes du prétraitement.

Le réglage Canny `(30, 90)` a amélioré la visibilité des contours du crayon. Cependant, ces paramètres ne garantissent pas une bonne détection sur toutes les images.

Les images très complexes peuvent produire de nombreux contours parasites. Pour effectuer des mesures fiables, il est recommandé d'utiliser des objets clairement visibles, séparés et accompagnés d'une référence de taille connue.

## 10. Gestion du code avec GitHub

Le travail du membre 1 est développé sur la branche `M1`.

Commandes utilisées :

```bash
git branch --show-current
git status
git add .
git commit -m "M1: documentation et validation du pretraitement"
git push origin M1
```

