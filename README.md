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

# Module M2 — Détection des objets

**Projet : Object Size Measurement — Vision par ordinateur**

**Responsable : Membre 2 | Branche GitHub : M2**

## 1. Objectif du module

Le module M2 reçoit l’image de bords préparée par le module M1 et repère les objets présents dans l’image.

Il effectue les opérations suivantes :

1. Extraction des contours avec OpenCV.
2. Filtrage des contours trop petits.
3. Calcul d’un rectangle orienté pour chaque objet retenu.
4. Tri des rectangles de gauche à droite.

Le résultat est une liste de rectangles orientés, transmise au membre 3 pour convertir les dimensions mesurées en pixels vers des dimensions réelles.

## 2. Bibliothèques utilisées

| Bibliothèque | Rôle |
|---|---|
| OpenCV (`cv2`) | Extraction des contours et calcul des rectangles orientés |
| NumPy (`numpy`) | Vérification et manipulation des images sous forme de tableaux |
| Pytest (`pytest`) | Exécution des tests automatisés |

**Installation :**

```powershell
python -m pip install opencv-python numpy pytest
```

## 3. Description des tâches réalisées

| Tâche | Description |
|---|---|
| Extraction des contours | Binarisation de l’image, puis extraction des contours avec `cv2.findContours()` |
| Détection des objets | Filtrage des contours selon leur aire minimale |
| Calcul des Bounding Boxes | Calcul d’un rectangle orienté avec `cv2.minAreaRect()` |
| Identification et localisation des objets | Tri des rectangles selon la coordonnée horizontale de leur centre |
| Tests et corrections | Tests automatisés sur des images synthétiques avec pytest |

## 4. Organisation des fichiers

```text
object-size-measurement/
│
├── preprocess.py
├── detect.py
├── test_detect.py
├── requirements.txt
└── README_M2.md
```

`detect.py`, `test_detect.py` et `README_M2.md` sont placés à la racine du projet. Si l’équipe utilise une organisation différente pour les tests ou la documentation, il faut conserver la convention commune.

## 5. Rôle des fichiers Python

**`detect.py` — Module principal**

Contient la fonction `detect_objects(edges, min_area=100)`. Elle reçoit l’image de bords, extrait les contours, filtre les petites détections, calcule les rectangles orientés et les trie de gauche à droite.

**`test_detect.py` — Tests du module**

Crée des images synthétiques contenant des rectangles, appelle `detect_objects()` et vérifie que le résultat est une liste, que les rectangles sont détectés et qu’ils sont triés de gauche à droite. Le fichier vérifie également le comportement avec une image vide et une entrée invalide.

## 6. Ordre d’exécution

Ouvrir le terminal VS Code à la racine du projet.

**Étape 1 — Installer les dépendances**

```powershell
python -m pip install opencv-python numpy pytest
```

Si le projet possède déjà un fichier `requirements.txt`, vous pouvez plutôt installer les dépendances du projet avec :

```powershell
python -m pip install -r requirements.txt
```

**Étape 2 — Exécuter les tests**

```powershell
python -m pytest -q
```

Si les tests réussissent, pytest affiche un résultat semblable à :

```text
5 passed
```

Le fichier `detect.py` définit une fonction et n’a pas besoin d’être lancé directement pour exécuter les tests. Pytest importe ce module depuis `test_detect.py`.

## 7. Fonctionnement du module

La fonction principale est :

```python
def detect_objects(edges, min_area=100):
    ...
```

**Entrée :** image de bords en niveaux de gris, représentée par un tableau NumPy à deux dimensions.

**Sortie :** liste de rectangles orientés OpenCV, triés de gauche à droite. Chaque rectangle utilise le format suivant :

```text
((centre_x, centre_y), (largeur, hauteur), angle)
```

Le paramètre `min_area` permet d’ignorer les contours dont l’aire est inférieure au seuil choisi. Sa valeur par défaut est de 100 pixels carrés. Cette valeur peut nécessiter un ajustement selon la taille et la résolution des images utilisées.

## 8. Intégration avec les autres membres

Le module M1 fournit l’image de bords nettoyée. Le module M2 reçoit cette image et détecte les objets.

Exemple d’utilisation :

```python
from preprocess import preprocess
from detect import detect_objects

edges_clean = preprocess(image)
rectangles = detect_objects(edges_clean)
```

Le membre 3 pourra utiliser les rectangles pour calculer les dimensions réelles des objets. Le membre 4 intégrera les modules dans le pipeline général et dans l’interface.

## 9. Résultats et limites

Les tests automatisés utilisent des images synthétiques contenant des rectangles. Ils vérifient la détection d’un rectangle, le tri de gauche à droite, le résultat pour une image sans objet et le rejet d’une entrée invalide.

Le mode `cv2.RETR_EXTERNAL` conserve les contours extérieurs. Le seuil `min_area=100` est une valeur de départ et ne convient pas forcément à toutes les images. Des objets rapprochés, des contours incomplets, un arrière-plan complexe ou une résolution différente peuvent affecter la détection.

Il est recommandé de tester le module sur les images réelles du projet et d’ajuster le seuil si nécessaire. Les résultats doivent aussi être vérifiés visuellement.

## 10. Gestion du code avec GitHub

Le travail du membre 2 est développé sur la branche `M2`, ou sur le nom de branche choisi par l’équipe.

Commandes utilisées :

```bash
git branch --show-current
git status
git add detect.py test_detect.py README.md
git commit -m "M2: detection des objets et tests"
git push -u origin M2
```