# Object Size Measurement — Module M1

## Prétraitement d'images pour la mesure d'objets

Ce dépôt contient le travail du module **M1** du projet *Object Size Measurement*.
Le rôle de ce module est de préparer des images avant la détection des objets et le calcul de leurs dimensions.

Le programme transforme une image couleur en une image binaire contenant les contours les plus utiles :

```text
Image originale
      ↓
Niveaux de gris
      ↓
Flou gaussien
      ↓
Détection des contours Canny
      ↓
Fermeture morphologique
      ↓
Contours nettoyés
```

Le résultat final peut ensuite être transmis au module chargé d'extraire les contours, d'identifier les objets et de mesurer leur taille.

---

## 1. Objectifs du module

Le prétraitement a été réalisé pour :

- charger et vérifier les images de test ;
- supprimer les informations de couleur inutiles pour la détection des contours ;
- réduire le bruit avant la détection ;
- détecter les bords des objets ;
- reconnecter les petits espaces dans les contours ;
- produire une image binaire de même taille que l'image originale ;
- vérifier automatiquement le format et la validité des résultats ;
- enregistrer les résultats intermédiaires et finaux afin de permettre une vérification visuelle.

Le module ne mesure pas directement les objets en centimètres ou en millimètres. Il fournit une image préparée qui pourra être utilisée par les modules suivants.

## 2. Images utilisées

Quatre situations sont utilisées pour vérifier le comportement du pipeline :

| Image | Cas testé |
|---|---|
| `objet_simple.jpg` | Une image contenant un objet simple |
| `objets_multiples.jpg` | Plusieurs objets dans la même image |
| `fond complexe.jpg` | Un objet avec un arrière-plan plus difficile |
| `objet reference.jpg` | Objet servant de référence visuelle |

Les images originales se trouvent dans [images_test/](./images_test/).

## 3. Technologies et bibliothèques

| Technologie | Utilisation |
|---|---|
| Python | Langage du projet |
| OpenCV (`cv2`) | Lecture, conversion, filtrage, détection et sauvegarde des images |
| NumPy (`numpy`) | Vérification du type, des dimensions et des valeurs des pixels |
| `pathlib` | Gestion portable des chemins et des dossiers |
| Git/GitHub | Versionnement du travail sur la branche `M1` |

`pathlib` fait partie de Python. Les autres bibliothèques peuvent être installées avec :

```powershell
python -m pip install opencv-python numpy
```

Il est recommandé d'utiliser un environnement virtuel :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install opencv-python numpy
```

## 4. Organisation du projet

```text
object-size-measurement/
├── images_test/
│   ├── objet_simple.jpg
│   ├── objets_multiples.jpg
│   ├── fond complexe.jpg
│   └── objet reference.jpg
├── results/
│   ├── grayscale/       # Images en niveaux de gris
│   ├── blur/            # Images après flou gaussien
│   ├── canny/           # Contours détectés par Canny
│   ├── clean_edges/     # Contours après fermeture morphologique
│   ├── pipeline/        # Résultats finaux du pipeline
│   └── tests/           # Comparaisons visuelles
├── preprocess.py        # Implémentation du prétraitement
├── test_images.py       # Vérification du chargement des images
├── test_pipeline.py     # Vérification du pipeline complet
├── test_final.py        # Validation finale et comparaisons
└── README.md
```

Les dossiers de résultats sont créés automatiquement lorsqu'ils n'existent pas.

## 5. Travail réalisé, étape par étape

### 5.1 Chargement et vérification des images

`test_images.py` charge les quatre images avec `cv2.imread()` et affiche :

- le nom de l'image ;
- sa largeur et sa hauteur ;
- le nombre de canaux ;
- le nombre total d'images correctement chargées.

Une image qui ne peut pas être lue est signalée explicitement avec le chemin vérifié.

### 5.2 Conversion en niveaux de gris

La fonction `convert_to_grayscale(image)` se trouve dans [preprocess.py](./preprocess.py).

Elle gère :

- une image déjà en niveaux de gris ;
- une image BGR à trois canaux ;
- une image BGRA à quatre canaux.

Une image absente provoque une erreur `ValueError("Image invalide")`. Les formats non pris en charge sont également refusés.

La conversion réduit une image couleur à un seul canal, ce qui simplifie les traitements suivants.

### 5.3 Réduction du bruit avec Gaussian Blur

La fonction `apply_gaussian_blur(gray)` applique :

```python
cv2.GaussianBlur(gray, (5, 5), 0)
```

Le noyau `5 × 5` atténue les petites variations et le bruit. Cette étape évite que des détails non pertinents soient interprétés comme des contours.

### 5.4 Détection des contours avec Canny

La fonction `detect_edges(blur)` utilise :

```python
cv2.Canny(blur, 30, 90)
```

Les seuils bas et haut sont `30` et `90`. Ils ont été ajustés pour améliorer la visibilité des contours, notamment ceux d'un objet ou d'un tracé peu contrasté.

La sortie est une image binaire : les contours sont blancs (`255`) et le fond est noir (`0`).

### 5.5 Fermeture morphologique

La fonction `close_edges(edges)` applique une fermeture morphologique avec un noyau rectangulaire `3 × 3` :

```python
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
cleaned = cv2.morphologyEx(
    edges,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=1
)
```

La fermeture morphologique réalise une dilatation suivie d'une érosion. Elle sert à :

- relier de petites interruptions ;
- fermer de petits trous ;
- rendre les contours plus continus ;
- faciliter l'extraction ultérieure des contours avec `cv2.findContours()`.

### 5.6 Regroupement dans le pipeline

La fonction `preprocess_steps(image)` exécute toutes les étapes et retourne les quatre résultats :

```python
gray, blur, edges, cleaned = preprocess_steps(image)
```

La fonction publique `preprocess(image)` utilise le même pipeline, mais retourne uniquement le résultat final :

```python
from preprocess import preprocess

contours_prepares = preprocess(image)
```

La sortie respecte les propriétés suivantes :

- deux dimensions ;
- une taille identique à celle de l'image d'entrée ;
- type `uint8` ;
- valeurs de pixels limitées à `0` et `255`.

## 6. Fichiers de résultats

Pour chaque image, `preprocess.py` enregistre :

| Dossier | Suffixe | Contenu |
|---|---|---|
| `results/grayscale/` | `_gray.jpg` | Image en niveaux de gris |
| `results/blur/` | `_blur.jpg` | Image après le flou gaussien |
| `results/canny/` | `_canny.png` | Contours avant nettoyage |
| `results/clean_edges/` | `_clean.png` | Contours après nettoyage |

`test_pipeline.py` enregistre le résultat final dans `results/pipeline/` avec le suffixe `_final.png`.

`test_final.py` crée dans `results/tests/` une image de comparaison composée de trois vues :

```text
Original | Canny | Nettoyage
```

Chaque vue est redimensionnée à une largeur de 400 pixels et reçoit un titre pour faciliter l'analyse.

## 7. Tests et validations

### Validation du pipeline

`test_pipeline.py` vérifie, pour chaque image :

1. que l'image originale peut être chargée ;
2. que `preprocess(image)` retourne un résultat ;
3. que le résultat est en niveaux de gris ;
4. que ses dimensions correspondent à l'image originale ;
5. que son type est `numpy.uint8` ;
6. que ses pixels sont uniquement `0` ou `255` ;
7. que l'image finale peut être sauvegardée.

Le script compte également les pixels blancs, qui représentent les contours détectés.

### Validation finale

`test_final.py` reprend les contrôles techniques et calcule le nombre de pixels modifiés entre :

- la sortie de Canny ;
- la sortie après fermeture morphologique.

Cette comparaison permet d'observer l'effet réel du nettoyage morphologique. Le script produit aussi une comparaison visuelle pour chaque image.

## 8. Ordre d'exécution

Depuis la racine du projet :

### Étape 1 — Vérifier les images d'entrée

```powershell
python test_images.py
```

### Étape 2 — Exécuter toutes les étapes et sauvegarder les résultats intermédiaires

```powershell
python preprocess.py
```

### Étape 3 — Tester la sortie du pipeline

```powershell
python test_pipeline.py
```

### Étape 4 — Effectuer la validation finale

```powershell
python test_final.py
```

Les scripts affichent un bilan sous la forme `nombre réussi / nombre total`. Les fichiers générés peuvent ensuite être ouverts depuis les sous-dossiers de `results/`.

## 8.1. Récapitulatif exact des commandes et des résultats

Toutes les commandes suivantes sont à lancer depuis la racine du projet :

| Commande | Ce qu'elle fait | Résultat affiché ou attendu | Dossier concerné |
|---|---|---|---|
| `python test_images.py` | Charge les quatre images et vérifie leur lecture | Affiche les dimensions et les canaux de chaque image, puis `Résultat : 4/4 images chargées avec succès.` si tout est correct | Lit uniquement `images_test/` ; ne crée pas de fichier |
| `python preprocess.py` | Exécute les quatre étapes du prétraitement sur chaque image | Affiche `Grayscale : OK`, `Gaussian Blur : OK`, `Canny : OK`, `Fermeture morphologique : OK`, les nombres de pixels et un bilan `4/4 images traitees` | Crée les résultats dans `results/grayscale/`, `results/blur/`, `results/canny/` et `results/clean_edges/` |
| `python test_pipeline.py` | Appelle `preprocess(image)` et vérifie le format de la sortie finale | Vérifie les dimensions, le type `uint8`, le caractère binaire et affiche `Pipeline exécuté avec succès` pour chaque image | Crée les fichiers finaux dans `results/pipeline/` |
| `python test_final.py` | Refait les vérifications, compare Canny avec le nettoyage et crée une comparaison | Affiche `Test technique réussi`, le nombre de pixels blancs, le nombre de pixels modifiés et un bilan `4/4 tests réussis` si tout est correct | Crée les comparaisons dans `results/tests/` |

### Fichiers produits pour chaque image

Les quatre commandes de traitement utilisent exactement ces images :

- `objet_simple.jpg`
- `objets_multiples.jpg`
- `fond complexe.jpg`
- `objet reference.jpg`

Pour chaque image, le nom de base est conservé et un suffixe indique l'étape :

| Image d'entrée | Niveaux de gris | Flou | Canny | Contours nettoyés | Pipeline final | Comparaison |
|---|---|---|---|---|---|---|
| `objet_simple.jpg` | `results/grayscale/objet_simple_gray.jpg` | `results/blur/objet_simple_blur.jpg` | `results/canny/objet_simple_canny.png` | `results/clean_edges/objet_simple_clean.png` | `results/pipeline/objet_simple_final.png` | `results/tests/objet_simple_comparaison.png` |
| `objets_multiples.jpg` | `results/grayscale/objets_multiples_gray.jpg` | `results/blur/objets_multiples_blur.jpg` | `results/canny/objets_multiples_canny.png` | `results/clean_edges/objets_multiples_clean.png` | `results/pipeline/objets_multiples_final.png` | `results/tests/objets_multiples_comparaison.png` |
| `fond complexe.jpg` | `results/grayscale/fond complexe_gray.jpg` | `results/blur/fond complexe_blur.jpg` | `results/canny/fond complexe_canny.png` | `results/clean_edges/fond complexe_clean.png` | `results/pipeline/fond complexe_final.png` | `results/tests/fond complexe_comparaison.png` |
| `objet reference.jpg` | `results/grayscale/objet reference_gray.jpg` | `results/blur/objet reference_blur.jpg` | `results/canny/objet reference_canny.png` | `results/clean_edges/objet reference_clean.png` | `results/pipeline/objet reference_final.png` | `results/tests/objet reference_comparaison.png` |

Le résultat de chaque étape est donc visible séparément :

1. `grayscale` montre la conversion en niveaux de gris ;
2. `blur` montre la réduction du bruit ;
3. `canny` montre les contours avant nettoyage ;
4. `clean_edges` montre les contours après fermeture morphologique ;
5. `pipeline` contient la sortie finale utilisée par le module suivant ;
6. `tests` compare visuellement l'original, Canny et le nettoyage.

### Commandes d'installation et de versionnement

Ces commandes servent à préparer l'environnement ou à gérer le projet ; elles ne produisent pas d'images :

| Commande | Résultat |
|---|---|
| `python -m venv .venv` | Crée l'environnement virtuel `.venv/` |
| `.\.venv\Scripts\Activate.ps1` | Active l'environnement virtuel dans PowerShell |
| `python -m pip install --upgrade pip` | Met à jour `pip` dans l'environnement actif |
| `python -m pip install opencv-python numpy` | Installe les bibliothèques nécessaires |
| `git branch --show-current` | Affiche la branche active, ici `M1` |
| `git status` | Affiche les fichiers modifiés ou non suivis |
| `git add .` | Prépare les modifications pour un commit |
| `git commit -m "M1: documentation et validation du pretraitement"` | Enregistre les modifications dans Git |
| `git push origin M1` | Envoie la branche `M1` vers le dépôt distant |

## 9. Paramètres importants

Les paramètres actuellement utilisés sont :

| Traitement | Paramètre |
|---|---|
| Flou gaussien | Noyau `(5, 5)` |
| Canny | Seuils `30` et `90` |
| Morphologie | Noyau rectangulaire `(3, 3)` |
| Morphologie | Une itération |
| Comparaison visuelle | Largeur de prévisualisation : `400` pixels |

Ces paramètres sont adaptés aux images de test du projet, mais ils ne sont pas universels. Une autre résolution, un autre éclairage ou un autre arrière-plan peut nécessiter un nouvel ajustement.

## 10. Utilisation par les modules suivants

Le module suivant peut récupérer directement les contours nettoyés :

```python
import cv2
from preprocess import preprocess

image = cv2.imread("images_test/objet_simple.jpg")
edges_clean = preprocess(image)

contours, hierarchy = cv2.findContours(
    edges_clean,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)
```

À partir de ces contours, les étapes suivantes peuvent sélectionner les objets, calculer leurs dimensions en pixels et convertir ces dimensions en unités réelles grâce à une référence connue.

Le module d'interface ou d'importation fournit l'image. Le module M1 la prétraite. Les modules suivants exploitent ensuite les contours pour la détection et la mesure.

## 11. Résultats et limites

### Résultats obtenus

- Les quatre images de test sont prises en charge par le pipeline.
- Les sorties intermédiaires sont sauvegardées séparément.
- Le résultat final est binaire et conserve les dimensions de l'image originale.
- La fermeture morphologique améliore la continuité des contours détectés.
- Les scripts de test permettent une validation automatique et une vérification visuelle.

### Limites connues

- Canny peut détecter des contours parasites dans un arrière-plan complexe.
- Les seuils `30` et `90` peuvent être trop sensibles ou trop stricts selon l'éclairage.
- La fermeture morphologique peut relier des contours proches qui appartiennent à des objets différents.
- Le module ne fait pas encore la segmentation avancée, la sélection automatique de l'objet ou la conversion pixels/cm.
- Une image dont aucun contour n'est détecté est signalée par un avertissement, mais n'est pas automatiquement corrigée.

Pour obtenir des mesures fiables, il est préférable d'utiliser des objets suffisamment contrastés, séparés les uns des autres et photographiés avec une référence de taille connue.

## 12. Versionnement du travail

Le développement du module a été réalisé sur la branche `M1`. Les principales étapes suivies sont :

1. création du module de prétraitement ;
2. ajout de la détection Canny ;
3. ajout de la fermeture morphologique ;
4. amélioration des seuils et du pipeline ;
5. ajout des tests de chargement, de pipeline et de validation finale ;
6. génération des résultats intermédiaires et des comparaisons ;
7. validation et documentation du module.

Commandes Git utilisées pour le suivi du travail :

```powershell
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