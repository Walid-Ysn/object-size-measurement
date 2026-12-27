# Rapport de projet — Mesure des dimensions d’objets dans une image

**Projet :** Vision Artificielle — Sujet 12; **Application :** Object-SM, mesure 2D par objet de référence.
**Auteur :** Nassa El-Mostafa (Membre 4)

## 1. Contexte et problématique

Le projet estime la longueur et la largeur d’objets dans une photographie. Une référence de taille connue est nécessaire pour convertir les pixels en centimètres. La mesure dépend de la qualité de la segmentation, du choix de la référence et des conditions de prise de vue.

Au démarrage, le jeu de données prévu n’était pas disponible. Selon le suivi du projet, l’équipe a avancé avec des photos d’exemple et des images de démonstration, dont certaines synthétiques. Ces images permettent de tester le pipeline, mais elles ne donnent pas nécessairement de vérité terrain physique. Deux ressources locales ont ensuite été intégrées :

| Jeu | Contenu vérifié | Usage et limite |
| --- | --- | --- |
| `dataset_objets_2d.zip` et `dataset_mesures.json` | 23 entrées, 14 MD5 uniques, 9 doublons exacts. Les dimensions réelles en cm sont absentes. | Audit des fichiers, dimensions en pixels et détections; aucune erreur physique en cm calculable. |
| `money_rec.v7i.coco.zip` | Train: 27 images et 53 boîtes. Validation: 12 images et 24 boîtes. Les classes déclarées sont `coin`, `ruler`, `money`; `money` est vide. | Vérification des boîtes et benchmark de détection ROI. Les annotations ne contiennent pas de tailles réelles en cm. |

Le pivot vers les images disponibles a permis de développer l’application, mais n’a pas remplacé une vérité terrain dimensionnelle. Les images synthétiques sont utiles pour les contrôles techniques; leur exactitude physique ne peut pas être supposée.

## 2. Répartition du travail et traçabilité

Le tableau reprend les responsabilités communiquées dans le brief. Il sépare les livraisons initiales des corrections post-audit. L’historique Git ne prouve pas à lui seul l’auteur de chaque ligne; l’attribution doit être confirmée avec l’équipe avant remise.

| Membre | Travail initial | Corrections post-audit visibles dans le dépôt |
| --- | --- | --- |
| **Membre 1 — Hiba Benyassine** | `preprocess(image)` et sortie de contours nettoyés, transmise au Membre 2. | Le code et le notebook M1 actuels montrent filtre bilatéral et Canny fixe/adaptatif. Attribution de ces modifications précises à confirmer. |
| **Membre 2 — Walid Yassine** | `detect_objects(edges)` et boîtes orientées via `cv2.minAreaRect`. | Filtres diagnostiques, suppression de fragments/détails, ajustement de géométrie circulaire et garde ROI ajoutés après audit par le Membre 4. |
| **Membre 3 — Aliaa Chibel** | `compute_scale(ref_box, ref_size_cm)` et `measure(box, px_per_cm)`. | Contrôles de référence, d’anisotropie, d’aspect et intégration de calibration ajoutés après audit par le Membre 4. |
| **Membre 4 — Nassa El-Mostafa** | Construction individuelle du workbench et intégration des modules. | Pivot lié au dataset manquant, intégration et audit des jeux disponibles, interface, corrections des phases 2–3, avertissements et exports. |

## 3. Architecture et phases techniques

### Phase 1 — Prétraitement

`preprocess.py` expose `preprocess(image)` et `preprocess_steps(image)`. La première renvoie une carte 2D `uint8` de même taille que l’entrée. La seconde permet d’inspecter niveaux de gris, image filtrée, Canny et contours fermés.

Le code actuel suit ces opérations :

1. conversion BGR, BGRA ou gris vers niveaux de gris;
2. `cv2.bilateralFilter(gray, 7, 45, 45)`;
3. union du Canny fixe `(40, 120)` et d’un Canny dont les seuils sont déterminés par la médiane;
4. fermeture morphologique avec noyau rectangulaire `3 × 3`.

Le filtre bilatéral réduit le bruit tout en préservant mieux les transitions. La fermeture relie de petites ruptures, mais ne recrée pas un bord absent et peut joindre des objets si le noyau est trop grand.

### Phase 2 — Détection

La signature historique est `detect_objects(edges, min_area=100)`. Elle vérifie une image 2D non vide de type `uint8`, applique Otsu, puis `cv2.findContours` avec `RETR_EXTERNAL` et `CHAIN_APPROX_SIMPLE`. Les contours sous `min_area` sont omis. Les résultats sont des tuples OpenCV `((centre_x, centre_y), (largeur, hauteur), angle)` triés de gauche à droite.

Le chemin de diagnostic de M4 filtre aussi les petits côtés, les contours au bord, les fragments fins ou allongés qui ressemblent à du texte, ainsi que certains détails contenus dans une boîte plus grande. Les contours presque circulaires sont ajustés par la moyenne géométrique des axes de `cv2.fitEllipse`; `cv2.minEnclosingCircle` sert de repli. Le rapport entre les axes reste exposé pour avertir d’une projection oblique.

`rank_reference_candidates(...)` trie les candidates selon la compatibilité d’aspect avec les dimensions entrées. Le score sert au tri, pas à annoncer une probabilité. `select_reference_candidate(...)` compare une ROI explicite aux boîtes par IoU et bloque une correspondance trop faible ou ambiguë. L’interface exige que l’utilisateur sélectionne la référence.

Lorsqu’un fragment de texte se trouve dans une région sombre plus grande qui touche le bord, le système peut signaler cette région comme partielle. Elle est dessinée et ajoutée aux diagnostics, mais reste exclue des boîtes mesurables : la partie hors image est inconnue.

### Phase 3 — Calibration et mesure

Les fonctions de compatibilité sont conservées :

```python
px_per_cm = compute_scale(ref_box, ref_size_cm, ref_height_cm=None)
longueur_cm, largeur_cm = measure(box, px_per_cm)
```

Pour une référence ronde ou carrée, une dimension connue suffit. Pour une référence rectangulaire, largeur et hauteur réelles sont requises. `compute_scale_details(...)` calcule l’échelle sur les deux axes, leur moyenne et le rapport d’anisotropie; un écart important déclenche un avertissement. La boîte de référence est contrôlée pour la surface, les côtés trop fins, le contact avec le bord et la cohérence d’aspect.

Dans le workbench, le flux effectif est `preprocess(image)`, `detect_objects(edges)`, validation de la boîte choisie, `compute_scale(...)`, puis `measure_objects(...)`. Cette dernière agrège les résultats et mesure chaque boîte en vérifiant l’échelle fournie. `measure(box, px_per_cm)` reste disponible pour les notebooks et appels existants. La longueur est le côté le plus grand, la largeur le plus petit.

Le modèle suppose une mesure 2D avec les objets sur le même plan et une perspective limitée. Il n’effectue pas de rectification projective. Une boîte fusionnée, un bord peu contrasté ou une référence mal choisie peut donc fausser le résultat.

### Phase 4 — Interface et exports

`app.py` fournit l’API Flask. Le gabarit HTML, les styles et `static/app.js` assurent chargement de fichiers et d’échantillons, capture caméra, réglage des dimensions de référence, visualisation des étapes et affichage des mesures. Le rail de vérification expose les quatre phases. L’utilisateur choisit explicitement la boîte de référence, puis relance la mesure.

Le workbench propose thème clair/sombre, affichage en cm ou mm, avertissements de détection, téléchargement PNG annoté et exports JSON/CSV. Les presets déclarés dans l’interface sont une carte bancaire `8,56 × 5,398 cm`, une pièce de 1 € `Ø 2,325 cm`, une pièce de 2 € `Ø 2,575 cm`, une pièce de 50 centimes `Ø 2,425 cm` et un carré imprimé `5 × 5 cm`. Les valeurs prédéfinies doivent être vérifiées avec une source officielle avant une évaluation physique.

Routes principales : `POST /api/measure`, `GET /api/preview/<session_id>/<stage>`, `GET /api/export/image/<session_id>`, `GET /api/export/json/<session_id>` et `GET /api/export/csv/<session_id>`.

Le JSON exporté par l’API n’est pas le schéma `dataset_mesures.json`. Ses clés de premier niveau sont `pixels_per_cm`, `reference_index`, `scale_details`, `detection_diagnostics`, `objects` et `warnings`. Les colonnes CSV sont `index`, `is_reference`, `length_cm`, `width_cm`, `length_mm`, `width_mm`, `diameter_cm`, `error_cm`. Une conversion dédiée serait nécessaire pour intégrer une sortie au manifeste du jeu.

## 4. Inventaire technique

| Technologie ou format | Usage vérifié |
| --- | --- |
| Python | Modules de traitement, application Flask, évaluations et tests. |
| HTML, CSS, JavaScript | Interface web dans `templates/` et `static/`. |
| Flask | Routes HTTP, formulaires, réponses JSON et fichiers exportés. |
| OpenCV (`opencv-python`) | Canny, morphologie, contours, boîtes, géométrie, décodage et annotation. |
| NumPy | Tableaux d’image et calculs numériques. |
| Pillow | Normalisation/décodage de l’image dans l’application. |
| pytest | Tests unitaires, routes et intégration. |
| JSON, CSV, COCO | Métadonnées, API/export, mesures et annotations de détection. |
| Jupyter `.ipynb` | Démonstrations et inspections visuelles synchronisées avec les modules. |
| IPython et matplotlib | Imports observés dans des notebooks; non déclarés dans `requirements.txt`, à vérifier pour une installation neuve. |

`requirements.txt` indique `numpy>=1.23`, `opencv-python>=4.8`, `pytest>=7.0`, `Flask>=3.0,<4` et `Pillow>=10.0,<13`. Aucun verrouillage précis de l’environnement n’est présent. Aucun `package.json` n’a été trouvé; la présence d’une chaîne Node n’est pas établie.

| Fichier | Rôle |
| --- | --- |
| `preprocess.py`, `detect.py`, `measure.py` | Phases 1 à 3 et fonctions de compatibilité. |
| `app.py`, `templates/index.html`, `static/app.js`, `static/styles.css` | Application Object-SM. |
| `membre1_preprocess.ipynb`, `membre2_detection.ipynb`, `membre3_mesure.ipynb` | Notebooks des phases des membres 1 à 3. |
| `membre2_reference_gate.ipynb` | Démonstration ROI et sélection bloquée en cas d’ambiguïté. |
| `evaluate_workspace_dataset.py`, `evaluate_coco.py`, `evaluate_targeted_case.py` | Audits et rapports reproductibles. |
| `test_*.py` | Tests unitaires et d’intégration. |

## 5. Tests, résultats et limites

### Commandes et résultats

Les commandes suivantes ont été relancées depuis la racine du dépôt avec son interpréteur `.venv` :

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evaluate_workspace_dataset.py
.\.venv\Scripts\python.exe evaluate_coco.py data/money_rec_v7/money_rec.v7i.coco.zip --run-detection
.\.venv\Scripts\python.exe evaluate_targeted_case.py data/targeted_cases/lighter-wallet-source.png --reference-index 2 --reference-diameter-cm 2.575
```

| Vérification | Résultat |
| --- | --- |
| Tests | 107 passés en 3,04 s. |
| `dataset_objets_2d` | 23 entrées, 14 MD5 uniques, 9 doublons; aucune entrée manquante, divergence MD5 ou chemin dangereux; 23 entrées sans vérité terrain en cm. |
| `money_rec` train | 53 boîtes. IoU moyen maximal: `0,5064` image entière, `0,6630` sur crop ROI guidé. Rappel IoU ≥ 0,50: `0,5660` puis `0,8302`. |
| `money_rec` validation | 24 boîtes. IoU: `0,3666` image entière, `0,6963` ROI. Rappel IoU ≥ 0,50: `0,2917` puis `0,8750`. |
| Photo lighter/portefeuille | 10 candidates initiales, 6 complètes et une région partielle signalée; rejets: 21 sous le seuil d’aire, 1 trop fin, 3 de forme. |
| Pièce de référence de 2 € | Diamètre ajusté `155,67 px`, échelle `60,4531 px/cm`, diamètre rendu `2,58 cm` pour `2,575 cm` saisis. Écart `0,005 cm` (`0,194 %`), auto-calibré et donc non indépendant. |

Le benchmark ROI recadre chaque annotation avec une marge de 15 %. Il utilise la vérité terrain pour placer le crop; il ne mesure pas la performance d’une ROI trouvée automatiquement. Ces chiffres concernent les boîtes en pixels, pas les dimensions physiques.

### Limites à expliquer en soutenance

- `dataset_mesures.json` ne fournit pas de dimensions réelles en cm : aucune MAE globale ni erreur physique moyenne n’est démontrable sur ce dataset.
- La référence 2 € sert à calculer l’échelle puis à vérifier sa propre taille; l’écart indiqué est auto-calibré. Il faut mesurer plusieurs objets indépendants pour évaluer l’exactitude.
- Les trois autres pièces de la photo ne sont pas identifiées par dénomination. Aucun diamètre attendu ne doit leur être attribué sans source.
- Le briquet touche le bord droit. Sa longueur complète est inconnue; il est signalé partiel et n’est pas mesuré.
- Les contours externes restent sensibles aux objets collés, au fond sombre, au bruit et aux reflets. Les filtres de détails ne garantissent pas une segmentation parfaite.
- Le modèle suppose des objets dans le même plan et n’applique pas de correction projective.
- Dans COCO, la classe `money` est vide et les annotations ne contiennent pas de centimètres.

### Points à confirmer avant remise

1. Faire valider les responsabilités exactes par Hiba, Walid, Aliaa et Nassa. Le tableau est fondé sur le brief; le dépôt seul ne prouve pas l’auteur de chaque changement.
2. Confirmer la chronologie du dataset initial manquant et la nature des images de démonstration. Les archives présentes permettent d’auditer l’état actuel, pas tout l’historique de collecte.
3. Corriger le passage de prétraitement du `README.md`, qui décrit encore des paramètres différents de `preprocess.py`. Le présent rapport suit le code et le notebook M1 actuels : filtre bilatéral `7,45,45`, Canny fixe `(40,120)` plus adaptatif, fermeture `3 × 3`.
4. Ajouter/documenter Jupyter, IPython et matplotlib si les notebooks doivent être exécutés dans un environnement vierge; ces dépendances ne figurent pas dans `requirements.txt`.
5. Confirmer si l’export JSON doit être transformé vers le schéma de `dataset_mesures.json`; le schéma de sortie de l’API est distinct.
6. Collecter des tailles indépendantes mesurées, plusieurs vues et des objets non utilisés comme référence, puis calculer erreurs absolues et relatives.

## 6. Trame de présentation `.pptx`

| Diapositive | Contenu | Visuel ou données |
| --- | --- | --- |
| 1. Titre et objectif | Mesurer des objets en 2D à partir d’une référence connue. | Photo propre et conversion px → cm. |
| 2. Problème et jeux de données | Dataset initial absent; données présentes sans vérité terrain en cm. | Tableau `dataset_objets_2d` / `money_rec`. |
| 3. Équipe | Contributions initiales M1–M4 et corrections post-audit. | Schéma d’attribution à faire valider. |
| 4. Pipeline | Prétraiter, détecter, sélectionner la référence, calibrer, mesurer. | Entrée, carte de contours, boîtes, résultat. |
| 5. Détection | Bilatéral, Canny, fermeture, `RETR_EXTERNAL`, filtres de candidates. | Exemple de logo rejeté et couture interne filtrée. |
| 6. Calibration | `px/cm`, référence explicite, axes et perspective. | Boîte orientée et axes ajustés d’une pièce. |
| 7. Workbench | Inspection, relance, thème clair/sombre et exports. | Capture avec le bouton de mesure visible. |
| 8. Résultats ROI | IoU et rappel augmentent dans les crops assistés par annotation. | Tableau train/validation; préciser que ce n’est pas une détection aveugle. |
| 9. Cas photo | 6 candidats complets, une région partielle; référence auto-calibrée. | Photo avec avertissement du bord; qualifier `0,194 %` d’auto-calibré. |
| 10. Suite | Vérité terrain indépendante, cadrage sans objets coupés, perspective. | Protocole de mesures à collecter. |

