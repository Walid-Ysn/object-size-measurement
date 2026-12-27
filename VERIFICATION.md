# Vérification de l'overhaul CV

## Modifications

- M1 garde `preprocess(image)` et ses étapes documentées en français. Le filtre
  bilatéral est `d=7`, `sigmaColor=45`, `sigmaSpace=45`; la fermeture des bords
  est 3×3.
- M2 garde `detect_objects(edges)`. Le chemin de diagnostic M4 filtre aussi les
  composants de petite taille, très allongés et courts, compte les rejets de
  forme, inspecte les contours externes et sépare prudemment des disques joints.
  Les contours presque circulaires utilisent la moyenne géométrique des axes
  `fitEllipse`, avec `minEnclosingCircle` en repli. Les axes d'origine restent
  dans les diagnostics.
- Les candidates de référence sont classées par concordance d'aspect avec les
  dimensions entrées. Une ROI peut aussi être comparée par IoU. Ces scores
  ordonnent l'inspection, sans choisir la référence à la place de l'utilisateur.
- M3 garde `compute_scale(ref_box, ref_size_cm)` puis `measure(box, px_per_cm)`.
  L'interface signale les axes circulaires divergents et la perspective possible.
  Le contrat des routes, des exports JSON/CSV et de Membre 4 reste testé.

## Matrice échec → correction

| Échec observé | Correction présente | Preuve et limite |
| --- | --- | --- |
| Texte/logo du lighter isolé | Rejet des fragments courts et allongés; recherche de leur région sombre locale. | La boîte logo est rejetée. Une grande région sombre est proposée mais marquée partielle car elle touche le bord droit; aucune longueur complète n'est inventée. |
| Couture/encoche intérieure de portefeuille | Fermeture morphologique + suppression des contours enfants/détails contenus dans une boîte plus grande. | Dans la photo fournie, le contour englobant de l'objet supérieur reste une boîte; la longue couture interne est rejetée comme détail. Test synthétique : une boîte externe. |
| Diamètre de pièce biaisé par `minAreaRect` | Moyenne géométrique des axes `fitEllipse`, `minEnclosingCircle` en repli; avertissement si le rapport des axes diverge. | Le 2 € de référence donne 155,67 px, proche du `minAreaRect` 156 px; une ellipse n'est pas présentée comme mesure fronto-parallèle certaine. |
| Nombre élevé de petits contours | Rejets de forme séparés des rejets sous `min_area`, fins et au bord. | Sur la photo fournie, 3 fragments sont rejetés par forme, 1 par finesse, et 21 restent comptés sous `min_area`. |
| Choix de REF peu informé | Classement par aspect + helper IoU ROI, sans sélection automatique. | `money_rec` ROI-crop benchmark train/valid ci-dessous. Les crops d'annotation ne simulent pas un usage sans ROI. |

## Résultats quantitatifs

### Exemple du workspace

Sur `data/dataset_objets_2d/dataset_objets_2d/input_file_3.png` (1152×864 px),
le compte passe de 16 boîtes du détecteur historique à 7 candidats complets;
95 contours restent sous `min_area` et 9 composants sont rejetés par forme.
Le manifeste ne nomme pas la pièce et ne donne pas de cm, donc ce fichier sert
à vérifier la réduction des détails, pas à calculer une erreur physique.

### Photo brute avec wallet/lighter

Le fichier utilisateur est conservé localement sous
`data/targeted_cases/lighter-wallet-source.png` (ignoré par Git). La commande
reproductible est :

```powershell
python evaluate_targeted_case.py data/targeted_cases/lighter-wallet-source.png --reference-index 2 --reference-diameter-cm 2.575
```

| Mesure | Avant | Après |
| --- | ---: | ---: |
| Candidats Stage 2 | 10 | 6 complets + 1 région partielle signalée |
| Rejets sous `min_area` / minces / forme | 21 / — / 0 | 21 / 1 / 3 |
| Boîte du logo sur lighter | 27 × 69 px, affichée comme objet | rejetée comme fragment |
| Région sombre probable du lighter | absente | x=1152..1600, y=773..905 px; bord droit touché, dimension complète refusée |
| REF 2 € | 156 × 156 px | diamètre ajusté 155,67 px |
| `px/cm` | 60,58 | 60,4531 |
| Diamètre REF / attendu | 2,58 / 2,575 cm | 2,58 / 2,575 cm |
| Erreur REF | 0,005 cm / 0,19 % | 0,005 cm / 0,19 % |

Le diamètre nominal du 2 € (25,75 mm) est publié par la
[Banque centrale européenne](https://www.ecb.europa.eu/euro/coins/common/html/index.en.html).

L'erreur de la REF est auto-calibrée. Les autres pièces ne sont pas identifiées
par dénomination dans les données fournies; leurs diamètres mesurés (2,00,
1,99 et 2,11 cm) ne sont donc pas comparés à une taille attendue fictive. La
région du lighter touche le bord de la photo : une dimension totale ne peut pas
être établie à partir de cette image.

Sur `input_file_0.png`, le diagnostic passe de 10 à 7 boîtes et compte 3 rejets
de forme. Les images affichent 7 objets physiques; le compte correspond à
l'inspection visuelle de ce fichier.

### Benchmark ROI COCO

La baseline détecte sur l'image entière. Le score ROI-crop recadre chaque boîte
COCO avec une marge de 15 %, exécute le détecteur, puis compare les boîtes par
IoU. C'est une évaluation assistée par annotations, pas la performance aveugle
du workbench.

| Split | Boîtes | IoU moyen image entière → crop ROI | Rappel IoU ≥ 0,50 image entière → crop ROI |
| --- | ---: | ---: | ---: |
| train | 53 | 0,5064 → 0,6630 | 0,5660 → 0,8302 |
| valid | 24 | 0,3666 → 0,6963 | 0,2917 → 0,8750 |

Les COCO `bbox` ne donnent pas de cm; aucun résultat ci-dessus ne valide une
dimension physique. `money` reste une classe déclarée vide.

## Jeux locaux et schémas

- `data/dataset_objets_2d/dataset_objets_2d.zip`: 23 lignes, 14 MD5 uniques,
  9 doublons exacts; aucun membre manquant, MD5 divergent ou chemin dangereux.
  Les 14 images uniques sont décodées et parcourues par Stage 1–2; 120 boîtes
  passent les filtres actuels. Aucune
  dimension de référence en cm n'est présente.
- `data/money_rec_v7/money_rec.v7i.coco.zip`: train 27 images / 53 boîtes,
  valid 12 images / 24 boîtes. Les 77 crops d'annotations sont valides; pas de
  doublon de nom ou de contenu, ni d'image illisible.
- JSON: clés de premier niveau
  `detection_diagnostics`, `objects`, `pixels_per_cm`, `reference_index`,
  `scale_details`, `warnings`. CSV: `index,is_reference,length_cm,width_cm,`
  `length_mm,width_mm,diameter_cm,error_cm`.

## Commandes exécutées

```powershell
pytest -q test_detect.py test_measure.py test_flask_app.py test_dataset_eval.py
python evaluate_coco.py data/money_rec_v7/money_rec.v7i.coco.zip --run-detection
python evaluate_workspace_dataset.py
python evaluate_targeted_case.py data/targeted_cases/lighter-wallet-source.png --reference-index 2 --reference-diameter-cm 2.575
python -m py_compile app.py detect.py measure.py preprocess.py evaluate_coco.py evaluate_workspace_dataset.py evaluate_targeted_case.py
node --check static/app.js
pytest -q
```

Résultat final de la suite : `107 passed`. La compilation Python, `node --check`
et `git diff --check` passent. Les quatre notebooks ont été exécutés
cellule par cellule : M1 (3), M2 (4), M3 (5) et la garde ROI M2 (3), tous PASS.

La photo brute a aussi été évaluée. Le casing sombre probable du lighter touche
le bord droit; le système marque la région partielle et n'en déduit pas une
longueur complète. Les dimensions des trois pièces non identifiées restent
des valeurs mesurées sans erreur physique calculable.
