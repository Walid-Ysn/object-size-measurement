# Dataset de détection coin/ruler

Le contenu de `train/` et `valid/` vient de `money_rec.v7i.coco.zip`. Il sert
aux contrôles de boîtes et aux tests de régression OpenCV. Les annotations ne
donnent aucune dimension en centimètres : elles ne servent pas de vérité
terrain pour l'échelle ou l'erreur de mesure.

Audit attendu : 27 images et 53 boîtes dans `train`, 12 images et 24 boîtes
dans `valid`. La classe `money` est déclarée mais contient zéro boîte.

L'archive extraite est ignorée par Git. Pour relancer l'audit :

```powershell
python evaluate_coco.py data/money_rec_v7/money_rec.v7i.coco.zip --split train --run-detection
python evaluate_coco.py data/money_rec_v7/money_rec.v7i.coco.zip --split valid --run-detection
```
