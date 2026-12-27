# Images 2D et métadonnées

Ce dossier contient les 23 fichiers de `dataset_objets_2d.zip` et
`dataset_mesures.json`. Les MD5 de la fiche identifient 14 images uniques et
9 doublons exacts. Les champs en cm sont nuls : le rapport d'évaluation ne
calcule donc aucune erreur physique.

L'archive et les images sont ignorées par Git. Pour auditer les chemins, les
MD5, les dimensions et Stage 1–2 sur les 14 images uniques :

```powershell
python evaluate_workspace_dataset.py
```
