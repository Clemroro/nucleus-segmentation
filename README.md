# Nucleus Segmentation : Data Science Bowl 2018

Projet personnel (M1 puis M2 MIASHS, Université Paul Valéry Montpellier) : segmentation de noyaux cellulaires par deep learning, avec PyTorch.

> **Projet en cours.** Le protocole d'évaluation vient d'être corrigé (décembre 2026). Les nouveaux résultats et la partie prédiction conforme sont en préparation.

## Objectif

Segmenter les noyaux cellulaires dans des images de microscopie hétérogènes (fluorescence, champ clair, histologie) et mesurer ce qu'apportent :

- l'architecture : baseline encodeur-décodeur (SimpleSegNet) contre U-Net ;
- la carte de poids aux bords proposée dans l'article U-Net, censée séparer les noyaux qui se touchent.

Données : [2018 Data Science Bowl](https://www.kaggle.com/c/data-science-bowl-2018) (Kaggle), 670 images annotées.

## Protocole

Les images sont réparties en quatre lots séparés, avec la même proportion de chaque type d'imagerie :

| Lot | Part | Rôle |
|---|---|---|
| train | 70 % | apprendre les poids |
| val | 10 % | choisir l'epoch et ajuster le learning rate |
| calib | 10 % | calibrer la prédiction conforme |
| test | 10 % | score final |

Les scores (IoU, Dice et métrique de la compétition, noyau par noyau) sont moyennés par image, avec un intervalle de confiance à 95 % par bootstrap.

## Résultats

Première version (mai 2026), U-Net sur 100 images de validation : **Dice de 0,90, IoU de 0,83**. Ces images avaient aussi servi à choisir la meilleure epoch, donc ces scores sont un peu optimistes.

La comparaison des trois modèles de cette première version n'est pas interprétable : la carte de poids ne suivait pas les augmentations de l'image. Elle est refaite dans `02b_entrainement_v2.ipynb`.

## Structure du projet

```
nucleus-segmentation/
├── notebooks/
│   ├── 01_exploration.ipynb                     # Exploration des images et des masques
│   ├── 02_training_GC.ipynb                     # Première version (mai 2026), sur Colab
│   ├── 02a_verification_anciens_modeles.ipynb   # Réévaluation des premiers modèles
│   ├── 02b_entrainement_v2.ipynb                # Entraînement avec le protocole corrigé
│   └── 03_testing.ipynb                         # Prédiction au format Kaggle
├── src/
│   ├── data/        # Dataset, découpage, type d'imagerie, augmentations, carte de poids
│   ├── models/      # U-Net, baseline, fonctions de perte
│   ├── training/    # Boucle d'entraînement et conditions comparées
│   └── utils/       # Métriques et bootstrap
├── scripts/         # Entraînement en ligne de commande, installation
└── tests/           # Tests des données, des métriques et de l'entraînement
```

## Installation

```bash
git clone https://github.com/GunLocked/nucleus-segmentation.git
cd nucleus-segmentation
pip install -r requirements.txt
```

Télécharger les données depuis Kaggle et placer `stage1_train/` et `stage1_test/` dans `data/raw/`. Les notebooks `02a` et `02b` se lancent aussi directement sur Kaggle ou Colab.

## Référence

Ronneberger, Fischer, Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
