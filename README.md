# Nucleus Segmentation : Data Science Bowl 2018

Projet personnel (M1 MIASHS, Université Paul Valéry Montpellier) : segmentation de noyaux cellulaires par deep learning, avec PyTorch.

## Objectif

Segmenter les noyaux cellulaires dans des images de microscopie hétérogènes (fluorescence, lumière transmise, coloration H&E) avec un U-Net, et mesurer l'apport de l'architecture et de la fonction de perte.

Données : [2018 Data Science Bowl](https://www.kaggle.com/c/data-science-bowl-2018) (Kaggle), 570 images d'entraînement et 100 de validation.

## Résultats

Entraînement sur GPU (Google Colab), 50 epochs, même découpage pour les trois modèles.

| Modèle | Skip connections | Perte pondérée aux bords | Loss de validation | IoU | Dice |
|---|---|---|---|---|---|
| SimpleSegNet (baseline) | Non | Non | 0,160 | non calculé | non calculé |
| **U-Net** | Oui | Non | **0,118** | **0,834** | **0,904** |
| U-Net + border weight map | Oui | Oui | 0,137 | 0,783 | 0,870 |

La perte pondérée aux bords, proposée dans l'article U-Net pour séparer les noyaux qui se touchent, n'améliore pas ces scores ici.

## Structure du projet

```
nucleus-segmentation/
├── notebooks/
│   ├── 01_exploration.ipynb     # Exploration des images et des masques
│   ├── 02_training.ipynb        # Entraînement et comparaison des modèles
│   ├── 02_training_GC.ipynb     # Version Google Colab (GPU), avec les résultats
│   └── 03_testing.ipynb         # Prédiction sur le jeu de test, format Kaggle
├── src/
│   ├── data/                    # Dataset, augmentations, encodage RLE, weight map
│   ├── models/                  # U-Net, baseline, fonctions de perte
│   └── utils/                   # Métriques (IoU, Dice)
├── scripts/
│   ├── train.py                 # Entraînement en ligne de commande
│   └── setup_env.sh             # Création de l'environnement
├── test_dataset.py
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/GunLocked/nucleus-segmentation.git
cd nucleus-segmentation
python3 -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

Télécharger les données depuis Kaggle et placer `stage1_train/` et `stage1_test/` dans `data/raw/`.

## Utilisation

```bash
python scripts/train.py --epochs 50 --batch_size 8 --lr 1e-4
jupyter notebook notebooks/
```

## Référence

Ronneberger, Fischer, Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
