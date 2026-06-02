# 🧬 Nucleus Segmentation — Data Science Bowl 2018

Projet personnel M1 MIASHS — Segmentation automatique de noyaux cellulaires par deep learning.

## 🎯 Objectif

Détecter et segmenter les noyaux cellulaires dans des images microscopiques hétérogènes
(fluorescence, brightfield, H&E...) via un **U-Net**, avec quantification d'incertitude
par **Conformal Prediction**.

Compétition Kaggle : [2018 Data Science Bowl](https://www.kaggle.com/c/data-science-bowl-2018)

---

## 📁 Structure du projet

```
nucleus-segmentation/
├── data/
│   ├── raw/                  # Images brutes (stage1_train, stage1_test, stage2_test)
│   └── processed/            # Données prétraitées (patches, augmentations)
├── notebooks/
│   ├── 01_exploration.ipynb       # EDA : distribution des images, visualisation masques
│   ├── 02_training.ipynb          # Entraînement U-Net
│   ├── 02_training_GC.ipynb       # Variante Google Colab (GPU)
│   ├── 03_testing.ipynb           # Inférence test set + RLE + soumissions Kaggle
│   └── 04_conformal_prediction.ipynb # Conformal Prediction (calibration + intervalles)
├── src/
│   ├── data/
│   │   ├── dataset.py        # Dataset PyTorch (chargement + masques RLE)
│   │   ├── augmentation.py   # Pipeline albumentations
│   │   └── rle.py            # Encode/decode Run-Length Encoding
│   ├── models/
│   │   ├── unet.py           # Architecture U-Net
│   │   └── losses.py         # Dice loss, BCE+Dice, weighted loss map
│   ├── utils/
│   │   ├── metrics.py        # Mean IoU (seuils multiples), Dice score
│   │   └── visualization.py  # Affichage image + masque + prédiction
│   └── predict/
│       ├── inference.py      # Inférence sur le test set
│       └── conformal.py      # Conformal Prediction (split CP, MAPIE)
├── scripts/
│   ├── train.py              # Script d'entraînement CLI
│   ├── predict.py            # Script de génération des soumissions
│   └── setup_env.sh          # Setup environnement virtuel
├── outputs/
│   ├── checkpoints/          # Poids du modèle (.pth) — non versionné
│   ├── submissions/          # Fichiers de soumission CSV Kaggle
│   └── figures/              # Plots, courbes d'entraînement
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔧 Techniques & Améliorations

- **Augmentations d'images** : rotation, flip, elastic deformation (albumentations)
- **Loss functions** : Dice loss, BCE + Dice, weighted loss maps (border weighting)
- **Conformal Prediction** : quantification d'incertitude avec intervalles de confiance
- **Post-processing** : morphological operations, RLE encoding pour soumissions Kaggle

---

## ⚡ Installation

### 1. Cloner le repo

```bash
git clone https://github.com/<TON_USERNAME>/nucleus-segmentation.git
cd nucleus-segmentation
```

### 2. Créer et activer l'environnement virtuel

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Installer les dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Placer les données Kaggle

Télécharger les données depuis [Kaggle DSB 2018](https://www.kaggle.com/c/data-science-bowl-2018/data)
et les placer dans `data/raw/` :

```
data/raw/
├── stage1_train/
├── stage1_test/
└── stage2_test/       # disponible en stage 2
```

---

## 🚀 Utilisation

### Entraînement

```bash
python scripts/train.py --epochs 50 --batch_size 8 --lr 1e-4
```

### Génération des prédictions

```bash
python scripts/predict.py --checkpoint outputs/checkpoints/best_model.pth
# → génère outputs/submissions/submission.csv
```

### Notebooks

```bash
jupyter notebook notebooks/
```

---

## 🧪 Références

- **U-Net** — Ronneberger, Fischer, Brox — MICCAI 2015
- **Conformal Prediction** — Angelopoulos & Bates — arXiv:2107.07511 (2022)
- **Genome Integration + DL** — Naert et al. — Nature Biotechnology (2025)
