# Nucleus Segmentation : Data Science Bowl 2018

Projet personnel (M1 puis M2 MIASHS, Université Paul Valéry Montpellier) : segmentation de noyaux cellulaires par deep learning, avec PyTorch.

Trois questions :

1. Qu'apportent l'architecture U-Net et sa carte de poids aux bords ?
2. Peut-on garantir la part de noyaux manqués par le modèle ? (prédiction conforme)
3. Un modèle entraîné en fluorescence aide-t-il à segmenter de l'histologie avec peu d'images annotées ? (transfert)

Données : [2018 Data Science Bowl](https://www.kaggle.com/c/data-science-bowl-2018) (Kaggle), 670 images annotées, réparties en trois types : fluorescence (majoritaire), histologie et champ clair.

## Résultats en bref

- **U-Net bat la baseline** : IoU de 0,818 contre 0,745 sur des images jamais vues, avec les trois graines testées.
- **La carte de poids n'a pas d'effet démontré** : le signe de l'écart change selon la graine.
- **La garantie conforme est respectée** : pour une cible de 5 % de noyaux manqués, on en manque 3,6 % en moyenne sur 2000 découpages.
- **Le transfert ne donne pas un meilleur modèle.** Tel quel, il pénalise même le score avec 5 ou 10 images. Inverser le contraste supprime cette pénalité, mais l'avantage obtenu disparaît quand on entraîne plus longtemps.
- **La garantie s'effondre quand le domaine change** : 93 % de noyaux manqués pour une cible de 10 %.

Le modèle final n'est donc pas meilleur que celui de la première version. Ce que ce travail apporte, c'est une évaluation fiable : on sait ce qui marche, ce qui ne marche pas, et avec quelle incertitude.

## Protocole

Les images sont réparties en quatre lots séparés, avec la même proportion de chaque type d'imagerie :

| Lot | Images | Rôle |
|---|---|---|
| train | 469 | apprendre les poids |
| val | 67 | choisir l'epoch et ajuster le learning rate |
| calib | 66 | calibrer la prédiction conforme |
| test | 68 | score final |

Les scores sont calculés en 256 × 256 et moyennés par image. **IoU** et **Dice** mesurent le recouvrement des pixels. **DSB** est la métrique de la compétition, noyau par noyau : elle pénalise les noyaux fusionnés, que l'IoU voit à peine. Les intervalles de confiance à 95 % sont obtenus par bootstrap sur les images, car les pixels d'une même image sont corrélés.

## 1. Architecture et carte de poids

Moyenne de trois graines sur les 68 images de test (`02b_entrainement_v2.ipynb`) :

| Modèle | IoU | Dice | DSB |
|---|---|---|---|
| SimpleSegNet (baseline) | 0,745 [0,717 ; 0,770] | 0,848 [0,827 ; 0,867] | 0,311 [0,271 ; 0,352] |
| U-Net | 0,818 [0,788 ; 0,844] | 0,894 [0,872 ; 0,912] | 0,426 [0,379 ; 0,474] |
| U-Net + carte de poids | 0,815 [0,786 ; 0,841] | 0,893 [0,870 ; 0,911] | 0,435 [0,391 ; 0,480] |

Différences image par image. L'intervalle rééchantillonne ici les images **et** les graines :

| Comparaison | Moyenne | Par graine (42, 43, 44) |
|---|---|---|
| U-Net − SimpleSegNet, IoU | +0,073 [+0,048 ; +0,101] | +0,059, +0,060, +0,099 |
| Carte de poids − U-Net, DSB | +0,009 [−0,022 ; +0,036] | +0,024, −0,023, +0,027 |

Avec la graine 42 seule, le gain de la carte de poids semblait significatif. Les deux autres graines montrent qu'on ne peut pas conclure.

**Images officielles de la compétition** (`03_testing.ipynb`) : sur les 65 images de `stage1_test`, à leur taille d'origine, le U-Net (graine 42) obtient un DSB de **0,317** [0,269 ; 0,367]. C'est moins que sur mon lot de test (0,409 avec le même modèle). Les images et la taille d'évaluation changent toutes les deux, donc je ne peux pas dire ce qui explique l'écart.

![Exemples de prédictions sur le test](results/02b_entrainement/exemples_test.png)

## 2. Prédiction conforme

On choisit le seuil du masque pour qu'en moyenne, au plus une part α des pixels de noyaux soit manquée. La méthode est le *conformal risk control*, avec l'image comme unité (`04b_prediction_conforme_v2.ipynb`). Résultats du U-Net, graine 42 :

| Cible α | Seuil retenu | Noyaux manqués (test) | Moyenne sur 2000 découpages | Aire du masque / aire réelle |
|---|---|---|---|---|
| 10 % | 0,907 | 9,9 % | 8,7 % | 0,98 |
| 5 % | 0,510 | 4,2 % | 3,6 % | 1,10 |
| 2 % | 0,032 | 0,8 % | 0,6 % | 1,45 |

Le seuil habituel de 0,5 correspond donc à peu près à une garantie de 5 %. La garantie porte sur l'ensemble des images, pas sur chaque type : pour α = 10 %, on manque 8,5 % des noyaux en fluorescence mais 13,5 % en histologie (11 images).

![Masques prudents selon le niveau de garantie](results/04b_conforme/conforme_exemples.png)

## 3. Transfert de la fluorescence à l'histologie

Un U-Net entraîné uniquement sur la fluorescence est testé sur 40 images d'histologie fixes (`05_transfert.ipynb`).

**Sans annotation**, il échoue parce qu'il prédit le fond à la place des noyaux : ceux-ci sont clairs en fluorescence et sombres en histologie. Inverser l'image règle une grande partie du problème.

| Modèle source, sans réentraînement | IoU |
|---|---|
| Sur la fluorescence | 0,838 [0,814 ; 0,859] |
| Sur l'histologie | 0,046 [0,035 ; 0,058] |
| Sur l'histologie inversée | 0,547 [0,497 ; 0,594] |

**Avec k images annotées**, 600 pas d'entraînement pour toutes les méthodes, moyenne de 5 tirages (2 pour k = 68). L'intervalle de la dernière colonne rééchantillonne les images et les tirages :

| k | De zéro | Encodeur gelé | Fine-tuning complet | Complet − de zéro |
|---|---|---|---|---|
| 5 | 0,730 | 0,702 | 0,704 | −0,027 [−0,057 ; −0,006] |
| 10 | 0,734 | 0,711 | 0,719 | −0,015 [−0,029 ; −0,005] |
| 20 | 0,721 | 0,715 | 0,729 | +0,007 [−0,003 ; +0,016] |
| 40 | 0,722 | 0,711 | 0,733 | +0,011 [−0,003 ; +0,028] |
| 68 | 0,712 | 0,714 | 0,735 | +0,024 [+0,012 ; +0,035] |

![Score selon le nombre d'images annotées](results/05_transfert/transfert_courbe.png)

- Je m'attendais à un gain maximal avec peu d'images. C'est l'inverse : à k = 5 et 10, partir du modèle source est un peu moins bon que partir de zéro.
- Cinq images suffisent déjà pour atteindre 0,73 d'IoU en partant de zéro : la marge de gain du transfert était donc faible. Les images d'histologie du jeu de données se ressemblent probablement beaucoup.
- Le modèle source a appris le contraste inverse. Il doit peut-être d'abord le désapprendre.

**Le contraste est-il le blocage ?** J'ai refait l'expérience en inversant les images d'histologie, avec les mêmes tirages et les mêmes graines (`05b_transfert_contraste.ipynb`). Le test principal était fixé avant de voir les résultats : l'IoU à k = 5.

| Comparaison à k = 5 | Différence d'IoU | Tirages gagnés |
|---|---|---|
| Fine-tuning inversé − fine-tuning normal | +0,023 [+0,004 ; +0,054] | 4/5 |
| Fine-tuning inversé − de zéro | −0,003 [−0,014 ; +0,008] | 1/5 |
| Témoin, de zéro : inversé − normal | 0,000 [−0,007 ; +0,005] | 3/5 |

Le contraste gênait bien le transfert, mais ce n'est pas la seule explication : une fois corrigé, le fine-tuning rejoint l'entraînement de zéro sans le dépasser. Le témoin montre que l'inversion n'aide pas en elle-même.

Pour les autres valeurs de k (analyse exploratoire) :

| k | Pas | De zéro | Fine-tuning normal | Fine-tuning inversé | Inversé − de zéro |
|---|---|---|---|---|---|
| 10 | 600 | 0,734 | 0,719 | 0,733 | −0,001 [−0,012 ; +0,009] |
| 20 | 600 | 0,721 | 0,729 | 0,739 | +0,018 [+0,007 ; +0,026] |
| 40 | 600 | 0,722 | 0,733 | 0,743 | +0,021 [+0,006 ; +0,038] |
| 40 | 1800 | 0,756 | 0,751 | 0,754 | −0,002 [−0,008 ; +0,004] |

![Transfert avec et sans inversion du contraste](results/05b_contraste/contraste_courbe.png)

- Avec 600 pas, le fine-tuning inversé passe devant à partir de k = 20. En score par noyau (DSB), il est devant dès k = 5 (+0,024 [+0,004 ; +0,047]).
- Avec 1800 pas, les trois méthodes arrivent au même niveau (k = 40, 2 tirages). Ici, le transfert semble faire apprendre plus vite, pas mieux.

**La garantie conforme ne survit pas au changement de domaine**, car elle suppose que les nouvelles images ressemblent à celles de calibration. Cible : 10 % de noyaux manqués.

| Modèle | Calibration | Test | Noyaux manqués | Aire du masque / aire réelle |
|---|---|---|---|---|
| Source | fluorescence | fluorescence | 9,3 % | 0,99 |
| Source | fluorescence | histologie | **93,1 %** | 2,15 |
| Source | histologie | histologie | 9,6 % | 4,15 |
| Fine-tuning, k = 20 | histologie | histologie | 7,8 % | 1,19 |

Recalibrer sur le nouveau domaine rétablit la garantie, mais avec un masque quatre fois trop grand. Il faut aussi un meilleur modèle.

## Limites

- Le test ne contient que 11 images d'histologie et 2 de champ clair : pas de conclusion solide par type, hors fluorescence.
- SimpleSegNet et U-Net diffèrent par les skip connections **et** par l'upsampling. L'écart mesure les deux ensemble.
- Dans l'expérience de transfert, certaines images de test et d'entraînement peuvent provenir de la même lame, ce qui avantagerait toutes les méthodes. Il n'y a qu'un seul modèle source. Les résultats pour k = 68 et pour 1800 pas ne reposent que sur 2 tirages.
- Le modèle fusionne encore beaucoup de noyaux qui se touchent, surtout dans les images denses. C'est la première chose à améliorer.
- Trois graines ne suffisent pas pour détecter un petit effet de la carte de poids.

## Ce qui a été corrigé depuis la première version (mai 2026)

- La carte de poids ne suivait pas les augmentations de l'image.
- Le quantile conforme était inversé (10 % de couverture au lieu de 90 %), et la calibration et le test utilisaient les mêmes images.
- Le type d'imagerie était mal détecté, car le canal alpha entrait dans la luminosité (visible dans `01_exploration.ipynb`, corrigé dans `src/data/modality.py`).
- Les soumissions Kaggle contenaient une ligne par image au lieu d'une par noyau.

## Structure du projet

```
nucleus-segmentation/
├── notebooks/
│   ├── 01_exploration.ipynb                     # Exploration des images et des masques
│   ├── 02_training_GC.ipynb                     # Première version (mai 2026), sur Colab
│   ├── 02a_verification_anciens_modeles.ipynb   # Réévaluation des premiers modèles
│   ├── 02b_entrainement_v2.ipynb                # Entraînement avec le protocole corrigé
│   ├── 03_testing.ipynb                         # Soumission au format Kaggle
│   ├── 04b_prediction_conforme_v2.ipynb         # Prédiction conforme par image
│   ├── 05_transfert.ipynb                       # Transfert fluorescence vers histologie
│   └── 05b_transfert_contraste.ipynb            # Même expérience, contraste aligné
├── results/         # Scores par image et figures cités dans ce README
├── src/
│   ├── data/        # Dataset, découpage, type d'imagerie, augmentations, carte de poids
│   ├── models/      # U-Net, baseline, fonctions de perte
│   ├── predict/     # Prédiction conforme, soumission Kaggle
│   ├── training/    # Boucle d'entraînement, conditions comparées, transfert
│   └── utils/       # Métriques et bootstrap
├── scripts/         # Entraînement en ligne de commande, tableaux de résultats
└── tests/           # Tests automatiques
```

## Installation

```bash
git clone https://github.com/GunLocked/nucleus-segmentation.git
cd nucleus-segmentation
pip install -r requirements.txt

pytest tests                          # tests, sur de fausses images
python scripts/summarize_results.py   # recalcule les scores de ce README
```

Pour réentraîner, télécharger les données depuis Kaggle et placer `stage1_train/` et `stage1_test/` dans `data/raw/`. Les notebooks `02a` à `05b` se lancent aussi directement sur Kaggle.

## Références

- Ronneberger, Fischer, Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Angelopoulos, Bates, Fisch, Lei, Schuster, *Conformal Risk Control*, [arXiv:2208.02814](https://arxiv.org/abs/2208.02814).
