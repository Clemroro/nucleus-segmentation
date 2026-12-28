"""
summarize_results.py — Recalcule tous les chiffres du README depuis results/

Usage :
    python scripts/summarize_results.py

Aucun modèle n'est chargé : les scores par image suffisent.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.utils.stats import bootstrap_mean_ci, paired_diff_ci_seeds

RESULTS = ROOT / "results"
METRICS = ["iou", "dice", "dsb"]


def fmt(ci, sign=False) -> str:
    f = "{:+.3f} [{:+.3f} ; {:+.3f}]" if sign else "{:.3f} [{:.3f} ; {:.3f}]"
    return f.format(*ci)


def training() -> None:
    df = pd.read_csv(RESULTS / "02b_entrainement/test_per_image.csv")
    seeds = sorted(df["seed"].unique())
    print(f"\n== Entraînement : {df['id'].nunique()} images de test, graines {[int(s) for s in seeds]}")
    mean = df.groupby(["condition", "id"], sort=False)[METRICS].mean()
    for name in ["simple", "unet", "unet_wm"]:
        print(f"{name:<8}", "  ".join(f"{m} {fmt(bootstrap_mean_ci(mean.loc[name][m]))}" for m in METRICS))

    wide = df.pivot(index="id", columns=["condition", "seed"], values=METRICS)
    for a, b in [("unet", "simple"), ("unet_wm", "unet")]:
        for m in METRICS:
            diff = np.stack([wide[m][a][s] - wide[m][b][s] for s in seeds], axis=1)
            print(f"{a} - {b} | {m:<4} {fmt(paired_diff_ci_seeds(diff), True)}"
                  f"  par graine : {np.round(diff.mean(0), 3).tolist()}")
    print(df[df.condition == "unet"].groupby(["modality", "id"])["iou"].mean()
          .groupby("modality").agg(["count", "mean"]).round(3).to_string())


def conformal() -> None:
    print("\n== Prédiction conforme (U-Net, graine 42)")
    check = pd.read_csv(RESULTS / "04b_conforme/conforme_verification.csv")
    models = pd.read_csv(RESULTS / "04b_conforme/conforme_modeles.csv")
    print(check[check["garantie"] == "noyaux manqués"].round(4).to_string(index=False))
    print(models.round(3).to_string(index=False))
    print(pd.read_csv(RESULTS / "04b_conforme/conforme_par_type.csv").round(3).to_string(index=False))


def transfer() -> None:
    folder = RESULTS / "05_transfert"
    print("\n== Transfert")
    zero = pd.read_csv(folder / "transfert_sans_annotation.csv")
    for name, g in zero.groupby("images", sort=False):
        print(f"{name:<32} iou {fmt(bootstrap_mean_ci(g['iou']))}  dsb {fmt(bootstrap_mean_ci(g['dsb']))}")

    df = pd.read_csv(folder / "transfert_par_image.csv")
    runs = df.groupby(["steps", "k", "method", "draw"])["iou"].mean()
    print(runs.groupby(["steps", "k", "method"]).agg(["mean", "min", "max"]).round(3).to_string())
    main = df[df.steps == 600]
    for k in sorted(main["k"].unique()):
        wide = main[main.k == k].pivot(index="id", columns=["method", "draw"], values="iou")
        diff = (wide["full"] - wide["scratch"]).to_numpy()          # images x tirages
        print(f"k={k:<3} fine-tuning complet - de zéro | iou {fmt(paired_diff_ci_seeds(diff), True)}"
              f"  par tirage : {np.round(diff.mean(0), 3).tolist()}")
    print(pd.read_csv(folder / "transfert_conforme.csv", index_col=0).to_string())


if __name__ == "__main__":
    training()
    conformal()
    transfer()
