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


def contrast() -> None:
    print("\n== Transfert avec contraste inversé (05b)")
    before = pd.read_csv(RESULTS / "05_transfert/transfert_par_image.csv").assign(contrast="normal")
    new = pd.read_csv(RESULTS / "05b_contraste/contraste_par_image.csv")
    df = pd.concat([before, new], ignore_index=True)
    print(df.groupby(["steps", "k", "contrast", "method"])["iou"].mean().unstack([2, 3]).round(3).to_string())

    full_inv, full, scratch = ("inversé", "full"), ("normal", "full"), ("normal", "scratch")
    pairs = {"inversé - normal": (full_inv, full), "inversé - de zéro": (full_inv, scratch),
             "témoin de zéro : inversé - normal": (("inversé", "scratch"), scratch)}
    for (steps, k), g in df.groupby(["steps", "k"]):
        for name, (a, b) in pairs.items():
            for m in ["iou", "dsb"]:
                wide = g.pivot(index="id", columns=["contrast", "method", "draw"], values=m).sort_index(axis=1)
                if a not in wide.columns.droplevel(2) or b not in wide.columns.droplevel(2):
                    continue
                diff = (wide[a] - wide[b]).to_numpy()               # images x tirages
                print(f"{steps:>4} pas  k={k:<3} {name:<34} {m} {fmt(paired_diff_ci_seeds(diff), True)}"
                      f"  tirages {(diff.mean(0) > 0).sum()}/{diff.shape[1]}")


def official_test() -> None:
    scores = pd.read_csv(RESULTS / "03_stage1_test/stage1_test_par_image.csv")["dsb"]
    print(f"\n== stage1_test : {len(scores)} images, dsb {fmt(bootstrap_mean_ci(scores))}")


if __name__ == "__main__":
    training()
    official_test()
    conformal()
    transfer()
    contrast()
