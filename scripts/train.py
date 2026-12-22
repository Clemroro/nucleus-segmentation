"""
train.py — Entraîne une ou plusieurs conditions et les évalue sur le lot de test

Usage :
    python scripts/train.py --conditions simple unet unet_wm --epochs 50
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.modality import modality_table
from src.data.splits import load_splits, make_splits, save_splits
from src.data.weightmap import precompute_weight_maps
from src.training.conditions import CONDITIONS, build_datasets, run_condition
from src.training.engine import evaluate_per_image, get_device
from src.utils.stats import bootstrap_mean_ci


def parse_args():
    p = argparse.ArgumentParser(description="Entraînement — Nucleus Segmentation")
    p.add_argument("--data_dir", type=Path, default=ROOT / "data/raw/stage1_train")
    p.add_argument("--out_dir", type=Path, default=ROOT / "outputs/checkpoints/v2")
    p.add_argument("--results_dir", type=Path, default=ROOT / "results")
    p.add_argument("--conditions", nargs="+", default=["unet"], choices=list(CONDITIONS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img_size", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    print(f"Device : {get_device()}")

    table = modality_table(args.data_dir)
    modality = {sid: row["modality"] for sid, row in table.items()}
    split_path = args.results_dir / "splits.json"
    if split_path.exists():
        splits = load_splits(split_path)
    else:
        splits = make_splits(modality)
        save_splits(splits, split_path)
    print("Lots : " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))

    size = (args.img_size, args.img_size)
    datasets = build_datasets(args.data_dir, splits, size)
    weight_maps = None
    if "unet_wm" in args.conditions:
        weight_maps = precompute_weight_maps(args.data_dir, size, ids=splits["train"])

    rows = []
    for seed in args.seeds:
        for name in args.conditions:
            model, _ = run_condition(name, seed, datasets, args.out_dir, weight_maps,
                                     args.epochs, args.batch_size, args.lr)
            res = evaluate_per_image(model, datasets["test"], args.batch_size)
            rows.append(res.assign(condition=name, seed=seed, modality=res["id"].map(modality)))

    results = pd.concat(rows, ignore_index=True)
    results.to_csv(args.results_dir / "test_per_image.csv", index=False)
    for name, grp in results.groupby("condition", sort=False):
        per_image = grp.groupby("id")[["iou", "dice", "dsb"]].mean()
        text = "  ".join("{}={:.3f} [{:.3f} ; {:.3f}]".format(m, *bootstrap_mean_ci(per_image[m]))
                         for m in per_image)
        print(f"{CONDITIONS[name]['label']:<14} {text}")


if __name__ == "__main__":
    main()
