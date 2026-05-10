import sys
sys.path.insert(0, ".")
from pathlib import Path
from src.data.dataset import NucleusDataset, build_dataloaders

DATA = Path("data/raw/stage1_train")
ds = NucleusDataset(DATA, img_size=(256, 256))
print(f"Dataset: {len(ds)} samples")

sample = ds[0]
img = sample["image"]
mask = sample["mask"]
print(f"Image shape : {img.shape}  range=[{img.min():.3f}, {img.max():.3f}]")
print(f"Mask  shape : {mask.shape}  range=[{mask.min():.3f}, {mask.max():.3f}]")
print(f"ID          : {sample['id'][:30]}...")

train_loader, val_loader = build_dataloaders(DATA, batch_size=4, num_workers=0)
batch = next(iter(train_loader))
print(f"Batch image : {batch['image'].shape}")
print(f"Batch mask  : {batch['mask'].shape}")
print(f"Train : {len(train_loader.dataset)} samples  Val : {len(val_loader.dataset)} samples")
print("DataLoader OK")
