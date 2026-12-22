import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cub_dataset import CUB2002011Dataset, get_cub2002011_dataloaders, DEFAULT_ROOT
from dinov3_classifier import FEATURE_DIM, REPO_DIR, WEIGHTS_PATH, load_backbone
from indexed_dataset import IndexedDataset
from transforms import build_transforms

DEFAULT_BANK = "./features/cub_dinov3_vits16.pt"


@torch.no_grad()
def _extract(backbone, loader, device):
    feats, labels, ids = [], [], []
    for x, y, image_id in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            f = backbone(x.to(device, non_blocking=True))
        feats.append(f.float().half().cpu())
        labels.append(y)
        ids.append(image_id)
    return torch.cat(feats), torch.cat(labels), torch.cat(ids)


def build_feature_bank(
    out_path=DEFAULT_BANK,
    root=DEFAULT_ROOT,
    n_views=32,
    seed=0,
    batch_size=128,
    num_workers=4,
    device=None,
    repo_dir=REPO_DIR,
    weights_path=WEIGHTS_PATH,
):
    """
    Precompute frozen-DINOv3 CLS features once:
      trainval: n_views independently augmented views + 1 clean view of every official-train image
      test:     1 clean view of every official-test image
    The val holdout is a subset of 'trainval', so the bank is independent of the split seed.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(repo_dir, weights_path).to(device)
    train_t, val_t = build_transforms()

    trainval = CUB2002011Dataset(root, "train")
    test = CUB2002011Dataset(root, "test")
    loader_kw = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                     persistent_workers=num_workers > 0)

    aug_loader = DataLoader(IndexedDataset(trainval, train_t), **loader_kw)
    aug = []
    for v in range(n_views):
        torch.manual_seed(seed * 10_000 + v)
        f, labels, ids = _extract(backbone, aug_loader, device)
        aug.append(f)
        print(f"augmented view {v + 1}/{n_views}", flush=True)
    aug = torch.stack(aug, dim=1)  # [N, A, D]

    clean, _, _ = _extract(backbone, DataLoader(IndexedDataset(trainval, val_t), **loader_kw), device)
    test_clean, test_labels, test_ids = _extract(
        backbone, DataLoader(IndexedDataset(test, val_t), **loader_kw), device
    )

    bank = {
        "trainval": {"ids": ids, "labels": labels, "aug": aug, "clean": clean},
        "test": {"ids": test_ids, "labels": test_labels, "clean": test_clean},
        "meta": {"n_views": n_views, "seed": seed, "dim": FEATURE_DIM},
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, out_path)
    print(f"saved {out_path}: aug {tuple(aug.shape)}, test {tuple(test_clean.shape)}")
    return bank


def load_bank(path=DEFAULT_BANK):
    return torch.load(path, map_location="cpu", weights_only=False)


def _lookup(ids, size):
    table = torch.full((size,), -1, dtype=torch.long)
    table[ids] = torch.arange(len(ids))
    return table


class CachedSource:
    """
    Feeds the classifier head from precomputed features (everything lives on `device`).
    Each epoch every training image draws one random cached augmented view.
    """

    mode = "cached"

    def __init__(self, bank, train_ids, val_ids, device="cuda"):
        tv = bank["trainval"]
        row_of = _lookup(tv["ids"], int(tv["ids"].max()) + 1)
        train_rows = row_of[torch.as_tensor(train_ids, dtype=torch.long)]
        val_rows = row_of[torch.as_tensor(val_ids, dtype=torch.long)]
        if (train_rows < 0).any() or (val_rows < 0).any():
            raise ValueError("Some train/val ids are missing from the feature bank.")

        self.device = device
        self.train_ids = tv["ids"][train_rows]
        self.train_labels = tv["labels"][train_rows].to(device)
        self.aug = tv["aug"][train_rows].to(device)
        self.n_views = self.aug.shape[1]
        self.clean_train = tv["clean"][train_rows].to(device)
        self.val = (tv["clean"][val_rows].to(device), tv["labels"][val_rows].to(device), tv["ids"][val_rows])
        te = bank["test"]
        self.test = (te["clean"].to(device), te["labels"].to(device), te["ids"])
        self.n_train = len(self.train_ids)
        self.pos_of = _lookup(self.train_ids, int(self.train_ids.max()) + 1)

    def train_batches(self, epoch, seed, batch_size):
        g = torch.Generator().manual_seed(seed * 100_003 + epoch)
        perm = torch.randperm(self.n_train, generator=g)
        views = torch.randint(self.n_views, (self.n_train,), generator=g)
        for s in range(0, self.n_train, batch_size):
            idx = perm[s:s + batch_size]
            feats = self.aug[idx.to(self.device), views[idx].to(self.device)].float()
            yield feats, self.train_labels[idx.to(self.device)], self.train_ids[idx]

    def _batches(self, feats, labels, ids, batch_size):
        for s in range(0, len(ids), batch_size):
            yield feats[s:s + batch_size].float(), labels[s:s + batch_size], ids[s:s + batch_size]

    def eval_batches(self, split, batch_size=1024):
        if split == "val":
            return self._batches(*self.val, batch_size)
        if split == "test":
            return self._batches(*self.test, batch_size)
        if split == "train_clean":
            return self._batches(self.clean_train, self.train_labels, self.train_ids, batch_size)
        raise ValueError(split)


class OnlineSource:
    """
    Runs the frozen backbone on freshly augmented images every epoch (slow, exact augmentation).
    """

    mode = "online"

    def __init__(self, train_ids_exclude, root=DEFAULT_ROOT, val_frac=0.1, split_seed=0, split_cache=None,
                 batch_size=64, num_workers=4, device="cuda", repo_dir=REPO_DIR, weights_path=WEIGHTS_PATH):
        self.device = device
        self.backbone = load_backbone(repo_dir, weights_path).to(device)
        train_t, val_t = build_transforms()
        self.train_loader, self.val_loader, self.test_loader = get_cub2002011_dataloaders(
            batch_size=batch_size, root=root, transform=train_t, val_transform=val_t, val_frac=val_frac,
            split_seed=split_seed, split_cache=split_cache, exclude_ids=train_ids_exclude,
            num_workers=num_workers,
        )
        self.train_ids = torch.as_tensor(self.train_loader.dataset.image_ids)
        self.train_labels = torch.as_tensor(
            [self.train_loader.dataset.dataset.samples[p]["label"] for p in self.train_loader.dataset.positions]
        ).to(device)
        self.n_train = len(self.train_ids)
        self.pos_of = _lookup(self.train_ids, int(self.train_ids.max()) + 1)

    @torch.no_grad()
    def _features(self, loader):
        for x, y, ids in loader:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                f = self.backbone(x.to(self.device, non_blocking=True))
            yield f.float(), y.to(self.device), ids

    def train_batches(self, epoch, seed, batch_size=None):
        g = torch.Generator().manual_seed(seed * 100_003 + epoch)
        self.train_loader.generator = g
        self.train_loader.sampler.generator = g
        return self._features(self.train_loader)

    def eval_batches(self, split, batch_size=None):
        return self._features({"val": self.val_loader, "test": self.test_loader}[split])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Precompute the frozen-DINOv3 feature bank.")
    p.add_argument("--out", default=DEFAULT_BANK)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--views", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    a = p.parse_args()
    build_feature_bank(a.out, a.root, a.views, a.seed, a.batch_size, a.num_workers)
