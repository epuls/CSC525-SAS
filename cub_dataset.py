import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from indexed_dataset import IndexedDataset

DEFAULT_ROOT = "./datasets/CUB_200_2011/"


class CUB2002011Dataset(Dataset):
    """
    CUB-200-2011 classification dataset using the provided train_test_split.txt.

    Expected directory structure:
        root/
            images/
            images.txt
            image_class_labels.txt
            train_test_split.txt

    Notes:
    - CUB labels in the raw files are 1-based; this converts them to 0-based.
    - split_name may be 'train' or 'test' (the official split).
    - Returns the raw PIL image and label; transforms/ids are handled by IndexedDataset.
    """

    def __init__(self, root: str = DEFAULT_ROOT, split_name: str = "train"):
        self.root = Path(root)

        if split_name not in {"train", "test"}:
            raise ValueError(f"split_name must be 'train' or 'test', got {split_name}")

        images_file = self.root / "images.txt"
        labels_file = self.root / "image_class_labels.txt"
        split_file = self.root / "train_test_split.txt"
        images_dir = self.root / "images"

        for path in (images_file, labels_file, split_file, images_dir):
            if not path.exists():
                raise FileNotFoundError(f"Missing {path.name} at {path}. Root: {self.root}")

        id_to_path = {}
        with open(images_file, "r") as f:
            for line in f:
                image_id_str, rel_path = line.strip().split(" ", 1)
                id_to_path[int(image_id_str)] = rel_path

        id_to_label = {}
        with open(labels_file, "r") as f:
            for line in f:
                image_id_str, label_str = line.strip().split()
                id_to_label[int(image_id_str)] = int(label_str) - 1

        id_to_is_train = {}
        with open(split_file, "r") as f:
            for line in f:
                image_id_str, is_train_str = line.strip().split()
                id_to_is_train[int(image_id_str)] = int(is_train_str) == 1

        want_train = split_name == "train"
        self.samples = []
        for image_id in sorted(id_to_path):
            if id_to_is_train[image_id] != want_train:
                continue
            rel_path = id_to_path[image_id]
            self.samples.append(
                {
                    "image_id": image_id,
                    "path": images_dir / rel_path,
                    "rel_path": rel_path,
                    "label": id_to_label[image_id],
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")
        return image, sample["label"]


# --------------------------------------------------------------------------- splits / pruning
def make_val_split(root=DEFAULT_ROOT, val_frac=0.1, seed=0, cache_path=None):
    """
    Stratified (per-class) train/val holdout of the official CUB train split.

    Returns (train_ids, val_ids) as sorted lists of image_ids. The split is cached to
    `cache_path` (json) so every run in an experiment shares the identical holdout.
    """
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path) as f:
            d = json.load(f)
        if d["val_frac"] == val_frac and d["seed"] == seed:
            return d["train_ids"], d["val_ids"]

    samples = CUB2002011Dataset(root, "train").samples
    rng = np.random.default_rng(seed)
    by_class = {}
    for s in samples:
        by_class.setdefault(s["label"], []).append(s["image_id"])

    val_ids = []
    for label in sorted(by_class):
        ids = np.array(sorted(by_class[label]))
        n_val = int(round(len(ids) * val_frac))
        val_ids.extend(rng.choice(ids, size=n_val, replace=False).tolist())
    val_set = set(val_ids)
    train_ids = sorted(s["image_id"] for s in samples if s["image_id"] not in val_set)
    val_ids = sorted(val_ids)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump({"val_frac": val_frac, "seed": seed, "train_ids": train_ids, "val_ids": val_ids}, f)
    return train_ids, val_ids


def get_train_labels(root=DEFAULT_ROOT):
    """image_id -> 0-based label for the official train split."""
    return {s["image_id"]: s["label"] for s in CUB2002011Dataset(root, "train").samples}


def save_exclude_ids(path, exclude_ids, **meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({**meta, "exclude_ids": sorted(int(i) for i in exclude_ids)}, f)


def load_exclude_ids(path):
    with open(path) as f:
        return set(json.load(f)["exclude_ids"])


def random_exclude_ids(train_ids, n, seed, labels=None, match_ids=None):
    """
    Random removal of `n` ids from `train_ids`.

    If `match_ids` (e.g. the dynamics-pruned ids) and `labels` (image_id -> label) are
    given, the removed set has the same per-class counts as `match_ids`
    (capped by class size), so class imbalance is not confounded with the pruning rule.
    """
    rng = np.random.default_rng(seed)
    train_ids = sorted(int(i) for i in train_ids)
    if match_ids is None:
        return set(rng.choice(train_ids, size=n, replace=False).tolist())

    counts = {}
    for i in match_ids:
        counts[labels[i]] = counts.get(labels[i], 0) + 1
    by_class = {}
    for i in train_ids:
        by_class.setdefault(labels[i], []).append(i)
    chosen = set()
    for label, k in counts.items():
        pool = by_class.get(label, [])
        k = min(k, len(pool))
        chosen.update(rng.choice(pool, size=k, replace=False).tolist())
    return chosen


# --------------------------------------------------------------------------- datasets / loaders
def get_cub_datasets(
    root=DEFAULT_ROOT,
    transform=None,
    val_transform=None,
    val_frac=0.1,
    split_seed=0,
    split_cache=None,
    exclude_ids=None,
):
    """
    Returns (train, val, test) IndexedDatasets.

    - train: official-train minus the val holdout minus `exclude_ids` (pruning); `transform`.
    - val:   stratified holdout of official-train; `val_transform`.
    - test:  official test split; `val_transform`.
    """
    train_ids, val_ids = make_val_split(root, val_frac, split_seed, split_cache)
    if exclude_ids:
        excluded = set(int(i) for i in exclude_ids)
        unknown = excluded - set(train_ids)
        if unknown:
            raise ValueError(f"{len(unknown)} exclude_ids are not in the training split, e.g. {sorted(unknown)[:5]}")
        train_ids = [i for i in train_ids if i not in excluded]

    trainval = CUB2002011Dataset(root, "train")
    test = CUB2002011Dataset(root, "test")
    return (
        IndexedDataset(trainval, transform=transform, image_ids=train_ids),
        IndexedDataset(trainval, transform=val_transform, image_ids=val_ids),
        IndexedDataset(test, transform=val_transform),
    )


def get_cub2002011_dataloaders(
    batch_size=64,
    root=DEFAULT_ROOT,
    transform=None,
    val_transform=None,
    val_frac=0.1,
    split_seed=0,
    split_cache=None,
    exclude_ids=None,
    num_workers=4,
    pin_memory=True,
    persistent_workers=False,
):
    train_data, val_data, test_data = get_cub_datasets(
        root, transform, val_transform, val_frac, split_seed, split_cache, exclude_ids
    )
    print(f"Train size: {len(train_data)} | Val size: {len(val_data)} | Test size: {len(test_data)}")

    kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
    )
    return (
        DataLoader(train_data, shuffle=True, **kwargs),
        DataLoader(val_data, shuffle=False, **kwargs),
        DataLoader(test_data, shuffle=False, **kwargs),
    )


def get_cub2002011_class_names(path="./datasets/CUB_200_2011/classes.txt"):
    """Class names in label order (0-based)."""
    class_names_file = Path(path)
    if not class_names_file.exists():
        raise FileNotFoundError(f"Missing classes.txt at {class_names_file}")

    class_names = []
    with open(class_names_file, "r") as f:
        for line in f:
            _, class_name = line.strip().split(" ", 1)
            class_names.append(class_name)
    return class_names
