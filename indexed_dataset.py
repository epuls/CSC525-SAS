from torch.utils.data import Dataset


class IndexedDataset(Dataset):
    """
    Wraps a dataset exposing `.samples` (list of dicts with `image_id`) and returns
    `(x, y, image_id)`. `image_id` is the stable dataset-level id, so per-sample
    statistics stay aligned across runs and across pruned subsets.

    `image_ids` optionally restricts the wrapper to a subset (order of the underlying
    dataset is preserved).
    """

    def __init__(self, dataset, transform=None, image_ids=None):
        self.dataset = dataset
        self.transform = transform
        if image_ids is None:
            self.positions = list(range(len(dataset)))
        else:
            keep = set(int(i) for i in image_ids)
            self.positions = [i for i, s in enumerate(dataset.samples) if s["image_id"] in keep]
            missing = keep - {dataset.samples[i]["image_id"] for i in self.positions}
            if missing:
                raise ValueError(f"{len(missing)} image_ids are not in this split, e.g. {sorted(missing)[:5]}")

    @property
    def image_ids(self):
        return [self.dataset.samples[i]["image_id"] for i in self.positions]

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        pos = self.positions[index]
        x, y = self.dataset[pos]
        if self.transform is not None:
            x = self.transform(x)
        return x, y, self.dataset.samples[pos]["image_id"]
