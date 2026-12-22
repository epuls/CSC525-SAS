import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cub_dataset import DEFAULT_ROOT, load_exclude_ids, make_val_split
from dinov3_classifier import FEATURE_DIM, build_classifier
from eval import evaluate, load_head
from features import DEFAULT_BANK, CachedSource, OnlineSource, load_bank


@dataclass
class TrainConfig:
    run_name: str = "run"
    out_dir: str = "./runs"
    seed: int = 0
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    warmup_epochs: int = 5
    eta_min: float = 1e-6
    hidden_dim: int = 512
    dropout: float = 0.5
    num_classes: int = 200
    mode: str = "cached"  # "cached" (precomputed feature bank) | "online" (backbone on augmented images)
    bank_path: str = DEFAULT_BANK
    root: str = DEFAULT_ROOT
    val_frac: float = 0.1
    split_seed: int = 0
    exclude_path: Optional[str] = None  # json of image_ids removed from the training set (pruning)
    record_samples: bool = True  # per-sample, per-epoch dynamics (per_sample.csv)
    record_clean: bool = False  # also record an eval-mode, un-augmented pass each epoch (cached mode only)
    eval_test: bool = True
    ckpt_every: int = 5
    num_workers: int = 4


def lr_at(cfg: TrainConfig, epoch: int) -> float:
    """Linear warmup then cosine decay to eta_min; a pure function of the epoch so resume is exact."""
    if epoch < cfg.warmup_epochs:
        return cfg.lr * (epoch + 1) / cfg.warmup_epochs
    t = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
    return cfg.eta_min + 0.5 * (cfg.lr - cfg.eta_min) * (1 + math.cos(math.pi * t))


def _arch(cfg: TrainConfig) -> dict:
    return {"in_dim": FEATURE_DIM, "hidden_dim": cfg.hidden_dim, "num_classes": cfg.num_classes,
            "dropout": cfg.dropout}


def save_head_checkpoint(path, head, cfg, epoch, **extra):
    """Only the classifier layers (+ metadata) are stored; the frozen backbone is never checkpointed."""
    torch.save({"classifier": head.state_dict(), "arch": _arch(cfg), "config": asdict(cfg),
                "epoch": epoch, **extra}, path)


def _batch_stats(logits, y):
    ce = F.cross_entropy(logits, y, reduction="none")
    p_true = logits.softmax(1).gather(1, y[:, None])[:, 0]
    true_logit = logits.gather(1, y[:, None])[:, 0]
    margin = true_logit - logits.scatter(1, y[:, None], float("-inf")).max(1).values
    return ce, p_true, margin, logits.argmax(1) == y


def _new_records(epochs, n, device):
    return {
        "correct": torch.zeros(epochs, n, dtype=torch.uint8, device=device),
        "loss": torch.zeros(epochs, n, device=device),
        "p_true": torch.zeros(epochs, n, device=device),
        "margin": torch.zeros(epochs, n, device=device),
    }


def _records_frame(cfg, source, records, epochs_done, prefix=""):
    n = source.n_train
    arrays = {k: v[:epochs_done].cpu().numpy().reshape(-1) for k, v in records.items()}
    return pd.DataFrame({f"{prefix}{k}": a for k, a in arrays.items()}), n


def train_run(cfg: TrainConfig, bank=None, exclude_ids=None, device=None):
    """
    Train the classifier head for one run and write everything under `{out_dir}/{run_name}/`:
      metrics.csv    per-epoch train/val metrics
      per_sample.csv per-sample, per-epoch dynamics (optional)
      best.pt/last.pt head-only checkpoints (last.pt also holds optimizer state for resuming)
      final.json     summary incl. val/test accuracy (last epoch and best-val epoch)
    A finished run (final.json present) is returned as-is; an interrupted run resumes from last.pt.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.out_dir) / cfg.run_name
    final_path = run_dir / "final.json"
    if final_path.exists():
        with open(final_path) as f:
            return json.load(f)
    run_dir.mkdir(parents=True, exist_ok=True)

    if exclude_ids is None and cfg.exclude_path:
        exclude_ids = load_exclude_ids(cfg.exclude_path)
    exclude_ids = set(int(i) for i in exclude_ids) if exclude_ids else set()

    split_cache = f"./splits/val_frac{cfg.val_frac}_seed{cfg.split_seed}.json"
    train_ids, val_ids = make_val_split(cfg.root, cfg.val_frac, cfg.split_seed, split_cache)
    unknown = exclude_ids - set(train_ids)
    if unknown:
        raise ValueError(f"{len(unknown)} exclude_ids are not in the training split, e.g. {sorted(unknown)[:5]}")
    kept_ids = [i for i in train_ids if i not in exclude_ids]

    if cfg.mode == "cached":
        source = CachedSource(bank if bank is not None else load_bank(cfg.bank_path), kept_ids, val_ids, device)
    elif cfg.mode == "online":
        if cfg.record_clean:
            raise ValueError("record_clean is only supported in cached mode.")
        source = OnlineSource(exclude_ids, cfg.root, cfg.val_frac, cfg.split_seed, split_cache,
                              cfg.batch_size, cfg.num_workers, device)
    else:
        raise ValueError(f"mode must be 'cached' or 'online', got {cfg.mode}")

    torch.manual_seed(cfg.seed)
    head = build_classifier(FEATURE_DIM, cfg.hidden_dim, cfg.num_classes, cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    records = _new_records(cfg.epochs, source.n_train, device) if cfg.record_samples else None
    clean_records = _new_records(cfg.epochs, source.n_train, device) if cfg.record_samples and cfg.record_clean else None
    metrics, best = [], {"val_top1": -1.0, "epoch": -1}
    start_epoch = 0

    last_path, best_path, partial_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "records_partial.pt"
    if last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        head.load_state_dict(ckpt["classifier"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, metrics, best = ckpt["epoch"] + 1, ckpt["metrics"], ckpt["best"]
        if records is not None and partial_path.exists():
            part = torch.load(partial_path, map_location=device, weights_only=True)
            records, clean_records = part["records"], part["clean_records"]
        print(f"[{cfg.run_name}] resuming from epoch {start_epoch}")

    t0 = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        lr = lr_at(cfg, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        torch.manual_seed(cfg.seed * 100_003 + epoch + 1)  # dropout / any GPU RNG: deterministic per epoch
        head.train()

        loss_sum, correct_sum, seen = 0.0, 0, 0
        for feats, y, ids in source.train_batches(epoch, cfg.seed, cfg.batch_size):
            logits = head(feats)
            loss = F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                ce, p_true, margin, correct = _batch_stats(logits.detach(), y)
                loss_sum += ce.sum().item()
                correct_sum += correct.sum().item()
                seen += len(y)
                if records is not None:
                    pos = source.pos_of[ids].to(device)
                    records["correct"][epoch, pos] = correct.to(torch.uint8)
                    records["loss"][epoch, pos] = ce
                    records["p_true"][epoch, pos] = p_true
                    records["margin"][epoch, pos] = margin

        if clean_records is not None:
            res = evaluate(head, source.eval_batches("train_clean"), cfg.num_classes, device, return_samples=True)
            s = res["samples"]
            pos = source.pos_of[torch.as_tensor(s["image_id"])].to(device)
            clean_records["correct"][epoch, pos] = torch.as_tensor(s["correct"], device=device).to(torch.uint8)
            for k in ("loss", "p_true", "margin"):
                clean_records[k][epoch, pos] = torch.as_tensor(s[k], device=device)

        val = evaluate(head, source.eval_batches("val"), cfg.num_classes, device)
        metrics.append({
            "epoch": epoch + 1, "lr": lr, "train_loss": loss_sum / seen, "train_top1": correct_sum / seen,
            "val_loss": val["loss"], "val_top1": val["top1"], "val_top5": val["top5"],
        })
        if val["top1"] > best["val_top1"]:
            best = {"val_top1": val["top1"], "epoch": epoch + 1}
            save_head_checkpoint(best_path, head, cfg, epoch + 1, val_top1=val["top1"])

        if (epoch + 1) % cfg.ckpt_every == 0 or epoch + 1 == cfg.epochs:
            save_head_checkpoint(last_path, head, cfg, epoch, optimizer=optimizer.state_dict(),
                                 metrics=metrics, best=best)
            if records is not None:
                torch.save({"records": records, "clean_records": clean_records}, partial_path)

    pd.DataFrame(metrics).to_csv(run_dir / "metrics.csv", index=False)

    if records is not None:
        frame, n = _records_frame(cfg, source, records, cfg.epochs)
        frame.insert(0, "image_id", np.tile(source.train_ids.numpy(), cfg.epochs))
        frame.insert(0, "epoch", np.repeat(np.arange(1, cfg.epochs + 1), n))
        frame.insert(0, "seed", cfg.seed)
        frame.insert(0, "run", cfg.run_name)
        frame.insert(4, "label", np.tile(source.train_labels.cpu().numpy(), cfg.epochs))
        if clean_records is not None:
            clean_frame, _ = _records_frame(cfg, source, clean_records, cfg.epochs, prefix="clean_")
            frame = pd.concat([frame, clean_frame], axis=1)
        frame.to_csv(run_dir / "per_sample.csv", index=False, float_format="%.6g")

    final = {
        "run": cfg.run_name, "seed": cfg.seed, "n_train": source.n_train, "n_excluded": len(exclude_ids),
        "exclude_path": cfg.exclude_path, "epochs": cfg.epochs, "mode": cfg.mode,
        "last_val_top1": metrics[-1]["val_top1"], "last_val_top5": metrics[-1]["val_top5"],
        "last_val_loss": metrics[-1]["val_loss"], "best_val_top1": best["val_top1"], "best_epoch": best["epoch"],
        "train_seconds": time.time() - t0,
    }
    if cfg.eval_test:
        final["last_test_top1"] = evaluate(head, source.eval_batches("test"), cfg.num_classes, device)["top1"]
        best_head, _ = load_head(best_path, device)
        final["best_test_top1"] = evaluate(best_head, source.eval_batches("test"), cfg.num_classes, device)["top1"]
    final["config"] = asdict(cfg)
    with open(final_path, "w") as f:
        json.dump(final, f, indent=2)

    partial_path.unlink(missing_ok=True)  # per_sample.csv supersedes the resume buffer
    return final


def main():
    p = argparse.ArgumentParser(description="Train one classifier head on frozen DINOv3 features.")
    for fld in fields(TrainConfig):
        default = fld.default
        if isinstance(default, bool):
            kind = lambda s: s.lower() in ("1", "true", "yes")
        else:
            kind = str if default is None else type(default)
        p.add_argument(f"--{fld.name.replace('_', '-')}", type=kind, default=default)
    args = p.parse_args()
    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    final = train_run(cfg)
    print(json.dumps({k: v for k, v in final.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
