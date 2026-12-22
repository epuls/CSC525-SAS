import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(classifier, batches, num_classes=200, device="cuda", return_samples=False):
    """
    Evaluate a classifier head on an iterable of (features, labels, image_ids) batches.

    Returns dict with loss (unsmoothed CE), top1, top5, n, per_class_acc (list, NaN for
    classes absent from the split). With return_samples=True also returns per-sample
    arrays (image_id, label, pred, correct, loss, p_true, margin).
    """
    was_training = classifier.training
    classifier.eval()

    losses, correct, top5, labels, preds, p_true, margins, ids = ([] for _ in range(8))
    for feats, y, image_ids in batches:
        feats, y = feats.to(device), y.to(device)
        logits = classifier(feats)
        losses.append(F.cross_entropy(logits, y, reduction="none"))
        pred = logits.argmax(1)
        correct.append(pred == y)
        top5.append((logits.topk(min(5, logits.shape[1]), dim=1).indices == y[:, None]).any(1))
        labels.append(y)
        preds.append(pred)
        p_true.append(logits.softmax(1).gather(1, y[:, None])[:, 0])
        true_logit = logits.gather(1, y[:, None])[:, 0]
        margins.append(true_logit - logits.scatter(1, y[:, None], float("-inf")).max(1).values)
        ids.append(torch.as_tensor(image_ids))

    classifier.train(was_training)

    loss, correct, top5 = torch.cat(losses), torch.cat(correct), torch.cat(top5)
    labels = torch.cat(labels)
    per_class = [
        correct[labels == c].float().mean().item() if (labels == c).any() else float("nan")
        for c in range(num_classes)
    ]
    out = {
        "loss": loss.mean().item(),
        "top1": correct.float().mean().item(),
        "top5": top5.float().mean().item(),
        "n": int(labels.numel()),
        "per_class_acc": per_class,
    }
    if return_samples:
        out["samples"] = {
            "image_id": torch.cat(ids).cpu().numpy(),
            "label": labels.cpu().numpy(),
            "pred": torch.cat(preds).cpu().numpy(),
            "correct": correct.cpu().numpy(),
            "loss": loss.cpu().numpy(),
            "p_true": torch.cat(p_true).cpu().numpy(),
            "margin": torch.cat(margins).cpu().numpy(),
        }
    return out


def load_head(checkpoint_path, device="cuda"):
    """Rebuild the classifier head from a head-only checkpoint written by train.py."""
    from dinov3_classifier import build_classifier

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    head = build_classifier(arch["in_dim"], arch["hidden_dim"], arch["num_classes"], arch["dropout"]).to(device)
    head.load_state_dict(ckpt["classifier"])
    return head.eval(), ckpt


def main():
    from features import CachedSource, load_bank
    from cub_dataset import make_val_split

    p = argparse.ArgumentParser(description="Evaluate a saved classifier-head checkpoint.")
    p.add_argument("checkpoint")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--bank", default="./features/cub_dinov3_vits16.pt")
    p.add_argument("--root", default="./datasets/CUB_200_2011/")
    p.add_argument("--out", default=None, help="Optional json path for the results (incl. per-class accuracy).")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    head, ckpt = load_head(args.checkpoint, device)
    cfg = ckpt["config"]
    train_ids, val_ids = make_val_split(args.root, cfg["val_frac"], cfg["split_seed"])
    source = CachedSource(load_bank(args.bank), train_ids[:1], val_ids, device)
    res = evaluate(head, source.eval_batches(args.split), ckpt["arch"]["num_classes"], device)
    print(f"{args.split}: top1={res['top1']:.4f} top5={res['top5']:.4f} loss={res['loss']:.4f} n={res['n']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({k: (np.nan_to_num(v, nan=-1).tolist() if k == "per_class_acc" else v) for k, v in res.items()}, f)


if __name__ == "__main__":
    main()
