"""
Orchestrates the pruning experiment:

  score     baseline runs (seeds score_seed_start..) with per-sample, per-epoch recording
  prune     per-sample statistics -> difficulty ranking -> dynamics-pruned sets (top 1/2/5%)
            and, for every level, one random (optionally class-matched) removal set per seed
  retrain   fresh seeds (eval_seed_start..) for: baseline, dynamics_{pct}, random_{pct}
  summarise one row per run + paired comparisons (results/summary.csv, results/paired.csv)
  export    concatenated score-run dynamics as one CSV for SAS (results/score_per_sample.csv)

Evaluation seeds are disjoint from scoring seeds so the pruned sets are not selected using the
trajectories they are later compared on. Random-arm run i removes its own random subset (seed
1000*pct + i), so between-run variance also reflects subset-to-subset variation, which is what
the 20 dynamics-pruned runs (one fixed subset) cannot show.
"""
import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from cub_dataset import get_train_labels, make_val_split, random_exclude_ids, save_exclude_ids
from features import DEFAULT_BANK, load_bank
from train import TrainConfig, train_run

RANK_COLUMNS = ["mean_loss", "late_mean_loss", "error_rate", "forgetting_count", "epoch_stable"]


# --------------------------------------------------------------------------- per-sample statistics
def run_sample_stats(df: pd.DataFrame, late_frac: float = 0.25) -> pd.DataFrame:
    """Per-sample statistics from one run's long-format dynamics (columns: epoch, image_id, correct, loss, p_true, margin)."""
    df = df.sort_values(["image_id", "epoch"])
    ids = df["image_id"].unique()
    n_epochs = df["epoch"].nunique()
    shape = (len(ids), n_epochs)
    correct = df["correct"].to_numpy().reshape(shape).astype(bool)
    loss, p_true, margin = (df[c].to_numpy().reshape(shape) for c in ("loss", "p_true", "margin"))

    late = max(1, math.ceil(n_epochs * late_frac))
    forgetting = (correct[:, :-1] & ~correct[:, 1:]).sum(1)
    first_learned = np.where(correct.any(1), correct.argmax(1) + 1, n_epochs + 1)
    # first epoch after which the sample stays correct (n_epochs + 1 if it is wrong at the end)
    wrong = ~correct
    last_wrong = np.where(wrong.any(1), n_epochs - 1 - wrong[:, ::-1].argmax(1) + 1, 0)
    epoch_stable = np.where(correct[:, -1], last_wrong + 1, n_epochs + 1)

    return pd.DataFrame({
        "image_id": ids,
        "mean_loss": loss.mean(1),
        "late_mean_loss": loss[:, -late:].mean(1),
        "correct_rate": correct.mean(1),
        "error_rate": 1 - correct.mean(1),
        "mean_confidence": p_true.mean(1),
        "confidence_sd": p_true.std(1),
        "mean_margin": margin.mean(1),
        "forgetting_count": forgetting,
        "epoch_first_learned": first_learned,
        "epoch_stable": epoch_stable,
    })


def aggregate_sample_stats(per_run: list, labels: dict) -> pd.DataFrame:
    """Average the per-run statistics over seeds."""
    stacked = pd.concat(per_run)
    out = stacked.groupby("image_id").mean().reset_index()
    out.insert(1, "label", out["image_id"].map(labels))
    out["n_runs"] = len(per_run)
    # composite difficulty: mean percentile rank of the chosen statistics (higher = harder)
    out["difficulty"] = out[RANK_COLUMNS].rank(pct=True).mean(1)
    return out


# --------------------------------------------------------------------------- stages
class Experiment:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.workdir)
        self.runs, self.pruning, self.results = self.work / "runs", self.work / "pruning", self.work / "results"
        self.score_seeds = [args.score_seed_start + i for i in range(args.n_seeds)]
        self.eval_seeds = [args.eval_seed_start + i for i in range(args.n_seeds)]
        self._bank = None

    @property
    def bank(self):
        if self._bank is None and self.args.mode == "cached":
            self._bank = load_bank(self.args.bank)
        return self._bank

    def cfg(self, name, seed, **kw):
        a = self.args
        return TrainConfig(
            run_name=name, out_dir=str(self.runs), seed=seed, epochs=a.epochs, batch_size=a.batch_size,
            lr=a.lr, mode=a.mode, bank_path=a.bank, val_frac=a.val_frac, split_seed=a.split_seed,
            num_workers=a.num_workers, **kw,
        )

    def _train(self, cfg):
        final = train_run(cfg, bank=self.bank)
        print(f"{cfg.run_name}: val {final['last_val_top1']:.4f}"
              f" test {final.get('last_test_top1', float('nan')):.4f}", flush=True)
        return final

    def score(self):
        for seed in self.score_seeds:
            self._train(self.cfg(f"score/s{seed}", seed, record_samples=True, record_clean=self.args.record_clean))

    def _score_stats(self):
        per_run = []
        for seed in self.score_seeds:
            path = self.runs / "score" / f"s{seed}" / "per_sample.csv"
            per_run.append(run_sample_stats(pd.read_csv(path, usecols=["epoch", "image_id", "correct", "loss", "p_true", "margin"])))
        return aggregate_sample_stats(per_run, get_train_labels(self.args.root))

    def prune(self):
        a = self.args
        self.results.mkdir(parents=True, exist_ok=True)
        if a.ranking_csv:
            ranking = pd.read_csv(a.ranking_csv)  # image_id, score (higher = harder), e.g. exported from SAS
            ranking = ranking.rename(columns={a.ranking_score_column: "score"})[["image_id", "score"]]
        else:
            stats = self._score_stats()
            stats.to_csv(self.results / "sample_stats.csv", index=False)
            ranking = stats[["image_id", "difficulty"]].rename(columns={"difficulty": "score"})

        train_ids, _ = make_val_split(a.root, a.val_frac, a.split_seed, f"./splits/val_frac{a.val_frac}_seed{a.split_seed}.json")
        ranking = ranking[ranking["image_id"].isin(set(train_ids))].sort_values("score", ascending=False, kind="stable")
        labels = get_train_labels(a.root)

        for pct in a.levels:
            n = int(round(len(train_ids) * pct / 100))
            dyn = ranking["image_id"].head(n).tolist()
            save_exclude_ids(self.pruning / f"dynamics_{pct}.json", dyn, arm="dynamics", pct=pct, n=n)
            for i in range(a.n_seeds):
                rnd = random_exclude_ids(train_ids, n, 1000 * pct + i, labels=labels,
                                         match_ids=dyn if a.class_matched else None)
                save_exclude_ids(self.pruning / f"random_{pct}_s{i}.json", rnd, arm="random", pct=pct, n=len(rnd),
                                 subset_seed=1000 * pct + i, class_matched=a.class_matched)
            print(f"pruned sets for {pct}% ({n} images) written to {self.pruning}")

    def retrain(self):
        a = self.args
        for i, seed in enumerate(self.eval_seeds):
            self._train(self.cfg(f"baseline/s{seed}", seed, record_samples=a.record_retrain))
            for pct in a.levels:
                self._train(self.cfg(f"dynamics_{pct}/s{seed}", seed, record_samples=a.record_retrain,
                                     exclude_path=str(self.pruning / f"dynamics_{pct}.json")))
                self._train(self.cfg(f"random_{pct}/s{seed}", seed, record_samples=a.record_retrain,
                                     exclude_path=str(self.pruning / f"random_{pct}_s{i}.json")))

    def export(self):
        self.results.mkdir(parents=True, exist_ok=True)
        out = self.results / "score_per_sample.csv"
        out.unlink(missing_ok=True)
        for k, seed in enumerate(self.score_seeds):
            chunk = pd.read_csv(self.runs / "score" / f"s{seed}" / "per_sample.csv")
            chunk.to_csv(out, mode="a", header=k == 0, index=False)
        print(f"wrote {out}")

    def summarise(self):
        rows = []
        for path in sorted(self.runs.glob("*/s*/final.json")):
            with open(path) as f:
                d = json.load(f)
            arm = path.parent.parent.name
            kind, _, pct = arm.partition("_")
            rows.append({
                "arm": arm, "method": kind, "pct": int(pct) if pct.isdigit() else 0, "seed": d["seed"],
                **{k: d.get(k) for k in ("n_train", "n_excluded", "last_val_top1", "last_val_top5", "best_val_top1",
                                         "best_epoch", "last_test_top1", "best_test_top1")},
            })
        summary = pd.DataFrame(rows)
        self.results.mkdir(parents=True, exist_ok=True)
        summary.to_csv(self.results / "summary.csv", index=False)

        base = summary[summary["arm"] == "baseline"].set_index("seed")
        paired = []
        for arm, grp in summary[summary["method"].isin(["dynamics", "random"])].groupby("arm"):
            grp = grp.set_index("seed")
            for metric in ("last_val_top1", "last_test_top1"):
                diff = (grp[metric] - base[metric]).dropna()
                paired.append({"arm": arm, "metric": metric, "n": len(diff), "mean_diff_vs_baseline": diff.mean(),
                               "sd_diff": diff.std(ddof=1), **_paired_t(diff)})
        paired = pd.DataFrame(paired)
        paired.to_csv(self.results / "paired.csv", index=False)
        if not summary.empty:
            print(summary.groupby("arm")[["last_val_top1", "last_test_top1"]].agg(["mean", "std"]).round(4))
        if not paired.empty:
            print(paired.round(4).to_string(index=False))


def _paired_t(diff: pd.Series) -> dict:
    n = len(diff)
    if n < 2 or diff.std(ddof=1) == 0:
        return {"t": np.nan, "p_value": np.nan}
    t = diff.mean() / (diff.std(ddof=1) / np.sqrt(n))
    try:
        from scipy import stats
        return {"t": t, "p_value": 2 * stats.t.sf(abs(t), n - 1)}
    except ImportError:
        return {"t": t, "p_value": np.nan}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["score", "prune", "retrain", "summarise", "export", "all"])
    p.add_argument("--workdir", default=".")
    p.add_argument("--mode", choices=["cached", "online"], default="cached")
    p.add_argument("--bank", default=DEFAULT_BANK)
    p.add_argument("--root", default="./datasets/CUB_200_2011/")
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--score-seed-start", type=int, default=0)
    p.add_argument("--eval-seed-start", type=int, default=100)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 5])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-class-matched", dest="class_matched", action="store_false",
                   help="Random sets ignore the per-class counts of the dynamics-pruned set.")
    p.add_argument("--record-clean", action="store_true", help="Also record an eval-mode pass during scoring runs.")
    p.add_argument("--record-retrain", action="store_true", help="Record per-sample dynamics in retrain runs too.")
    p.add_argument("--ranking-csv", default=None, help="Use an external (e.g. SAS) ranking: image_id + score.")
    p.add_argument("--ranking-score-column", default="score")
    return p.parse_args()


def main():
    args = parse_args()
    exp = Experiment(args)
    stages = ["score", "prune", "retrain", "summarise"] if args.stage == "all" else [args.stage]
    for stage in stages:
        getattr(exp, stage)()


if __name__ == "__main__":
    main()
