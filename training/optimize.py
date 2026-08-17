"""
Per-model hyperparameter optimization for the river segmentation models.

For each architecture in --models this runs an independent Optuna study (TPE sampler +
median pruner) at reduced epochs, then optionally retrains the best config to full length
and saves a deployable checkpoint. Results across models are written to a leaderboard CSV.

It reuses the dataset, model factory, loss, loops, and scheduler from train_river_seg.py,
so keep both files in the same folder. Nothing in the trainer needs to change.

Requires: pip install optuna

Typical use
-----------
  # Search 30 trials/model at 30 epochs, then retrain each winner for 100 epochs:
  python optimize.py --data-root path/to/train_val --models unet fpn deeplabv3plus --trials 30 --hpo-epochs 30 --final-epochs 100

  # Faster search on a subsample, fixed backbone, search only optimizer hyperparams:
  python optimize.py --data-root path/to/train_val --models unet fpn --trials 40 --hpo-epochs 25 --train-frac 0.5 --fixed-encoder resnet50

The sqlite storage makes studies resumable: rerun the same command after a crash and it
continues where it left off.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import csv
import gc
import json
from pathlib import Path
from time import perf_counter

import torch
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

# Reuse everything from the trainer (importing does not run its main()).
from train_river_seg import (
    set_seed,
    RiverDataset,
    make_loader,
    MODEL_FACTORY,
    MaskedBCEDiceLoss,
    build_scheduler,
    train_one_epoch,
    evaluate,
)
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter


# Architectures whose decoders accept the MiT (transformer) encoders.
TRANSFORMER_CAPABLE = {"unet", "unetplusplus", "manet", "linknet", "fpn", "pan", "segformer", "upernet"}
CNN_ENCODERS = ["resnet34", "resnet50", "efficientnet-b3", "se_resnext50_32x4d"]
TRANSFORMER_ENCODERS = ["mit_b1", "mit_b2"]


def parse_args():
    p = argparse.ArgumentParser(description="Per-model Optuna HPO for river segmentation.")
    p.add_argument("--data-root", type=Path, default=Path("path/to/train_val"),
                   help="Root directory containing the scene folders (same layout as train_river_seg.py).")
    p.add_argument("--models", nargs="+", default=["unet", "fpn", "deeplabv3plus"],
                   help=f"Architectures to optimize. Choices: {sorted(MODEL_FACTORY.keys())}")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Where to write checkpoints/leaderboard. Defaults to <data-root>/hpo.")
    # search budget
    p.add_argument("--trials", type=int, default=30, help="Optuna trials per model.")
    p.add_argument("--hpo-epochs", type=int, default=30, help="Epochs per trial during search.")
    p.add_argument("--final-epochs", type=int, default=0,
                   help="If >0, retrain each model's best config to this many epochs and save a checkpoint.")
    p.add_argument("--timeout", type=int, default=None, help="Optional per-study wall-clock limit (seconds).")
    # search space controls
    p.add_argument("--fixed-encoder", type=str, default=None,
                   help="If set, do not search the encoder; use this one for every trial.")
    p.add_argument("--batch-choices", type=str, default="8,12",
                   help="Comma-separated batch sizes to search over.")
    # data / runtime
    p.add_argument("--img-size", type=int, default=512, help="Fixed during HPO so datasets can be cached.")
    p.add_argument("--train-frac", type=float, default=1.0,
                   help="Fraction of training tiles to use during search (final retrain always uses all).")
    p.add_argument("--no-aug", dest="aug", action="store_false", help="Disable augmentation.")
    p.set_defaults(aug=True)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)
    return p.parse_args()


def encoder_candidates(model_name, fixed_encoder):
    if fixed_encoder:
        return [fixed_encoder]
    enc = list(CNN_ENCODERS)
    if model_name in TRANSFORMER_CAPABLE:
        enc += TRANSFORMER_ENCODERS
    return enc


def sample_config(trial, model_name, args):
    cfg = {
        "model": model_name,
        "encoder": args.fixed_encoder or trial.suggest_categorical(
            "encoder", encoder_candidates(model_name, args.fixed_encoder)
        ),
        "encoder_weights": "imagenet",
        "lr": trial.suggest_float("lr", 1e-5, 3e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [int(b) for b in args.batch_choices.split(",")]),
        "scheduler": trial.suggest_categorical("scheduler", ["cosine", "onecycle"]),
    }
    cfg["warmup_epochs"] = trial.suggest_int("warmup_epochs", 0, 3) if cfg["scheduler"] == "cosine" else 0
    return cfg


def train_once(cfg, device, datasets, amp_enabled, num_workers, seed,
               trial=None, epochs=30, save_path=None, log_dir=None):
    """Train one configuration. Returns best val Dice.

    If `trial` is given, reports val Dice each epoch and prunes weak trials.
    If `save_path` is given, saves the best checkpoint (used for final retraining).
    """
    train_ds, val_ds = datasets

    # Reseed per run so configurations differ only by their hyperparameters.
    set_seed(seed, deterministic=False)
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = make_loader(train_ds, cfg["batch_size"], True, num_workers, generator)
    val_loader = make_loader(val_ds, cfg["batch_size"], False, num_workers, generator)

    weights = "imagenet" if cfg["encoder_weights"] == "imagenet" else None
    model = MODEL_FACTORY[cfg["model"]](
        encoder_name=cfg["encoder"], encoder_weights=weights, in_channels=3, classes=1
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    loss_fn = MaskedBCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    steps_per_epoch = max(1, len(train_loader))
    scheduler, sched_mode = build_scheduler(
        optimizer, cfg["scheduler"], epochs, steps_per_epoch, cfg["warmup_epochs"], cfg["lr"]
    )

    writer = None
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))

    best_dice = -1.0
    global_step = 0
    preview_count = 4 if save_path is not None else 0  # skip preview rendering during search

    try:
        for epoch in range(1, epochs + 1):
            tm = train_one_epoch(
                model, train_loader, optimizer, loss_fn, device, amp_enabled, scaler,
                writer, global_step, epoch, epochs, 50, scheduler, sched_mode == "step",
            )
            global_step = tm.pop("global_step")

            vm = evaluate(model, val_loader, loss_fn, device, amp_enabled,
                          threshold=0.5, preview_count=preview_count)

            if sched_mode == "epoch":
                scheduler.step()
            elif sched_mode == "plateau":
                scheduler.step(vm["val_dice"])

            val_dice = vm["val_dice"]
            if writer is not None:
                writer.add_scalar("epoch/val_dice", val_dice, epoch)
                writer.add_scalar("epoch/val_iou", vm["val_iou"], epoch)
                writer.add_scalar("epoch/lr", optimizer.param_groups[0]["lr"], epoch)
                if vm["preview_grid"] is not None:
                    writer.add_image("val/previews", vm["preview_grid"], epoch)

            if val_dice > best_dice:
                best_dice = val_dice
                if save_path is not None:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "epoch": epoch,
                            "val_dice": val_dice,
                            "model_name": cfg["model"],
                            "encoder": cfg["encoder"],
                            "config": cfg,
                            "val_metrics": {k: v for k, v in vm.items() if k != "preview_grid"},
                        },
                        save_path,
                    )

            if trial is not None:
                trial.report(val_dice, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
    finally:
        if writer is not None:
            writer.close()

    return best_dice


def make_objective(model_name, args, datasets_hpo, device, amp_enabled):
    def objective(trial):
        cfg = sample_config(trial, model_name, args)
        try:
            return train_once(
                cfg, device, datasets_hpo, amp_enabled, args.num_workers, args.seed,
                trial=trial, epochs=args.hpo_epochs,
            )
        except RuntimeError as e:
            # Treat CUDA OOM (e.g. big encoder + big batch) as a pruned trial, not a crash.
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                gc.collect()
                raise optuna.TrialPruned()
            raise
    return objective


def build_datasets(args):
    val_ds = RiverDataset(args.data_root, "val", args.img_size, use_aug=args.aug)
    train_full = RiverDataset(args.data_root, "train", args.img_size, use_aug=args.aug)

    if args.train_frac < 1.0:
        n = len(train_full)
        k = max(1, int(round(args.train_frac * n)))
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.randperm(n, generator=g)[:k].tolist()
        train_hpo = Subset(train_full, idx)
        print(f"HPO uses {k}/{n} training tiles ({args.train_frac:.0%}).")
    else:
        train_hpo = train_full

    return (train_hpo, val_ds), (train_full, val_ds)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    out_dir = args.out_dir or (args.data_root / "hpo")
    out_dir.mkdir(parents=True, exist_ok=True)

    unknown = [m for m in args.models if m not in MODEL_FACTORY]
    if unknown:
        raise SystemExit(f"Unknown model(s) {unknown}. Available: {sorted(MODEL_FACTORY.keys())}")

    set_seed(args.seed, deterministic=False)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"Device: {device} | AMP: {amp_enabled} | models: {args.models}")
    datasets_hpo, datasets_full = build_datasets(args)

    storage = f"sqlite:///{(out_dir / 'studies.db').as_posix()}"
    leaderboard = []

    for model_name in args.models:
        print("\n" + "=" * 70)
        print(f"HPO for: {model_name}  ({args.trials} trials x {args.hpo_epochs} epochs)")
        print("=" * 70)

        study = optuna.create_study(
            study_name=model_name,
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=TPESampler(seed=args.seed),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5),
        )

        t0 = perf_counter()
        study.optimize(
            make_objective(model_name, args, datasets_hpo, device, amp_enabled),
            n_trials=args.trials,
            timeout=args.timeout,
            gc_after_trial=True,
        )
        search_seconds = perf_counter() - t0

        best = study.best_trial
        best_params = dict(best.params)
        print(f"[{model_name}] best search Dice={best.value:.4f}  params={best_params}")

        # Persist best params per model.
        (out_dir / f"{model_name}_best_params.json").write_text(
            json.dumps({"value": best.value, "params": best_params}, indent=2)
        )

        final_dice = None
        ckpt_path = None
        if args.final_epochs > 0:
            print(f"[{model_name}] retraining best config for {args.final_epochs} epochs on full train set ...")
            cfg = {
                "model": model_name,
                "encoder": args.fixed_encoder or best_params["encoder"],
                "encoder_weights": "imagenet",
                "lr": best_params["lr"],
                "weight_decay": best_params["weight_decay"],
                "batch_size": best_params["batch_size"],
                "scheduler": best_params["scheduler"],
                "warmup_epochs": best_params.get("warmup_epochs", 0),
            }
            ckpt_path = out_dir / f"{model_name}_{cfg['encoder']}_final.pth"
            log_dir = out_dir / f"{model_name}_{cfg['encoder']}_final_runs"
            final_dice = train_once(
                cfg, device, datasets_full, amp_enabled, args.num_workers, args.seed,
                trial=None, epochs=args.final_epochs, save_path=ckpt_path, log_dir=log_dir,
            )
            print(f"[{model_name}] final Dice={final_dice:.4f}  checkpoint={ckpt_path}")

        leaderboard.append({
            "model": model_name,
            "encoder": args.fixed_encoder or best_params.get("encoder"),
            "search_dice": round(best.value, 4),
            "final_dice": round(final_dice, 4) if final_dice is not None else "",
            "lr": best_params["lr"],
            "weight_decay": best_params["weight_decay"],
            "batch_size": best_params["batch_size"],
            "scheduler": best_params["scheduler"],
            "warmup_epochs": best_params.get("warmup_epochs", 0),
            "n_trials": len(study.trials),
            "search_seconds": round(search_seconds, 1),
            "checkpoint": str(ckpt_path) if ckpt_path else "",
        })

    # Write leaderboard sorted by the most meaningful available metric.
    leaderboard.sort(key=lambda r: (r["final_dice"] if r["final_dice"] != "" else r["search_dice"]), reverse=True)
    lb_path = out_dir / "leaderboard.csv"
    with open(lb_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(leaderboard[0].keys()))
        writer.writeheader()
        writer.writerows(leaderboard)

    print("\n" + "=" * 70)
    print("Done. Leaderboard:")
    for r in leaderboard:
        print(f"  {r['model']:<14} enc={r['encoder']:<18} "
              f"search={r['search_dice']} final={r['final_dice']}")
    print(f"\nLeaderboard CSV: {lb_path}")
    print(f"Best-params JSON + checkpoints in: {out_dir}")
    print(f"Resumable Optuna storage: {storage}")


if __name__ == "__main__":
    main()
