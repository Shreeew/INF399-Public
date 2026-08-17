"""
Train a binary river/water segmentation model on the river tiles.

This single script replaces four near-identical trainers (U-Net, U-Net+transformer,
DeepLabV3+, FPN). Pick the architecture with --model and the backbone with --encoder so
every run shares the exact same training config, which is what makes a model comparison fair.

Highlights:
  * Albumentations augmentation pipeline (geometric + photometric) aimed at the stated
    challenges: shading, surface reflectance, varying water/ground colour, wet land, seasons.
  * Proper ImageNet normalization (mean/std), so ImageNet-pretrained encoders see the
    distribution they were trained on.
  * Learning-rate scheduler (cosine / plateau / onecycle / none) with optional warmup.
  * Full seeding (python / numpy / torch / cuda) + seeded DataLoader workers for repeatable runs.
  * Optional early stopping.

Expected data layout:
  <data-root>/<scene>/tiles_<split>_*/img_png/*.png
  <data-root>/<scene>/tiles_<split>_*/lbl_png/*.png   (0=land, 1=water, 255=ignore)

Example:
  python train_river_seg.py --data-root path/to/train_val --model deeplabv3plus --encoder resnet50 --epochs 100
  python train_river_seg.py --data-root path/to/train_val --model unet --encoder mit_b2 --scheduler cosine --warmup-epochs 3
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import random

import numpy as np
from PIL import Image
import cv2

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
    ReduceLROnPlateau,
    OneCycleLR,
)
from torchvision.utils import make_grid

from tqdm import tqdm
import segmentation_models_pytorch as smp

import albumentations as A
from albumentations.pytorch import ToTensorV2


IGNORE_INDEX = 255
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Albumentations changed several fill-parameter names in the 2.0 release.
# Detect the major version once so geometric transforms fill borders correctly
# on BOTH 1.x and 2.x without crashing.
_ALB_MAJOR = int(A.__version__.split(".")[0])

# smp architectures available via --model. Segformer/UPerNet only exist on newer smp,
# so they are added conditionally.
MODEL_FACTORY = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "manet": smp.MAnet,
    "linknet": smp.Linknet,
    "fpn": smp.FPN,
    "pspnet": smp.PSPNet,
    "pan": smp.PAN,
    "deeplabv3": smp.DeepLabV3,
    "deeplabv3plus": smp.DeepLabV3Plus,
}
for _opt_name, _opt_attr in (("segformer", "Segformer"), ("upernet", "UPerNet")):
    if hasattr(smp, _opt_attr):
        MODEL_FACTORY[_opt_name] = getattr(smp, _opt_attr)


def parse_args():
    parser = ArgumentParser(
        description="Train a binary river segmentation model on tiles (Albumentations + scheduler + seeding)."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("path/to/train_val"),
        help="Root directory containing the scene folders (see module docstring for layout).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="unet",
        choices=sorted(MODEL_FACTORY.keys()),
        help="Segmentation architecture (segmentation_models_pytorch).",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="resnet34",
        help="Encoder/backbone name, e.g. resnet34, resnet50, efficientnet-b3, mit_b2, tu-convnext_small.",
    )
    parser.add_argument(
        "--encoder-weights",
        type=str,
        default="imagenet",
        help="Encoder pretrained weights. Use 'none' for random init.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=12, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Base AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument(
        "--loss",
        type=str,
        default="bce_dice",
        choices=["bce_dice", "tversky", "focal_tversky", "lovasz"],
        help="Training loss. Keep fixed in stage 1; ablate in stage 2.",
    )
    parser.add_argument("--tversky-alpha", type=float, default=0.3,
                        help="Tversky FP weight (lower alpha => fewer false positives matter).")
    parser.add_argument("--tversky-beta", type=float, default=0.7,
                        help="Tversky FN weight (higher beta => favours recall / catching more water).")
    parser.add_argument("--focal-gamma", type=float, default=1.3333,
                        help="Focal-Tversky focusing exponent.")
    parser.add_argument("--img-size", type=int, default=512, help="Square resize for image and mask.")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Force deterministic algorithms (slower, disables cudnn.benchmark).",
    )
    # scheduler
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["cosine", "plateau", "onecycle", "none"],
        help="LR schedule.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Linear warmup epochs (cosine schedule only).",
    )
    # augmentation toggle
    parser.add_argument(
        "--no-aug",
        dest="aug",
        action="store_false",
        help="Disable training augmentation (keep only resize + normalize).",
    )
    parser.set_defaults(aug=True)
    # early stopping
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early-stop after this many epochs without val Dice improvement (0 = disabled).",
    )
    # io / logging
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Checkpoint path for the best val Dice. Defaults to <data-root>/<model>_<encoder>_best.pth.",
    )
    parser.add_argument("--log-dir", type=Path, default=None, help="TensorBoard log dir. Defaults next to --out.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for hard validation metrics.")
    parser.add_argument("--preview-count", type=int, default=4, help="Validation previews logged per epoch.")
    parser.add_argument("--log-every", type=int, default=10, help="Log training scalars every N steps.")
    parser.add_argument("--amp", action="store_true", default=True, help="Enable mixed precision on CUDA.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision.")
    return parser.parse_args()


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # warn_only avoids hard crashes on ops without a deterministic kernel.
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------------------
# Augmentation
# --------------------------------------------------------------------------------------
def build_transforms(img_size: int, train: bool, use_aug: bool):
    """Albumentations pipeline. Mask uses nearest-neighbour automatically.

    Border fills for geometric ops put 0 in the image and IGNORE_INDEX in the mask, so
    rotated-in corners are ignored during loss instead of being mislabelled as land.
    Photometric transforms are called with defaults (only p) to stay compatible across
    Albumentations 1.x and 2.x, whose keyword arguments differ.
    """
    normalize = [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ToTensorV2(),
    ]

    if not train or not use_aug:
        return A.Compose([A.Resize(img_size, img_size)] + normalize)

    # Affine fill-arg names differ between Albumentations 1.x and 2.x.
    if _ALB_MAJOR >= 2:
        affine = A.Affine(
            scale=(0.9, 1.1),
            translate_percent=(0.0, 0.05),
            rotate=(-15, 15),
            fill=0,
            fill_mask=IGNORE_INDEX,
            p=0.5,
        )
    else:
        affine = A.Affine(
            scale=(0.9, 1.1),
            translate_percent=(0.0, 0.05),
            rotate=(-15, 15),
            mode=cv2.BORDER_CONSTANT,
            cval=0,
            cval_mask=IGNORE_INDEX,
            p=0.5,
        )

    geometric = [
        A.Resize(img_size, img_size),
        # D4 symmetry (flips + 90-degree rotations) is lossless and the natural symmetry
        # group for nadir aerial imagery.
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        affine,
    ]

    # Photometric: target shading, reflectance, colour drift between seasons/weather/sensors.
    photometric = [
        A.RandomBrightnessContrast(p=0.5),
        A.RandomGamma(p=0.3),
        A.HueSaturationValue(p=0.3),
        A.RGBShift(p=0.3),
        A.CLAHE(p=0.2),
        A.OneOf([A.GaussianBlur(p=1.0), A.MotionBlur(p=1.0)], p=0.2),
        A.GaussNoise(p=0.2),
        A.RandomShadow(p=0.2),
    ]

    return A.Compose(geometric + photometric + normalize)


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
class RiverDataset(Dataset):
    def __init__(self, data_root: Path, split: str, img_size: int, use_aug: bool):
        self.data_root = Path(data_root)
        self.split = split
        self.transform = build_transforms(img_size, train=(split == "train"), use_aug=use_aug)
        self.samples = self._discover_samples()
        if not self.samples:
            raise RuntimeError(f"No samples found for split='{split}' under {self.data_root}")

    def _discover_samples(self):
        split_prefix = f"tiles_{self.split}_"
        samples = []
        print(f"Scanning {self.data_root} for split='{self.split}'")
        for scene_dir in tqdm(sorted(self.data_root.iterdir()), desc=f"{self.split} scenes"):
            if not scene_dir.is_dir():
                continue
            for tile_dir in sorted(scene_dir.iterdir()):
                if not tile_dir.is_dir() or not tile_dir.name.startswith(split_prefix):
                    continue
                img_dir = tile_dir / "img_png"
                lbl_dir = tile_dir / "lbl_png"
                if not img_dir.exists() or not lbl_dir.exists():
                    continue
                for img_path in sorted(img_dir.glob("*.png")):
                    mask_path = lbl_dir / img_path.name
                    if mask_path.exists():
                        samples.append((img_path, mask_path))
                    else:
                        print(f"[WARN] Missing mask for {img_path}")
        print(f"[{self.split}] Found {len(samples)} image/mask pairs.")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))  # HWC uint8
        mask = np.array(Image.open(mask_path), dtype=np.uint8)  # HW uint8 in {0,1,255}

        out = self.transform(image=image, mask=mask)
        image = out["image"]  # CHW float tensor, ImageNet-normalized
        mask = out["mask"].long()  # HW long tensor

        target = (mask == 1).float().unsqueeze(0)
        valid = (mask != IGNORE_INDEX).float().unsqueeze(0)
        return image, target, valid, img_path.name


# --------------------------------------------------------------------------------------
# Loss & metrics
# --------------------------------------------------------------------------------------
def masked_dice_from_logits(logits, targets, valid_mask, eps=1e-6):
    probs = torch.sigmoid(logits) * valid_mask
    targets = targets * valid_mask
    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    return ((2.0 * intersection + eps) / (denom + eps)).mean()


def compute_confusion_counts(logits, targets, valid_mask, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold).float() * valid_mask
    targets = targets * valid_mask
    tp = (preds * targets).sum().item()
    fp = (preds * (1.0 - targets)).sum().item()
    fn = ((1.0 - preds) * targets).sum().item()
    tn = ((1.0 - preds) * (1.0 - targets) * valid_mask).sum().item()
    return tp, fp, fn, tn


def safe_div(num, denom, eps=1e-6):
    return float(num) / float(denom + eps)


class MaskedBCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, valid_mask):
        bce = self.bce(logits, targets)
        valid_pixels = valid_mask.sum().clamp_min(1.0)
        bce = (bce * valid_mask).sum() / valid_pixels
        dice_loss = 1.0 - masked_dice_from_logits(logits, targets, valid_mask)
        return bce + dice_loss


def _lovasz_grad(gt_sorted):
    """Gradient of the Lovász extension of the Jaccard loss (Berman et al., 2018)."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1].clone()
    return jaccard


class MaskedSegLoss(nn.Module):
    """Configurable masked segmentation loss for stage-2 loss ablations.

    Every variant is BCE + a region term, so it stays directly comparable to the
    bce_dice baseline (only the region term changes) and keeps a smooth per-pixel
    gradient. Invalid (ignore=255) pixels are excluded everywhere.

    kinds:
      tversky        BCE + (1 - Tversky).        alpha penalizes false positives,
                     beta penalizes false negatives. beta > alpha favours recall
                     (catch more water at the cost of a few false alarms).
      focal_tversky  BCE + (1 - Tversky)^gamma.   focuses on hard regions.
      lovasz         BCE + Lovász-hinge.          directly optimizes IoU; good for
                     crisp boundaries.
    """

    def __init__(self, kind, tversky_alpha=0.3, tversky_beta=0.7, focal_gamma=1.3333, eps=1e-6):
        super().__init__()
        self.kind = kind
        self.alpha = tversky_alpha
        self.beta = tversky_beta
        self.gamma = focal_gamma
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def _masked_bce(self, logits, targets, valid_mask):
        bce = self.bce(logits, targets)
        return (bce * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

    def _tversky_term(self, logits, targets, valid_mask):
        p = torch.sigmoid(logits).view(logits.size(0), -1)
        t = targets.view(targets.size(0), -1)
        v = valid_mask.view(valid_mask.size(0), -1)
        tp = (p * t * v).sum(dim=1)
        fp = (p * (1.0 - t) * v).sum(dim=1)
        fn = ((1.0 - p) * t * v).sum(dim=1)
        index = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        if self.kind == "focal_tversky":
            return ((1.0 - index) ** self.gamma).mean()
        return (1.0 - index).mean()

    def _lovasz_term(self, logits, targets, valid_mask):
        losses = []
        for b in range(logits.size(0)):
            keep = valid_mask[b].view(-1) > 0.5
            if keep.sum() == 0:
                continue
            lg = logits[b].view(-1)[keep]
            lb = targets[b].view(-1)[keep]
            signs = 2.0 * lb - 1.0
            errors = 1.0 - lg * signs
            errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
            grad = _lovasz_grad(lb[perm])
            losses.append(torch.dot(torch.relu(errors_sorted), grad))
        if not losses:
            return logits.sum() * 0.0  # keeps graph valid if a batch is all-ignore
        return torch.stack(losses).mean()

    def forward(self, logits, targets, valid_mask):
        bce = self._masked_bce(logits, targets, valid_mask)
        if self.kind in ("tversky", "focal_tversky"):
            return bce + self._tversky_term(logits, targets, valid_mask)
        if self.kind == "lovasz":
            return bce + self._lovasz_term(logits, targets, valid_mask)
        raise ValueError(f"Unknown loss kind: {self.kind}")


def build_loss(name, tversky_alpha=0.3, tversky_beta=0.7, focal_gamma=1.3333):
    """Factory: 'bce_dice' | 'tversky' | 'focal_tversky' | 'lovasz'."""
    name = name.lower()
    if name == "bce_dice":
        return MaskedBCEDiceLoss()
    if name in ("tversky", "focal_tversky", "lovasz"):
        return MaskedSegLoss(name, tversky_alpha, tversky_beta, focal_gamma)
    raise ValueError(f"Unknown loss '{name}'. Choices: bce_dice, tversky, focal_tversky, lovasz.")


# --------------------------------------------------------------------------------------
# Loaders, previews, scheduler
# --------------------------------------------------------------------------------------
def make_loader(dataset, batch_size, shuffle, num_workers, generator):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def denormalize(img):
    """Undo ImageNet normalization for previews. img: (3,H,W) tensor."""
    mean = torch.tensor(IMAGENET_MEAN, device=img.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=img.device).view(3, 1, 1)
    return (img * std + mean).clamp(0, 1)


def make_preview_grid(images, targets, probs, valid_mask, threshold, max_items):
    rows = []
    count = min(images.size(0), max_items)
    for idx in range(count):
        image = denormalize(images[idx]).cpu()
        target = targets[idx].repeat(3, 1, 1).cpu()
        prob = probs[idx].repeat(3, 1, 1).cpu()
        pred = (probs[idx] > threshold).float().repeat(3, 1, 1).cpu()
        valid = valid_mask[idx].repeat(3, 1, 1).cpu()
        row = torch.stack([image, target, prob, pred, valid], dim=0)
        rows.append(make_grid(row, nrow=5, padding=4))
    return make_grid(rows, nrow=1, padding=8) if rows else None


def build_scheduler(optimizer, name, epochs, steps_per_epoch, warmup_epochs, base_lr):
    """Return (scheduler, mode) where mode is 'epoch', 'plateau', 'step', or 'none'."""
    name = name.lower()
    if name == "none":
        return None, "none"
    if name == "cosine":
        if warmup_epochs > 0:
            warm = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
            cos = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=base_lr * 0.01)
            sched = SequentialLR(optimizer, [warm, cos], milestones=[warmup_epochs])
        else:
            sched = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=base_lr * 0.01)
        return sched, "epoch"
    if name == "plateau":
        sched = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
        return sched, "plateau"
    if name == "onecycle":
        sched = OneCycleLR(optimizer, max_lr=base_lr, steps_per_epoch=steps_per_epoch, epochs=epochs)
        return sched, "step"
    raise ValueError(f"Unknown scheduler: {name}")


# --------------------------------------------------------------------------------------
# Train / eval loops
# --------------------------------------------------------------------------------------
def train_one_epoch(
    model, loader, optimizer, loss_fn, device, amp_enabled, scaler,
    writer, global_step, epoch, epochs, log_every, scheduler, step_scheduler_per_batch,
):
    model.train()
    loss_sum = 0.0
    sample_count = 0
    start = perf_counter()

    pbar = tqdm(loader, desc=f"Train {epoch:03d}/{epochs:03d}", leave=False, dynamic_ncols=True)
    for images, targets, valid_mask, _ in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()
        )
        with autocast_ctx:
            logits = model(images)
            loss = loss_fn(logits, targets, valid_mask)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if step_scheduler_per_batch and scheduler is not None:
            scheduler.step()

        batch_size = images.size(0)
        loss_value = loss.item()
        loss_sum += loss_value * batch_size
        sample_count += batch_size
        global_step += 1

        avg_loss = loss_sum / max(sample_count, 1)
        elapsed = perf_counter() - start
        samples_per_sec = sample_count / elapsed if elapsed > 0 else 0.0
        lr = optimizer.param_groups[0]["lr"]
        pbar.set_postfix(
            batch_loss=f"{loss_value:.4f}", avg_loss=f"{avg_loss:.4f}",
            lr=f"{lr:.2e}", sps=f"{samples_per_sec:.1f}",
        )

        if writer is not None and (global_step == 1 or global_step % log_every == 0):
            writer.add_scalar("train/batch_loss", loss_value, global_step)
            writer.add_scalar("train/running_loss", avg_loss, global_step)
            writer.add_scalar("train/lr", lr, global_step)
            writer.add_scalar("train/samples_per_sec", samples_per_sec, global_step)

    epoch_seconds = perf_counter() - start
    return {
        "train_loss": loss_sum / max(sample_count, 1),
        "train_seconds": epoch_seconds,
        "train_samples_per_sec": sample_count / epoch_seconds if epoch_seconds > 0 else 0.0,
        "global_step": global_step,
    }


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, amp_enabled, threshold=0.5, preview_count=4):
    model.eval()
    running_loss = 0.0
    sample_count = 0
    soft_dice_sum = 0.0
    tp_total = fp_total = fn_total = tn_total = 0.0
    preview_grid = None
    start = perf_counter()

    pbar = tqdm(loader, desc="Validate", leave=False, dynamic_ncols=True)
    for batch_idx, (images, targets, valid_mask, _) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        if device.type == "cuda":
            images = images.to(memory_format=torch.channels_last)

        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()
        )
        with autocast_ctx:
            logits = model(images)
            loss = loss_fn(logits, targets, valid_mask)

        probs = torch.sigmoid(logits)
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        sample_count += batch_size
        soft_dice_sum += masked_dice_from_logits(logits, targets, valid_mask).item() * batch_size

        tp, fp, fn, tn = compute_confusion_counts(logits, targets, valid_mask, threshold)
        tp_total += tp
        fp_total += fp
        fn_total += fn
        tn_total += tn

        if batch_idx == 0 and preview_count > 0:
            preview_grid = make_preview_grid(
                images.detach().float(), targets.detach().float(),
                probs.detach().float(), valid_mask.detach().float(),
                threshold, preview_count,
            )

        avg_loss = running_loss / max(sample_count, 1)
        pbar.set_postfix(
            loss=f"{avg_loss:.4f}",
            dice=f"{safe_div(2.0 * tp_total, 2.0 * tp_total + fp_total + fn_total):.4f}",
            iou=f"{safe_div(tp_total, tp_total + fp_total + fn_total):.4f}",
            prec=f"{safe_div(tp_total, tp_total + fp_total):.4f}",
            rec=f"{safe_div(tp_total, tp_total + fn_total):.4f}",
        )

    return {
        "val_loss": running_loss / max(sample_count, 1),
        "val_soft_dice": soft_dice_sum / max(sample_count, 1),
        "val_dice": safe_div(2.0 * tp_total, 2.0 * tp_total + fp_total + fn_total),
        "val_iou": safe_div(tp_total, tp_total + fp_total + fn_total),
        "val_precision": safe_div(tp_total, tp_total + fp_total),
        "val_recall": safe_div(tp_total, tp_total + fn_total),
        "val_accuracy": safe_div(tp_total + tn_total, tp_total + tn_total + fp_total + fn_total),
        "val_seconds": perf_counter() - start,
        "preview_grid": preview_grid,
    }


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed, args.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_weights = None if str(args.encoder_weights).lower() == "none" else args.encoder_weights
    amp_enabled = bool(args.amp and device.type == "cuda")

    if args.out is None:
        args.out = args.data_root / f"{args.model}_{args.encoder}_best.pth"
    log_dir = args.log_dir or args.out.with_name(f"{args.out.stem}_runs")

    print(f"Using device: {device}")
    print(f"Data root: {args.data_root}")
    print(f"Model: {args.model} | Encoder: {args.encoder} | Weights: {encoder_weights}")
    print(f"Scheduler: {args.scheduler} (warmup={args.warmup_epochs}) | Loss: {args.loss} | Aug: {args.aug} | Seed: {args.seed}")
    print(f"Checkpoint path: {args.out}")
    print(f"TensorBoard log dir: {log_dir}")
    print(f"AMP enabled: {amp_enabled} | Albumentations {A.__version__}")

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_ds = RiverDataset(args.data_root, "train", args.img_size, use_aug=args.aug)
    val_ds = RiverDataset(args.data_root, "val", args.img_size, use_aug=args.aug)
    print(f"Dataset summary | train={len(train_ds)} | val={len(val_ds)} | batch_size={args.batch_size}")

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, generator)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, generator)

    model = MODEL_FACTORY[args.model](
        encoder_name=args.encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    loss_fn = build_loss(args.loss, args.tversky_alpha, args.tversky_beta, args.focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    steps_per_epoch = max(1, len(train_loader))
    scheduler, sched_mode = build_scheduler(
        optimizer, args.scheduler, args.epochs, steps_per_epoch, args.warmup_epochs, args.lr
    )
    step_scheduler_per_batch = sched_mode == "step"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    best_val_dice = -1.0
    epochs_since_improve = 0
    global_step = 0

    try:
        for epoch in range(1, args.epochs + 1):
            epoch_start = perf_counter()
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, loss_fn, device, amp_enabled, scaler,
                writer, global_step, epoch, args.epochs, args.log_every,
                scheduler, step_scheduler_per_batch,
            )
            global_step = train_metrics.pop("global_step")

            val_metrics = evaluate(
                model, val_loader, loss_fn, device, amp_enabled,
                threshold=args.threshold, preview_count=args.preview_count,
            )

            # epoch-level scheduler stepping
            if sched_mode == "epoch":
                scheduler.step()
            elif sched_mode == "plateau":
                scheduler.step(val_metrics["val_dice"])

            epoch_seconds = perf_counter() - epoch_start

            writer.add_scalar("epoch/train_loss", train_metrics["train_loss"], epoch)
            writer.add_scalar("epoch/train_seconds", train_metrics["train_seconds"], epoch)
            writer.add_scalar("epoch/train_samples_per_sec", train_metrics["train_samples_per_sec"], epoch)
            writer.add_scalar("epoch/val_loss", val_metrics["val_loss"], epoch)
            writer.add_scalar("epoch/val_soft_dice", val_metrics["val_soft_dice"], epoch)
            writer.add_scalar("epoch/val_dice", val_metrics["val_dice"], epoch)
            writer.add_scalar("epoch/val_iou", val_metrics["val_iou"], epoch)
            writer.add_scalar("epoch/val_precision", val_metrics["val_precision"], epoch)
            writer.add_scalar("epoch/val_recall", val_metrics["val_recall"], epoch)
            writer.add_scalar("epoch/val_accuracy", val_metrics["val_accuracy"], epoch)
            writer.add_scalar("epoch/val_seconds", val_metrics["val_seconds"], epoch)
            writer.add_scalar("epoch/epoch_seconds", epoch_seconds, epoch)
            writer.add_scalar("epoch/lr", optimizer.param_groups[0]["lr"], epoch)

            if val_metrics["preview_grid"] is not None:
                writer.add_image("val/previews", val_metrics["preview_grid"], epoch)

            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"train_loss={train_metrics['train_loss']:.4f} | "
                f"val_loss={val_metrics['val_loss']:.4f} | "
                f"val_dice={val_metrics['val_dice']:.4f} | "
                f"val_iou={val_metrics['val_iou']:.4f} | "
                f"precision={val_metrics['val_precision']:.4f} | "
                f"recall={val_metrics['val_recall']:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e} | "
                f"epoch_time={epoch_seconds:.1f}s"
            )

            if val_metrics["val_dice"] > best_val_dice:
                best_val_dice = val_metrics["val_dice"]
                epochs_since_improve = 0
                writer.add_scalar("epoch/best_val_dice", best_val_dice, epoch)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_dice": val_metrics["val_dice"],
                        "model_name": args.model,
                        "encoder": args.encoder,
                        "val_metrics": {k: v for k, v in val_metrics.items() if k != "preview_grid"},
                        "args": vars(args),
                    },
                    args.out,
                )
                print(f"Saved new best checkpoint to {args.out}")
            else:
                epochs_since_improve += 1
                if args.patience > 0 and epochs_since_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
                    break

            writer.flush()
    finally:
        writer.close()

    print("Training complete.")
    print(f"Best val Dice: {best_val_dice:.4f}")
    print(f"TensorBoard logs written to: {log_dir}")


if __name__ == "__main__":
    main()
