"""
Run several 4x river-segmentation checkpoints on one large georeferenced RGBA GeoTIFF.

This is the baseline inference script: no ground truth, single GeoTIFF, CRS trusted as-is
from the raster metadata. For ground-truth comparison / metrics see
predict_tif_with_gt_to_shp_4models.py; for a CRS override see the *_crsfix variant; for
multiple tiles covering one river see the *_multitif variant; for GeoTIFF-or-JPEG input
see predict_image_with_gt_to_shp_4models.py.

The four scripts are kept separate (rather than merged) so each thesis result stays
reproducible from the exact script that produced it.

Output per run: one shapefile per model, one combined "overlay" shapefile tagging every
polygon by source model, and (unless --no-ensemble) one mean-probability ensemble shapefile.

Example:
  python predict_tif_to_shp_4models.py \
      --checkpoints unet_best.pth fpn_best.pth deeplabv3plus_best.pth manet_best.pth \
      --input-tif path/to/scene.tif
"""

from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
import re

import geopandas as gpd
import numpy as np
from shapely.geometry import shape
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window
import torch
import segmentation_models_pytorch as smp
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


# Mirrors the model names used by train_river_seg_4x.py.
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
for _name, _attr in (("segformer", "Segformer"), ("upernet", "UPerNet")):
    if hasattr(smp, _attr):
        MODEL_FACTORY[_name] = getattr(smp, _attr)


MODEL_ALIASES = {
    "unet": "unet",
    "u-net": "unet",
    "fpn": "fpn",
    "deeplabv3": "deeplabv3",
    "deeplabv3plus": "deeplabv3plus",
    "deeplabv3+": "deeplabv3plus",
    "unetplusplus": "unetplusplus",
    "unet++": "unetplusplus",
    "manet": "manet",
    "linknet": "linknet",
    "pspnet": "pspnet",
    "pan": "pan",
    "segformer": "segformer",
    "upernet": "upernet",
}


def parse_args():
    parser = ArgumentParser(
        description=(
            "Run several 4x segmentation checkpoints on one large RGBA GeoTIFF, "
            "write one shapefile per model, one combined overlay shapefile, and "
            "optionally a probability-mean ensemble shapefile."
        )
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="Checkpoint paths. Pass all four .pth files here.",
    )
    parser.add_argument("--input-tif", type=Path, required=True, help="Input RGBA GeoTIFF path.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <input folder>/<input stem>_model_outputs.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold used for each individual model.",
    )
    parser.add_argument(
        "--ensemble-threshold",
        type=float,
        default=None,
        help="Threshold for the mean-probability ensemble. Defaults to --threshold.",
    )
    parser.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Do not write the mean-probability ensemble shapefile.",
    )
    parser.add_argument(
        "--read-size",
        type=int,
        default=4096,
        help="Source window size read from the full-scale TIFF.",
    )
    parser.add_argument(
        "--save-size",
        type=int,
        default=1080,
        help=(
            "Intermediate size of the PNG training tiles. Keep this at 1080 if training used "
            "4096 source windows saved as 1080 px tiles."
        ),
    )
    parser.add_argument(
        "--model-img-size",
        type=int,
        default=None,
        help="Override checkpoint img_size for every model. Normally leave unset.",
    )
    parser.add_argument(
        "--min-valid-fraction",
        type=float,
        default=0.01,
        help="Skip source windows with less than this fraction of valid alpha pixels.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=0.0,
        help="Minimum polygon area to keep, in the GeoTIFF CRS units squared.",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=int,
        default=1,
        help="Pixels with alpha >= this value are treated as valid.",
    )
    parser.add_argument("--amp", action="store_true", default=True, help="Enable mixed precision on CUDA.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision.")
    return parser.parse_args()


def safe_label(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._-") or "model"


def load_checkpoint(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ckpt:
        raise KeyError(f"Checkpoint {ckpt_path} does not contain 'model_state_dict'.")
    return ckpt, ckpt.get("args", {})


def canonical_model_name(raw_name) -> str:
    if raw_name is None:
        return "unet"
    name = str(raw_name).strip().lower().replace("_", "")
    # First try the exact lower-case trainer spelling before compact aliases.
    direct = str(raw_name).strip().lower()
    if direct in MODEL_FACTORY:
        return direct
    compact_aliases = {
        "unet": "unet",
        "fpn": "fpn",
        "deeplabv3": "deeplabv3",
        "deeplabv3plus": "deeplabv3plus",
        "unetplusplus": "unetplusplus",
        "manet": "manet",
        "linknet": "linknet",
        "pspnet": "pspnet",
        "pan": "pan",
        "segformer": "segformer",
        "upernet": "upernet",
    }
    if name in compact_aliases:
        return compact_aliases[name]
    alias = MODEL_ALIASES.get(direct)
    if alias is not None:
        return alias
    raise ValueError(f"Unsupported model name '{raw_name}'. Available: {sorted(MODEL_FACTORY)}")


def infer_model_name(ckpt, ckpt_args):
    # New trainer saves ckpt['model_name'] and args['model']; older files may use model_name.
    raw = ckpt.get("model_name", ckpt_args.get("model", ckpt_args.get("model_name", "unet")))
    return canonical_model_name(raw)


def build_model(ckpt, ckpt_args):
    model_name = infer_model_name(ckpt, ckpt_args)
    encoder_name = ckpt.get("encoder") or ckpt_args.get("encoder", "resnet34")
    model_cls = MODEL_FACTORY[model_name]

    model = model_cls(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model, model_name, encoder_name


def resize_chw_float(arr_chw, out_size, interpolation):
    tensor = torch.from_numpy(np.ascontiguousarray(arr_chw))
    tensor = TF.resize(tensor, [out_size, out_size], interpolation=interpolation)
    return tensor.numpy()


def resize_hw(arr_hw, out_h, out_w, interpolation):
    tensor = torch.from_numpy(np.ascontiguousarray(arr_hw)).unsqueeze(0)
    tensor = TF.resize(tensor, [out_h, out_w], interpolation=interpolation)
    return tensor.squeeze(0).numpy()


def scale_rgb_to_01(rgb, valid_mask):
    """Match the training source handling: convert RGB to float [0,1], then blank invalid pixels."""
    rgb = rgb.astype(np.float32)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    rgb[:, ~valid_mask] = 0.0
    return rgb


def imagenet_normalize_chw(rgb_01):
    """Match A.Normalize(mean=ImageNet, std=ImageNet, max_pixel_value=255) from the trainer."""
    return ((rgb_01.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


def mask_to_geoms(mask_full, win_transform, min_area):
    out = []
    mask_u8 = mask_full.astype(np.uint8) * 255
    for geom, value in shapes(mask_u8, mask=mask_u8 == 255, transform=win_transform):
        if int(value) != 255:
            continue
        geom_obj = shape(geom)
        if geom_obj.is_empty:
            continue
        if min_area > 0.0 and geom_obj.area < min_area:
            continue
        out.append(geom_obj)
    return out


def clean_gdf(gdf, min_area):
    if gdf.empty:
        return gdf
    gdf = gdf[gdf.is_valid & ~gdf.is_empty].copy()
    if gdf.empty:
        return gdf
    gdf["geometry"] = gdf.buffer(0)
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.is_valid & ~gdf.is_empty].copy()
    if min_area > 0.0 and not gdf.empty:
        gdf = gdf[gdf.area >= min_area].copy()
    return gdf


def write_model_shp(geoms, crs, out_shp, label, arch, encoder, threshold, min_area):
    if not geoms:
        print(f"[{label}] No wet-area polygons found; no shapefile written.")
        return None
    gdf = gpd.GeoDataFrame(
        {
            "class": ["wet_area"] * len(geoms),
            "model": [label] * len(geoms),
            "arch": [arch] * len(geoms),
            "encoder": [encoder] * len(geoms),
            "threshold": [float(threshold)] * len(geoms),
        },
        geometry=geoms,
        crs=crs,
    )
    gdf = clean_gdf(gdf, min_area)
    if gdf.empty:
        print(f"[{label}] No valid polygons remained after cleanup; no shapefile written.")
        return None
    out_shp.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_shp)
    print(f"[{label}] Wrote {len(gdf)} polygons to {out_shp}")
    return gdf


def write_ensemble_shp(geoms, crs, out_shp, threshold, n_models, min_area):
    if not geoms:
        print("[ensemble] No wet-area polygons found; no ensemble shapefile written.")
        return None
    gdf = gpd.GeoDataFrame(
        {
            "class": ["wet_area"] * len(geoms),
            "model": ["ensemble_mean"] * len(geoms),
            "n_models": [int(n_models)] * len(geoms),
            "threshold": [float(threshold)] * len(geoms),
        },
        geometry=geoms,
        crs=crs,
    )
    gdf = clean_gdf(gdf, min_area)
    if gdf.empty:
        print("[ensemble] No valid polygons remained after cleanup; no shapefile written.")
        return None
    out_shp.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_shp)
    print(f"[ensemble] Wrote {len(gdf)} polygons to {out_shp}")
    return gdf


@torch.no_grad()
def run():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    ensemble_threshold = args.threshold if args.ensemble_threshold is None else args.ensemble_threshold
    out_dir = args.out_dir or args.input_tif.parent / f"{args.input_tif.stem}_model_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all models once. Inference is still performed one model at a time per window,
    # so only one model's activation tensors are live at a time.
    models = []
    seen_labels = set()
    for ckpt_path in args.checkpoints:
        ckpt, ckpt_args = load_checkpoint(ckpt_path)
        model, arch, encoder = build_model(ckpt, ckpt_args)
        img_size = args.model_img_size or int(ckpt_args.get("img_size", 512))
        label = safe_label(ckpt_path.stem)
        if label in seen_labels:
            suffix = 2
            base = label
            while f"{base}_{suffix}" in seen_labels:
                suffix += 1
            label = f"{base}_{suffix}"
        seen_labels.add(label)

        model = model.to(device).eval()
        if device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)

        models.append(
            {
                "path": ckpt_path,
                "label": label,
                "model": model,
                "arch": arch,
                "encoder": encoder,
                "img_size": img_size,
                "geoms": [],
            }
        )

    print(f"Using device: {device} | AMP: {amp_enabled}")
    print(f"Input tif: {args.input_tif}")
    print(f"Output directory: {out_dir}")
    print(f"Models: {len(models)}")
    for m in models:
        print(
            f"  - {m['label']}: arch={m['arch']} encoder={m['encoder']} "
            f"img_size={m['img_size']} checkpoint={m['path']}"
        )
    print(f"Scale path: source {args.read_size} -> saved {args.save_size} -> model checkpoint img_size")
    print("Preprocessing: [0,1] RGB -> ImageNet mean/std normalization (matches trainer)")

    ensemble_geoms = []

    with rasterio.open(args.input_tif) as src:
        if src.count < 4:
            raise ValueError(f"Expected at least 4 bands (RGB + alpha), got {src.count}")

        height, width = src.height, src.width
        total_tiles_y = (height + args.read_size - 1) // args.read_size
        total_tiles_x = (width + args.read_size - 1) // args.read_size
        total_tiles = total_tiles_y * total_tiles_x
        pbar = tqdm(total=total_tiles, desc="Inference windows", dynamic_ncols=True)

        for y in range(0, height, args.read_size):
            for x in range(0, width, args.read_size):
                h = min(args.read_size, height - y)
                w = min(args.read_size, width - x)
                win = Window(x, y, w, h)

                data = src.read([1, 2, 3, 4], window=win)
                rgb = data[:3]
                alpha = data[3]
                valid_mask = alpha >= args.alpha_threshold
                valid_fraction = float(valid_mask.mean())

                if valid_fraction < args.min_valid_fraction:
                    pbar.update(1)
                    continue

                rgb_01 = scale_rgb_to_01(rgb, valid_mask)
                rgb_saved = resize_chw_float(rgb_01, args.save_size, InterpolationMode.BILINEAR)
                valid_saved = resize_hw(
                    valid_mask.astype(np.float32),
                    args.save_size,
                    args.save_size,
                    InterpolationMode.NEAREST,
                ) >= 0.5

                valid_full = resize_hw(
                    valid_saved.astype(np.float32),
                    h,
                    w,
                    InterpolationMode.NEAREST,
                ) >= 0.5

                win_transform = rasterio.windows.transform(win, src.transform)
                probs_for_ensemble = []

                # Cache model-sized normalized inputs when several checkpoints share img_size.
                input_cache = {}

                for m in models:
                    img_size = m["img_size"]
                    if img_size not in input_cache:
                        rgb_model_01 = resize_chw_float(rgb_saved, img_size, InterpolationMode.BILINEAR)
                        rgb_model_norm = imagenet_normalize_chw(rgb_model_01)
                        inp = torch.from_numpy(np.ascontiguousarray(rgb_model_norm)).unsqueeze(0)
                        inp = inp.to(device, non_blocking=True)
                        if device.type == "cuda":
                            inp = inp.to(memory_format=torch.channels_last)
                        input_cache[img_size] = inp
                    inp = input_cache[img_size]

                    autocast_ctx = (
                        torch.autocast(device_type="cuda", dtype=torch.float16)
                        if amp_enabled
                        else nullcontext()
                    )
                    with autocast_ctx:
                        logits = m["model"](inp)
                        probs_model = torch.sigmoid(logits)[0, 0].float().cpu().numpy()

                    probs_saved = resize_hw(
                        probs_model.astype(np.float32),
                        args.save_size,
                        args.save_size,
                        InterpolationMode.BILINEAR,
                    ).astype(np.float32)
                    probs_full = resize_hw(
                        probs_saved,
                        h,
                        w,
                        InterpolationMode.BILINEAR,
                    ).astype(np.float32)
                    probs_full[~valid_full] = 0.0

                    model_mask = probs_full >= args.threshold
                    m["geoms"].extend(mask_to_geoms(model_mask, win_transform, args.min_area))

                    if not args.no_ensemble:
                        probs_for_ensemble.append(probs_full)

                if not args.no_ensemble and probs_for_ensemble:
                    mean_probs = np.mean(np.stack(probs_for_ensemble, axis=0), axis=0)
                    ensemble_mask = mean_probs >= ensemble_threshold
                    ensemble_geoms.extend(mask_to_geoms(ensemble_mask, win_transform, args.min_area))

                pbar.update(1)
                pbar.set_postfix(valid=f"{valid_fraction:.2%}")

        pbar.close()
        crs = src.crs

    # 1) Separate shapefile for each model.
    cleaned_model_gdfs = []
    for m in models:
        out_shp = out_dir / f"{args.input_tif.stem}__{m['label']}.shp"
        gdf = write_model_shp(
            m["geoms"], crs, out_shp,
            label=m["label"], arch=m["arch"], encoder=m["encoder"],
            threshold=args.threshold, min_area=args.min_area,
        )
        if gdf is not None and not gdf.empty:
            cleaned_model_gdfs.append(gdf)

    # 2) Combined overlay: all individual model polygons in one shapefile, tagged by model.
    if cleaned_model_gdfs:
        import pandas as pd
        combined = gpd.GeoDataFrame(
            pd.concat(cleaned_model_gdfs, ignore_index=True),
            geometry="geometry",
            crs=crs,
        )
        combined_path = out_dir / f"{args.input_tif.stem}__all_models_overlay.shp"
        combined.to_file(combined_path)
        print(f"[combined] Wrote {len(combined)} tagged polygons to {combined_path}")
    else:
        print("[combined] No individual model polygons were available to combine.")

    # 3) Mean-probability ensemble: one consensus-like segmentation from all models.
    if not args.no_ensemble:
        ensemble_path = out_dir / f"{args.input_tif.stem}__ensemble_mean.shp"
        write_ensemble_shp(
            ensemble_geoms, crs, ensemble_path,
            threshold=ensemble_threshold, n_models=len(models), min_area=args.min_area,
        )

    print("Done.")


if __name__ == "__main__":
    run()
