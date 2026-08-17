"""
Build a train/val tile grid over one large georeferenced river-scene GeoTIFF.

Tiles the full raster into non-overlapping PATCH x PATCH windows,
estimates the valid (non-nodata) pixel fraction per tile, then splits the valid tiles into
train/val so that the validation split hits a target fraction of water-containing tiles
(--val-water-target). Saves the tile coordinate grid to an .npz file consumed by
tiles_from_grid.py, plus two diagnostic plots (tile water/land balance, invalid-pixel
distribution).

Example:
  python build_grid.py \
      --img path/to/scene.cog.tif \
      --river-shp path/to/river_polygon.shp \
      --out path/to/scene_grid_train_val.npz
"""

from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import time

import rasterio
import geopandas as gpd
from shapely.geometry import box
from tqdm import tqdm
import matplotlib.pyplot as plt


def parse_args():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--img", type=Path, required=True, help="Source georeferenced raster (e.g. a COG GeoTIFF).")
    ap.add_argument("--river-shp", type=Path, required=True, help="River/water polygon shapefile.")
    ap.add_argument("--out", type=Path, required=True,
                     help="Output .npz grid path (consumed by tiles_from_grid.py).")
    ap.add_argument("--patch", type=int, default=4096, help="Extracted tile size in pixels.")
    ap.add_argument("--overlap", type=int, default=0, help="Overlap between adjacent tiles, in pixels.")
    ap.add_argument("--no-pad-edges", dest="pad_edges", action="store_false",
                     help="Drop edge tiles smaller than --patch instead of padding them.")
    ap.set_defaults(pad_edges=True)
    ap.add_argument("--valid-frac-min-val", type=float, default=0.40,
                     help="Minimum fraction of valid (non-nodata) pixels for a tile to be usable.")
    ap.add_argument("--val-water-target", type=float, default=0.30,
                     help="Target fraction of validation tiles that contain water.")
    ap.add_argument("--val-percentage", type=float, default=0.20,
                     help="Fraction of valid tiles initially allotted to validation before water balancing.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for the train/val split.")
    ap.add_argument("--no-plot", dest="plot", action="store_false",
                     help="Skip showing the diagnostic matplotlib plots (still computed/printed).")
    ap.set_defaults(plot=True)
    return ap.parse_args()


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def estimate_valid_frac(src, y, x, h, w):
    from rasterio.windows import Window
    m = src.dataset_mask(window=Window(x, y, w, h), boundless=True) != 0
    return float(m.mean())


def clean_dissolve(gdf_in, crs):
    gdf_in = gdf_in.explode(index_parts=False).reset_index(drop=True)
    gdf_in = gdf_in.buffer(0)
    gdf_in = gpd.GeoDataFrame(geometry=gdf_in, crs=crs)
    gdf_in = gdf_in.dissolve().explode(index_parts=False).reset_index(drop=True)
    return gdf_in


def tile_has_river(y, x, h, w, transform, r_sidx, r_gdf):
    x0, y0 = (transform * (x, y))
    x1, y1 = (transform * (x + w, y + h))
    b = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    cand_idx = list(r_sidx.intersection(b.bounds))
    if not cand_idx:
        return False
    return r_gdf.iloc[cand_idx].intersects(b).any()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    log(f"Opening {args.img.name} ...")
    with rasterio.open(args.img) as src:
        H, W = src.height, src.width
        transform, crs = src.transform, src.crs
        log(f"Opened {args.img.name} size={W}x{H}")

    # ---- Load river vector ----
    log(f"Loading river shapefile {args.river_shp.name} ...")
    river_gdf = gpd.read_file(args.river_shp)
    assert not river_gdf.empty, "River shapefile has no features."

    # Align CRS
    if river_gdf.crs != crs:
        river_gdf = river_gdf.to_crs(crs)

    # Clean + dissolve
    river_gdf = clean_dissolve(river_gdf, crs)
    river_sidx = river_gdf.sindex

    # ---- Generate tile coordinates across the full raster ----
    log("Generating tile coordinates across full raster ...")

    coords = []
    step = args.patch - args.overlap

    with rasterio.open(args.img) as src:
        H, W = src.height, src.width
        y = 0
        while y < H:
            x = 0
            while x < W:
                h = min(args.patch, H - y) if args.pad_edges else args.patch
                w = min(args.patch, W - x) if args.pad_edges else args.patch
                if (not args.pad_edges) and (y + args.patch > H or x + args.patch > W):
                    break

                coords.append((y, x, h, w))
                x += step
            y += step

    coords = np.array(coords, dtype=np.int32)
    log(f"Total tiles (full raster): {len(coords)}")

    # ---- Estimate valid fraction ----
    log("Estimating valid fraction for tiles ...")
    valid_frac = np.zeros(len(coords), dtype=np.float32)
    with rasterio.open(args.img) as src_m:
        for i, (yy, xx, hh, ww) in enumerate(tqdm(coords, desc="Valid frac")):
            valid_frac[i] = estimate_valid_frac(src_m, yy, xx, hh, ww)

    # ---- Random split of valid tiles ----
    valid_mask = valid_frac >= args.valid_frac_min_val
    valid_idx = np.where(valid_mask)[0]
    rng.shuffle(valid_idx)
    val_count = int(round(args.val_percentage * len(valid_idx)))
    val_idx_all = valid_idx[:val_count]
    train_idx_initial = valid_idx[val_count:]

    # ---- Water tagging (uses RIVER polygon) ----
    log("Tagging water presence on validation tiles ...")

    has_water_val = np.zeros(len(val_idx_all), dtype=bool)
    for j, i in enumerate(tqdm(val_idx_all, desc="Water tag (val)")):
        y, x, h, w = coords[i]
        has_water_val[j] = tile_has_river(y, x, h, w, transform, river_sidx, river_gdf)

    val_water_idx = val_idx_all[has_water_val]
    val_land_idx = val_idx_all[~has_water_val]
    rng.shuffle(val_land_idx)

    target_total = max(len(val_idx_all), int(round(len(val_water_idx) / max(args.val_water_target, 1e-6))))
    target_land = max(0, target_total - len(val_water_idx))
    val_land_idx = val_land_idx[:target_land]

    val_idx_final = np.unique(np.concatenate([val_water_idx, val_land_idx]))
    train_idx_final = np.setdiff1d(valid_idx, val_idx_final)

    # ---- Water tagging for train (for stats only) ----
    log("Tagging water presence on training tiles ...")
    has_water_train = np.zeros(len(train_idx_final), dtype=bool)
    for j, i in enumerate(tqdm(train_idx_final, desc="Water tag (train)")):
        y, x, h, w = coords[i]
        has_water_train[j] = tile_has_river(y, x, h, w, transform, river_sidx, river_gdf)

    train = coords[train_idx_final]
    val = coords[val_idx_final]

    log(f"Final split -> train: {len(train)} (water: {np.count_nonzero(has_water_train)})  "
        f"val: {len(val)} (water: {np.count_nonzero(has_water_val)}, valid>={args.valid_frac_min_val:.0%}: {len(val_idx_final)})")

    # env = whole raster
    env_y, env_x, env_h, env_w = 0, 0, H, W

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        train=train, val=val,
        patch=np.array([args.patch], np.int32),
        pad_edges=np.array([args.pad_edges]),
        overlap=np.array([args.overlap], np.int32),
        H=np.array([H], np.int32), W=np.array([W], np.int32),
        env=np.array([env_y, env_x, env_h, env_w], np.int32),
    )
    log(f"Saved: {args.out}")

    # --- Stats ---
    train_total = len(train_idx_final)
    val_total = len(val_idx_final)
    train_water = np.count_nonzero(has_water_train)
    val_water = np.count_nonzero(has_water_val)
    train_land = train_total - train_water
    val_land = val_total - val_water

    train_nan_frac = 1.0 - valid_frac[train_idx_final]
    val_nan_frac = 1.0 - valid_frac[val_idx_final]

    log(f"Done in {time.time() - t0:.1f}s")

    if not args.plot:
        return

    # Plot 1: Water vs Land Tile Distribution
    fig1, ax1 = plt.subplots()
    ax1.pie(
        [train_water, train_land, val_water, val_land],
        labels=["Train: Water", "Train: Land", "Val: Water", "Val: Land"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax1.set_title("Water vs Land Tile Distribution")

    # Plot 2: Invalid Pixel Distribution
    fig2, ax2 = plt.subplots()
    ax2.hist(
        [train_nan_frac, val_nan_frac],
        bins=np.linspace(0, 0.6, 13),
        stacked=True,
        label=["Train", "Validation"],
        edgecolor="black",
    )
    ax2.set_xlabel("Fraction of invalid (NaN) pixels in tile")
    ax2.set_ylabel("Number of tiles")
    ax2.set_title("Invalid Pixel Distribution")
    ax2.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
