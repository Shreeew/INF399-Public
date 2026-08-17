"""
Extract PNG image/label tiles (resized to a fixed save size) from the grid produced by
build_grid.py.

For each (y, x, h, w) window in the requested split, reads the source raster window,
normalizes it, rasterizes the river/water polygon as the label (0=land, 1=water,
255=ignore where the source raster has no valid data), resizes both to --save-size, and
writes them under <out-dir>/img_<format>/ and <out-dir>/lbl_png/. Optionally also writes a
water-highlighted overlay PNG for quick visual inspection, and an index.csv summarizing every tile.

Example:
  python tiles_from_grid.py \
      --img path/to/scene.cog.tif \
      --river-shp path/to/river_polygon.shp \
      --grid path/to/scene_grid_train_val.npz \
      --split train \
      --out-dir path/to/tiles_train
"""

from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import cv2
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio import windows
from rasterio.features import rasterize
from shapely.geometry import box
from tqdm import tqdm
from shutil import disk_usage
import csv


def parse_args():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--img", type=Path, required=True, help="Source georeferenced raster (same one used to build the grid).")
    ap.add_argument("--river-shp", type=Path, required=True, help="River/water polygon shapefile.")
    ap.add_argument("--grid", type=Path, required=True, help="Grid .npz produced by build_grid.py.")
    ap.add_argument("--split", choices=["train", "val"], default="train", help="Which split's tiles to extract.")
    ap.add_argument("--out-dir", type=Path, default=None,
                     help="Output directory. Defaults to <grid parent>/tiles_<split>_<patch>_to_<save-size>.")
    ap.add_argument("--save-size", type=int, default=1080, help="Final tile size in pixels (square).")
    ap.add_argument("--img-format", choices=["png", "jpg"], default="png", help="Image tile format.")
    ap.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality, used if --img-format=jpg.")
    ap.add_argument("--no-overlays", dest="make_overlays", action="store_false",
                     help="Skip writing water-highlighted overlay PNGs.")
    ap.set_defaults(make_overlays=True)
    ap.add_argument("--keep-pure-nodata", dest="skip_pure_nodata", action="store_false",
                     help="Do not skip tiles that are 100%% nodata (skipped by default).")
    ap.set_defaults(skip_pure_nodata=True)
    ap.add_argument("--max-nodata-frac", type=float, default=0.98,
                     help="Skip tiles whose nodata fraction exceeds this value.")
    ap.add_argument("--centerline-thickness", type=int, default=10,
                     help="If the river shapefile is a centerline, buffer it to this pixel thickness.")
    ap.add_argument("--ignore-value", type=int, default=255,
                     help="Label value written where the source raster has no valid data.")
    ap.add_argument("--disk-warn-gb", type=float, default=5.0,
                     help="Stop early if free disk space at the output location drops below this many GB.")
    ap.add_argument("--check-every", type=int, default=1000, help="Check free disk space every N saved tiles.")
    return ap.parse_args()


def to_uint8_img(img_f01):
    """img_f01: (B,H,W) float in [0,1] -> HWC BGR uint8 (first 3 bands)."""
    img = np.clip(img_f01 * 255.0 + 0.5, 0, 255).astype(np.uint8)  # (B,H,W)
    if img.shape[0] == 1:
        img3 = np.repeat(img, 3, axis=0)
    elif img.shape[0] >= 3:
        img3 = img[:3]
    else:
        pad = np.zeros_like(img[0:1])
        img3 = np.concatenate([img, pad], axis=0)
    return np.transpose(img3, (1, 2, 0))[:, :, ::-1]  # HWC BGR for OpenCV


def clean_dissolve(gdf_in, crs):
    gdf_in = gdf_in.explode(index_parts=False).reset_index(drop=True)
    gdf_in = gdf_in.buffer(0)
    gdf_in = gpd.GeoDataFrame(geometry=gdf_in, crs=crs)
    gdf_in = gdf_in.dissolve().explode(index_parts=False).reset_index(drop=True)
    return gdf_in


def main():
    args = parse_args()
    out_dir = args.out_dir or args.grid.parent / f"tiles_{args.split}_to_{args.save_size}"

    out_img = out_dir / f"img_{args.img_format}"
    out_lbl = out_dir / "lbl_png"
    out_ovl = out_dir / "overlay_png"
    for d in [out_img, out_lbl, out_ovl if args.make_overlays else None]:
        if d:
            d.mkdir(parents=True, exist_ok=True)

    index_rows = []
    saved = 0

    with rasterio.Env(GDAL_CACHEMAX=512), rasterio.open(args.img) as src:
        H, W, B = src.height, src.width, src.count
        dtype = src.dtypes[0]
        transform = src.transform

        # Safety checks vs grid.
        grid = np.load(args.grid)
        assert "train" in grid and "val" in grid, "Grid missing splits"
        patch = int(grid["patch"][0])
        if "H" in grid and "W" in grid:
            assert int(grid["H"][0]) == H and int(grid["W"][0]) == W, "Grid H/W != raster H/W"

        coords = grid[args.split]  # array of (y, x, h, w)
        print(f"Tiling {len(coords)} {args.split} windows (patch={patch} -> save {args.save_size}x{args.save_size})")

        # Normalization policy.
        def normalize(arr, valid_mask):
            if dtype == "uint8":
                return arr.astype(np.float32) / 255.0
            arr = arr.astype(np.float32)
            if valid_mask is not None:
                mask = valid_mask[None, :, :]
                masked = np.where(mask, arr, np.nan)
                mn = np.nanmin(masked)
                mx = np.nanmax(masked)
            else:
                mn = np.nanmin(arr)
                mx = np.nanmax(arr)
            return (arr - mn) / (mx - mn + 1e-6)

        # Load river vector + CRS align.
        river_gdf = gpd.read_file(args.river_shp)
        if river_gdf.crs != src.crs:
            river_gdf = river_gdf.to_crs(src.crs)

        # If centerline: buffer to desired pixel width.
        if any(river_gdf.geom_type.str.contains("LineString")):
            px_x = abs(src.transform.a)
            px_y = abs(src.transform.e)
            px = (px_x + px_y) / 2.0
            half_width_m = max(px * args.centerline_thickness / 2.0, px)  # >=1 px
            river_gdf = river_gdf.copy()
            river_gdf["geometry"] = river_gdf.buffer(half_width_m)
            print(f"Buffered centerline by {half_width_m:.3f} map units (~{args.centerline_thickness}px)")

        # Dissolve for speed.
        river_gdf = clean_dissolve(river_gdf, src.crs)
        river_sidx = river_gdf.sindex

        for (y, x, h, w) in tqdm(coords):
            win = Window(x, y, w, h)
            w_t = windows.transform(win, src.transform)
            w_b = windows.bounds(win, src.transform)
            w_box = box(*w_b)

            # ---- label (river=1, land=0) ----
            cand_idx = list(river_sidx.intersection(w_box.bounds))
            if cand_idx:
                cand = river_gdf.iloc[cand_idx]
                cand = cand[cand.intersects(w_box)]
            else:
                cand = river_gdf.iloc[[]]

            if cand.empty:
                lbl = np.zeros((h, w), dtype=np.uint8)
            else:
                lbl = rasterize(
                    shapes=((geom, 1) for geom in cand.geometry),
                    out_shape=(h, w), transform=w_t,
                    fill=0, dtype="uint8",
                )  # 0=land, 1=river

            # ---- validity (NoData) ----
            valid_mask = src.dataset_mask(window=win, boundless=True) != 0
            nodata_frac = 1.0 - float(valid_mask.mean())
            valid_px = int(valid_mask.sum())

            if args.skip_pure_nodata and valid_px == 0:
                continue
            if nodata_frac > args.max_nodata_frac:
                continue

            # Fractions over valid pixels (for logging only).
            river_px = int((lbl.astype(bool) & valid_mask).sum())
            river_frac = (river_px / valid_px) if valid_px > 0 else 0.0
            land_frac = 1.0 - river_frac

            # ---- read image, normalize ----
            indexes = [1, 2, 3] if src.count >= 3 else [1]
            img = src.read(indexes=indexes, window=win, boundless=True, fill_value=0)
            img = normalize(img, valid_mask)
            img_bgr = to_uint8_img(img)

            # ---- resize to save size ----
            img_bgr = cv2.resize(img_bgr, (args.save_size, args.save_size), interpolation=cv2.INTER_AREA)

            name = f"y{y:07d}_x{x:07d}_h{h:04d}_w{w:04d}"

            # Label: river=1, land=0, ignore=<ignore-value> where invalid.
            mask_out = lbl.copy().astype(np.uint8)
            mask_out[~valid_mask] = args.ignore_value

            # Resize label with nearest-neighbour (preserves classes).
            mask_resized = cv2.resize(mask_out, (args.save_size, args.save_size), interpolation=cv2.INTER_NEAREST)

            # Write.
            if args.img_format == "jpg":
                cv2.imwrite(str(out_img / f"{name}.jpg"), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
            else:
                cv2.imwrite(str(out_img / f"{name}.png"), img_bgr)
            cv2.imwrite(str(out_lbl / f"{name}.png"), mask_resized)

            if args.make_overlays:
                river_on_valid = lbl.astype(bool) & valid_mask
                if river_on_valid.any():
                    color = np.array([0, 140, 255], np.uint8)  # BGR orange-ish
                    base_overlay = img_bgr.copy()  # already resized img
                    river_resized = cv2.resize(
                        river_on_valid.astype(np.uint8),
                        (args.save_size, args.save_size),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                    mask3 = np.expand_dims(river_resized, 2)
                    blend = (0.45 * color + 0.55 * base_overlay).astype(np.uint8)
                    overlay = np.where(mask3, blend, base_overlay)
                else:
                    overlay = img_bgr.copy()

                cv2.putText(
                    overlay,
                    f"river(valid)={river_frac:.1%} land(valid)={land_frac:.1%} nodata={nodata_frac:.1%}",
                    (12, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.imwrite(str(out_ovl / f"{name}.png"), overlay)

            index_rows.append((name, y, x, h, w, float(river_frac), float(land_frac),
                               float(nodata_frac), args.split, river_px, valid_px))
            saved += 1

            if (saved % args.check_every) == 0:
                free_gb = disk_usage(str(out_dir)).free / (1024 ** 3)
                print(f"[{saved} saved] Free space: {free_gb:.1f} GB")
                if free_gb < args.disk_warn_gb:
                    print("Stopping early due to low disk.")
                    break

    # Write CSV index.
    idx_csv = out_dir / "index.csv"
    with open(idx_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "name", "y", "x", "h", "w",
            "river_frac_valid", "land_frac_valid", "nodata_frac",
            "split", "river_px", "valid_px",
        ])
        for r in index_rows:
            writer.writerow(list(r))

    print(f"Saved {saved} tiles to {out_dir}")
    print("Index:", idx_csv)


if __name__ == "__main__":
    main()
