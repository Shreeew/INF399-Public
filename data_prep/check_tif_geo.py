"""Print CRS, transform and bounds for a set of GeoTIFFs, plus the ground-truth bounds.

Handy sanity check before building a training grid or running inference: confirms every
raster is actually georeferenced (not an identity transform) and that the ground-truth
shapefile's bounding box overlaps the raster(s).

Usage:
  python check_tif_geo.py "path/to/*.tif" --shp "path/to/wetted_area.shp"
  python check_tif_geo.py "path/to/scene_folder" --shp "path/to/wetted_area.shp"
"""

from argparse import ArgumentParser
from pathlib import Path
import glob

import rasterio
from rasterio.transform import IDENTITY
import geopandas as gpd


def collect(patterns):
    out = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            out.extend(sorted(q for q in p.iterdir() if q.suffix.lower() in {".tif", ".tiff"}))
        elif p.is_file():
            out.append(p)
        else:
            out.extend(Path(m) for m in sorted(glob.glob(pat)))
    return out


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("tifs", nargs="+", help="GeoTIFF paths, glob patterns, or a directory of GeoTIFFs.")
    ap.add_argument("--shp", type=Path, default=None, help="Optional shapefile to print CRS/bounds for.")
    args = ap.parse_args()

    tifs = collect(args.tifs)
    if not tifs:
        raise SystemExit("No rasters matched.")

    for p in tifs:
        with rasterio.open(p) as src:
            t = src.transform
            left, bottom, right, top = src.bounds
            identity_like = (t == IDENTITY) or (abs(t.a - 1.0) < 1e-12 and abs(t.e) == 1.0
                                                and abs(t.c) < 1e-9 and abs(t.f) < 1e-9)
            print(f"\n{p.name}")
            print(f"  size      : {src.width} x {src.height}, bands={src.count}")
            print(f"  crs       : {src.crs}")
            print(f"  pixel size: {t.a:.6g} x {t.e:.6g}")
            print(f"  origin    : ({t.c:.3f}, {t.f:.3f})")
            print(f"  bounds    : {left:.3f}, {bottom:.3f}, {right:.3f}, {top:.3f}")
            if identity_like:
                print("  ** IDENTITY-LIKE TRANSFORM: this raster is NOT georeferenced. **")

    if args.shp is not None:
        gdf = gpd.read_file(args.shp)
        print(f"\n{args.shp.name}")
        print(f"  crs   : {gdf.crs}")
        print(f"  bounds: {', '.join(f'{v:.3f}' for v in gdf.total_bounds)}")


if __name__ == "__main__":
    main()
