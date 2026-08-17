"""
Compare a predicted wet-area shapefile against a ground-truth shapefile and print
polygon-level overlap metrics (Dice, IoU, precision, recall, and areas).


CRS handling: shapefiles are sometimes exported with a missing or wrong CRS tag while
their coordinates are actually correct for a *different* CRS (e.g. a raster processed in
EPSG:25833 but the GT shapefile's coordinates were captured in EPSG:25834 and just never
labelled). --pred-crs and --gt-source-crs let you FORCE-ASSIGN the actual CRS of each file
(no coordinate change, just relabeling) before reprojecting the ground truth into the
comparison CRS. Only pass these if you have verified the mislabeling; otherwise leave them
unset and the files' own CRS metadata is trusted.

Example:
  python compare_prediction_to_ground_truth.py \
      --pred path/to/prediction.shp \
      --gt path/to/ground_truth.shp \
      --pred-crs EPSG:25833 \
      --gt-source-crs EPSG:25834
"""

from argparse import ArgumentParser
from pathlib import Path

import geopandas as gpd


def parse_args():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--pred", type=Path, required=True, help="Predicted wet-area shapefile.")
    ap.add_argument("--gt", type=Path, required=True, help="Ground-truth wet-area shapefile.")
    ap.add_argument(
        "--pred-crs",
        type=str,
        default=None,
        help="Force-assign this CRS to the prediction shapefile (e.g. EPSG:25833). Use only if its CRS tag is missing/wrong.",
    )
    ap.add_argument(
        "--gt-source-crs",
        type=str,
        default=None,
        help=(
            "Force-assign this as the ground truth's ACTUAL source CRS (e.g. EPSG:25834) before "
            "reprojecting it to the comparison CRS. Use only if you have verified the GT's CRS tag is wrong."
        ),
    )
    ap.add_argument(
        "--target-crs",
        type=str,
        default=None,
        help="CRS to compare both files in. Defaults to the prediction's CRS (after --pred-crs, if given).",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    pred = gpd.read_file(args.pred)
    gt = gpd.read_file(args.gt)

    if args.pred_crs:
        pred = pred.set_crs(args.pred_crs, allow_override=True)

    target_crs = args.target_crs or pred.crs
    if target_crs is None:
        raise SystemExit(
            "Prediction shapefile has no CRS and none was provided via --pred-crs/--target-crs."
        )

    if args.gt_source_crs:
        gt = gt.set_crs(args.gt_source_crs, allow_override=True)
    if gt.crs is None:
        raise SystemExit(
            "Ground-truth shapefile has no CRS and none was provided via --gt-source-crs."
        )

    pred = pred.to_crs(target_crs)
    gt = gt.to_crs(target_crs)

    # Merge all polygons into one prediction geometry and one ground-truth geometry.
    pred_geom = pred.geometry.union_all()
    gt_geom = gt.geometry.union_all()

    intersection = pred_geom.intersection(gt_geom).area
    pred_area = pred_geom.area
    gt_area = gt_geom.area
    union = pred_geom.union(gt_geom).area

    precision = intersection / pred_area if pred_area > 0 else float("nan")
    recall = intersection / gt_area if gt_area > 0 else float("nan")
    dice = 2 * intersection / (pred_area + gt_area) if (pred_area + gt_area) > 0 else float("nan")
    iou = intersection / union if union > 0 else float("nan")

    false_positive = pred_area - intersection
    false_negative = gt_area - intersection

    print(f"Comparison CRS: {target_crs}")
    print(f"Dice:     {dice:.4f}")
    print(f"IoU:      {iou:.4f}")
    print(f"Precision:{precision:.4f}")
    print(f"Recall:   {recall:.4f}")
    print(f"Prediction area: {pred_area:.1f} m^2")
    print(f"GT area:         {gt_area:.1f} m^2")
    print(f"Overlap:         {intersection:.1f} m^2")
    print(f"False positive:  {false_positive:.1f} m^2")
    print(f"Missed GT:       {false_negative:.1f} m^2")


if __name__ == "__main__":
    main()
