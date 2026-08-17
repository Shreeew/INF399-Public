"""
Run several river-segmentation checkpoints on one large georeferenced image, with
support for GeoTIFF OR JPEG input and an optional ground-truth shapefile.

This is the most general of the prediction scripts:
  * Input may be a GeoTIFF (.tif/.tiff) or a JPEG (.jpg/.jpeg). JPEG mosaics are common
    when imagery is exported from photogrammetry/orthomosaic tools without a GeoTIFF.
  * For JPEG input, georeferencing is recovered from (in order of preference): an ArcGIS
    PolynomialXform GCP transform found in a companion XML, a GDAL/PAM-style affine
    GeoTransform + SRS in a companion XML, or a standard world file (.jgw/.jpgw).
  * JPEG mosaics usually have no alpha band and no nodata value, so background pixels are
    detected from pixel values (--white-nodata / --black-nodata) instead.
  * An optional --ground-truth-shp is aligned to the image (with automatic ETRS89/UTM zone
    repair if the stored CRS looks mislabeled) and used to compute per-model metrics.

For simpler single-GeoTIFF cases, predict_tif_with_gt_to_shp_4models(_crsfix).py are more
direct. For a river split across multiple GeoTIFF tiles, see the *_multitif variant. The
related scripts are kept separate (rather than merged) so each thesis result stays
reproducible from the exact script that produced it.

Example (GeoTIFF):
  python predict_image_with_gt_to_shp_4models.py \
      --checkpoints unet_best.pth fpn_best.pth deeplabv3plus_best.pth manet_best.pth \
      --input-image path/to/scene.tif \
      --ground-truth-shp path/to/wetted_area.shp

Example (JPEG mosaic with ArcGIS/world-file georeferencing):
  python predict_image_with_gt_to_shp_4models.py \
      --checkpoints unet_best.pth fpn_best.pth deeplabv3plus_best.pth manet_best.pth \
      --input-image path/to/mosaic.jpg \
      --ground-truth-shp path/to/wetted_area.shp \
      --image-crs EPSG:25833
"""

import os

# Work around duplicate Intel OpenMP runtimes loaded by packages such as
# PyTorch / NumPy / OpenCV in some Conda environments. This matches the
# setting already used by train_river_seg.py.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pandas as pd
import geopandas as gpd
import numpy as np
from shapely.geometry import shape, box
from shapely.ops import transform as shapely_transform
import rasterio
from affine import Affine
from rasterio.transform import from_bounds, array_bounds
from rasterio.features import shapes, rasterize
from rasterio.windows import Window
import torch
import segmentation_models_pytorch as smp
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


# Mirrors the model names used by train_river_seg.py.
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
            "Run several segmentation checkpoints on one large georeferenced image. "
            "Supports GeoTIFF directly, or JPG/JPEG with a companion .jpg.xml file. "
            "Writes one shapefile per model, a combined overlay, an optional ensemble, "
            "and metrics when a ground-truth SHP is supplied."
        )
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="Checkpoint paths. Pass all four .pth files here.",
    )
    parser.add_argument(
        "--input-image",
        "--input-jpg",
        "--input-tif",
        dest="input_image",
        type=Path,
        required=True,
        help=(
            "Input image. May be a GeoTIFF (.tif/.tiff) or JPEG (.jpg/.jpeg). "
            "For JPEG, georeferencing is read from --image-xml or adjacent .jpg.aux.xml/.jpg.xml metadata."
        ),
    )
    parser.add_argument(
        "--image-xml",
        type=Path,
        default=None,
        help=(
            "Companion georeferencing XML for JPEG input. If omitted, the script tries "
            "<image>.jpg.xml, <image>.xml, and <image>.jpg.aux.xml automatically."
        ),
    )
    parser.add_argument(
        "--ground-truth-shp",
        type=Path,
        default=None,
        help=(
            "Ground-truth river/water shapefile. It is aligned to the image CRS, "
            "rasterized on the image grid, and used to compute per-model metrics."
        ),
    )
    parser.add_argument(
        "--ground-truth-crs",
        type=str,
        default=None,
        help=(
            "Force the CRS the ground-truth coordinates ACTUALLY use, e.g. EPSG:25834. "
            "Normally leave unset; the script can auto-fix common mislabeled ETRS89/UTM zones."
        ),
    )
    parser.add_argument(
        "--gt-all-touched",
        action="store_true",
        help="Rasterize every pixel touched by a ground-truth polygon (default: pixel-center rule).",
    )
    parser.add_argument(
        "--image-crs",
        "--tif-crs",
        dest="image_crs",
        type=str,
        default=None,
        help=(
            "Override/assign the CRS used by the image coordinates, e.g. EPSG:25833. "
            "For JPEG this overrides the CRS found in the XML. This does not resample pixels."
        ),
    )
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
        help="Source window size read from the full-scale image.",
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
        help="Skip source windows with less than this fraction of valid pixels.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=0.0,
        help="Minimum polygon area to keep, in image CRS units squared.",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=int,
        default=1,
        help="Pixels with alpha >= this value are treated as valid when an alpha band exists.",
    )
    parser.add_argument(
        "--white-nodata",
        type=int,
        default=250,
        help=(
            "Background/nodata detection for images without an alpha band (e.g. JPEG mosaics). "
            "Pixels whose R, G and B are all >= this value are treated as background and are "
            "never sent to the models. Lower this to ~245 if a halo of predictions appears along "
            "the mosaic edge; set to -1 to disable."
        ),
    )
    parser.add_argument(
        "--black-nodata",
        type=int,
        default=-1,
        help=(
            "Same as --white-nodata but for mosaics padded with black. Pixels whose R, G and B "
            "are all <= this value are treated as background. Default -1 (disabled)."
        ),
    )
    parser.add_argument(
        "--debug-windows",
        type=int,
        default=0,
        help=(
            "Print per-model probability statistics (min/mean/max and predicted positive "
            "fraction) for the first N processed windows. Useful for diagnosing a model that "
            "predicts everywhere."
        ),
    )
    parser.add_argument(
        "--gcp-segmentize-pixels",
        type=float,
        default=128.0,
        help=(
            "For polynomial-GCP JPEG georeferencing, densify prediction polygon edges "
            "before warping them to map coordinates. Smaller values are more accurate "
            "but create more vertices. Default: 128 pixels."
        ),
    )
    parser.add_argument("--amp", action="store_true", default=True, help="Enable mixed precision on CUDA.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision.")
    return parser.parse_args()


AUTO_UTM_CANDIDATES = (
    [f"EPSG:258{zone}" for zone in range(29, 36)] +  # ETRS89 / UTM
    [f"EPSG:326{zone}" for zone in range(29, 36)]    # WGS 84 / UTM
)


def _xml_local_name(tag):
    return str(tag).split("}")[-1].strip().lower()


def _numbers_from_text(value):
    if value is None:
        return []
    return [
        float(x)
        for x in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", str(value))
    ]


def find_companion_xmls(image_path: Path, explicit_xml=None):
    """
    Return candidate XML sidecars in the order they should be tried.

    GDAL/PAM .aux.xml is preferred because it commonly contains <SRS> and
    <GeoTransform>. A plain .jpg.xml is often descriptive metadata only.
    """
    candidates = []

    if explicit_xml is not None:
        if not explicit_xml.is_file():
            raise FileNotFoundError(f"Image XML not found: {explicit_xml}")
        candidates.append(explicit_xml)

    candidates.extend([
        Path(str(image_path) + ".aux.xml"),  # image.jpg.aux.xml (preferred)
        Path(str(image_path) + ".xml"),      # image.jpg.xml
        image_path.with_suffix(".xml"),      # image.xml
    ])

    # Deduplicate while preserving order.
    unique = []
    seen = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            unique.append(candidate)

    return unique


def read_world_file(image_path: Path):
    """
    Optional fallback for standard JPEG world files (.jgw/.jpgw).
    Returns a Rasterio/Affine corner transform or None.
    """
    candidates = [
        image_path.with_suffix(".jgw"),
        image_path.with_suffix(".jpgw"),
        image_path.with_suffix(".jpegw"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        vals = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line:
                vals.append(float(line))
        if len(vals) != 6:
            continue

        # World-file order: A, D, B, E, C, F.
        # C/F are center coordinates of the upper-left pixel; convert to corner transform.
        A, D, B, E, C, F = vals
        c_corner = C - 0.5 * A - 0.5 * B
        f_corner = F - 0.5 * D - 0.5 * E
        return Affine(A, B, c_corner, D, E, f_corner), path
    return None, None


def _find_first_descendant(parent, local_name):
    wanted = local_name.lower()
    for elem in parent.iter():
        if _xml_local_name(elem.tag) == wanted:
            return elem
    return None


def _double_array_from_xml(parent):
    if parent is None:
        return []
    values = []
    for elem in parent.iter():
        if _xml_local_name(elem.tag) == "double":
            nums = _numbers_from_text((elem.text or "").strip())
            if nums:
                values.append(float(nums[0]))
    return values


def _poly_design(x, y, order):
    """
    Polynomial design matrix with all x^i y^j terms where i+j <= order.
    Variables should already be normalized for numerical stability.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cols = []
    for degree in range(order + 1):
        for i in range(degree, -1, -1):
            j = degree - i
            cols.append((x ** i) * (y ** j))
    return np.stack(cols, axis=-1)


class PolynomialXY:
    """Least-squares 2D polynomial mapping (x,y) -> (X,Y)."""

    def __init__(self, src_xy, dst_xy, order):
        src_xy = np.asarray(src_xy, dtype=np.float64)
        dst_xy = np.asarray(dst_xy, dtype=np.float64)

        if src_xy.ndim != 2 or src_xy.shape[1] != 2:
            raise ValueError("src_xy must have shape (N,2)")
        if dst_xy.shape != src_xy.shape:
            raise ValueError("dst_xy must have the same shape as src_xy")

        self.order = int(order)
        self.center = src_xy.mean(axis=0)
        self.scale = src_xy.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.0

        xn = (src_xy[:, 0] - self.center[0]) / self.scale[0]
        yn = (src_xy[:, 1] - self.center[1]) / self.scale[1]
        A = _poly_design(xn, yn, self.order)

        self.coef_x, *_ = np.linalg.lstsq(A, dst_xy[:, 0], rcond=None)
        self.coef_y, *_ = np.linalg.lstsq(A, dst_xy[:, 1], rcond=None)

    def __call__(self, x, y):
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        xn = (x_arr - self.center[0]) / self.scale[0]
        yn = (y_arr - self.center[1]) / self.scale[1]
        A = _poly_design(xn, yn, self.order)
        X = np.sum(A * self.coef_x, axis=-1)
        Y = np.sum(A * self.coef_y, axis=-1)
        return X, Y


def _infer_arcgis_source_pixel_coordinates(source_xy, width, height):
    """
    ArcGIS PolynomialXform SourceGCPs often store image coordinates as:
        x = column
        y = -row
    Detect that convention from the GCP ranges.
    """
    source_xy = np.asarray(source_xy, dtype=np.float64)
    sx = source_xy[:, 0]
    sy = source_xy[:, 1]

    tol_x = max(10.0, width * 0.05)
    tol_y = max(10.0, height * 0.05)

    x_direct_score = np.mean((sx >= -tol_x) & (sx <= width + tol_x))
    y_direct_score = np.mean((sy >= -tol_y) & (sy <= height + tol_y))
    y_neg_score = np.mean((-sy >= -tol_y) & (-sy <= height + tol_y))

    if x_direct_score < 0.5:
        raise ValueError(
            "ArcGIS SourceGCP x coordinates do not resemble image pixel columns."
        )

    if y_neg_score > y_direct_score:
        pixel_xy = np.column_stack([sx, -sy])
        mode = "x=SourceX, row=-SourceY"
    else:
        pixel_xy = np.column_stack([sx, sy])
        mode = "x=SourceX, row=SourceY"

    return pixel_xy, mode


def parse_arcgis_polynomial_georef(xml_path: Path, width: int, height: int):
    """
    Parse ArcGIS ESRI GeodataXform / PolynomialXform metadata.

    Expected structure:
      <PolynomialXform>
        <PolynomialOrder>3</PolynomialOrder>
        ...
        <SourceGCPs><Double>...</Double>...</SourceGCPs>
        <TargetGCPs><Double>...</Double>...</TargetGCPs>
      </PolynomialXform>

    Returns a georef dict or None if this XML does not contain such a transform.
    """
    root = ET.parse(xml_path).getroot()

    poly_node = None
    for elem in root.iter():
        if _xml_local_name(elem.tag) == "polynomialxform":
            poly_node = elem
            break

    if poly_node is None:
        return None

    order_node = _find_first_descendant(poly_node, "polynomialorder")
    order_vals = _numbers_from_text((order_node.text or "") if order_node is not None else "")
    order = int(order_vals[0]) if order_vals else 3

    src_node = _find_first_descendant(poly_node, "sourcegcps")
    dst_node = _find_first_descendant(poly_node, "targetgcps")
    src_vals = _double_array_from_xml(src_node)
    dst_vals = _double_array_from_xml(dst_node)

    if len(src_vals) < 6 or len(dst_vals) < 6:
        return None
    if len(src_vals) % 2 != 0 or len(dst_vals) % 2 != 0:
        raise ValueError("SourceGCPs/TargetGCPs contain an odd number of coordinates.")

    source_xy = np.asarray(src_vals, dtype=np.float64).reshape(-1, 2)
    target_xy = np.asarray(dst_vals, dtype=np.float64).reshape(-1, 2)

    n = min(len(source_xy), len(target_xy))
    source_xy = source_xy[:n]
    target_xy = target_xy[:n]

    # Number of coefficients for a total-degree polynomial of this order.
    n_coeff = (order + 1) * (order + 2) // 2
    if n < n_coeff:
        raise ValueError(
            f"Polynomial order {order} needs at least {n_coeff} GCPs, but only {n} were found."
        )

    pixel_xy, source_mode = _infer_arcgis_source_pixel_coordinates(
        source_xy, width, height
    )

    forward = PolynomialXY(pixel_xy, target_xy, order)
    inverse = PolynomialXY(target_xy, pixel_xy, order)

    # Diagnostics at the actual control points.
    fx, fy = forward(pixel_xy[:, 0], pixel_xy[:, 1])
    forward_err = np.hypot(fx - target_xy[:, 0], fy - target_xy[:, 1])
    px, py = inverse(target_xy[:, 0], target_xy[:, 1])
    inverse_err = np.hypot(px - pixel_xy[:, 0], py - pixel_xy[:, 1])

    return {
        "kind": "polynomial_gcp",
        "order": order,
        "n_gcps": int(n),
        "forward": forward,
        "inverse": inverse,
        "source_mode": source_mode,
        "forward_rms_map_units": float(np.sqrt(np.mean(forward_err ** 2))),
        "forward_max_map_units": float(np.max(forward_err)),
        "inverse_rms_pixels": float(np.sqrt(np.mean(inverse_err ** 2))),
        "inverse_max_pixels": float(np.max(inverse_err)),
        "xml": str(xml_path),
    }


def polynomial_image_bounds(georef, width, height, samples_per_edge=256):
    """
    Approximate warped image bounds by densely sampling all four image edges.
    """
    n = max(8, int(samples_per_edge))
    xs = np.linspace(0.0, float(width), n)
    ys = np.linspace(0.0, float(height), n)

    cols = np.concatenate([
        xs,
        xs,
        np.zeros_like(ys),
        np.full_like(ys, float(width)),
    ])
    rows = np.concatenate([
        np.zeros_like(xs),
        np.full_like(xs, float(height)),
        ys,
        ys,
    ])

    X, Y = georef["forward"](cols, rows)
    return (
        float(np.min(X)),
        float(np.min(Y)),
        float(np.max(X)),
        float(np.max(Y)),
    )


def _apply_xy_mapping_to_geometry(geom, mapping, segmentize_pixels=None):
    if geom is None or geom.is_empty:
        return geom

    if segmentize_pixels is not None and segmentize_pixels > 0 and hasattr(geom, "segmentize"):
        geom = geom.segmentize(float(segmentize_pixels))

    def func(x, y, z=None):
        X, Y = mapping(x, y)
        if z is None:
            return X, Y
        return X, Y, z

    return shapely_transform(func, geom)


def pixel_geom_to_map(geom, georef, segmentize_pixels=128.0):
    return _apply_xy_mapping_to_geometry(
        geom,
        georef["forward"],
        segmentize_pixels=segmentize_pixels,
    )


def map_geom_to_pixel(geom, georef):
    return _apply_xy_mapping_to_geometry(
        geom,
        georef["inverse"],
        segmentize_pixels=None,
    )


def ground_truth_to_pixel_gdf(gt_gdf, georef):
    geoms = [map_geom_to_pixel(g, georef) for g in gt_gdf.geometry]
    out = gpd.GeoDataFrame(
        gt_gdf.drop(columns="geometry").copy(),
        geometry=geoms,
        crs=None,
    )
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    return out


def rasterize_ground_truth_pixel_window(
    gt_pixel_gdf,
    gt_pixel_sindex,
    win,
    out_h,
    out_w,
    all_touched=False,
):
    x = float(win.col_off)
    y = float(win.row_off)
    w = float(win.width)
    h = float(win.height)

    query_geom = box(x, y, x + w, y + h)

    try:
        idx = list(gt_pixel_sindex.query(query_geom, predicate="intersects"))
        subset = gt_pixel_gdf.iloc[idx] if idx else gt_pixel_gdf.iloc[0:0]
    except Exception:
        idx = list(gt_pixel_sindex.intersection(query_geom.bounds))
        subset = gt_pixel_gdf.iloc[idx] if idx else gt_pixel_gdf.iloc[0:0]
        if not subset.empty:
            subset = subset[subset.intersects(query_geom)]

    if subset.empty:
        return np.zeros((out_h, out_w), dtype=bool)

    # Window pixel (0,0) maps to global image pixel coordinate (x,y).
    pixel_window_transform = Affine.translation(x, y)

    gt_mask = rasterize(
        ((geom, 1) for geom in subset.geometry if geom is not None and not geom.is_empty),
        out_shape=(out_h, out_w),
        transform=pixel_window_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=all_touched,
    )
    return gt_mask.astype(bool)


def parse_jpeg_xml_georef(xml_path: Path, width: int, height: int):
    """
    Parse several common XML georeferencing patterns.

    Supported in particular:
      * GDAL/PAM style <GeoTransform> and <SRS>
      * EPSG/WKID/WKT-style CRS elements
      * north-up bounding coordinates such as xmin/xmax/ymin/ymax or
        westbc/eastbc/southbc/northbc

    Returns: (transform_or_None, crs_or_None, details_dict)
    """
    root = ET.parse(xml_path).getroot()

    elements = []
    for elem in root.iter():
        name = _xml_local_name(elem.tag)
        text_value = (elem.text or "").strip()
        elements.append((name, text_value, elem.attrib))

    transform = None
    transform_method = None
    crs = None
    crs_method = None

    # 1) GDAL GeoTransform.
    for name, value, _ in elements:
        if name in {"geotransform", "geo_transform"}:
            nums = _numbers_from_text(value)
            if len(nums) >= 6:
                # GDAL order: originX, pixelWidth, rotX, originY, rotY, pixelHeight.
                transform = Affine.from_gdal(*nums[:6])
                transform_method = "XML GeoTransform"
                break

    # 2) CRS from explicit CRS/WKT/SRS fields.
    crs_names = {
        "srs", "wkt", "crs", "spatialreference", "spatial_reference",
        "projection", "projectedcoordinatesystem", "projected_coordinate_system"
    }
    for name, value, _ in elements:
        if name not in crs_names or not value:
            continue
        try:
            crs = rasterio.crs.CRS.from_user_input(value)
            crs_method = f"XML <{name}>"
            break
        except Exception:
            match = re.search(r"EPSG\s*[:=]?\s*(\d{4,6})", value, flags=re.I)
            if match:
                try:
                    crs = rasterio.crs.CRS.from_epsg(int(match.group(1)))
                    crs_method = f"EPSG parsed from XML <{name}>"
                    break
                except Exception:
                    pass

    # 3) WKID/EPSG numeric tags.
    if crs is None:
        for name, value, _ in elements:
            if name in {"wkid", "latestwkid", "epsg", "epsgcode", "epsg_code"}:
                nums = _numbers_from_text(value)
                if nums:
                    code = int(nums[0])
                    try:
                        crs = rasterio.crs.CRS.from_epsg(code)
                        crs_method = f"XML <{name}>"
                        break
                    except Exception:
                        pass

    # 4) Search the complete XML text for EPSG:xxxx.
    if crs is None:
        xml_text = ET.tostring(root, encoding="unicode")
        match = re.search(r"EPSG\s*[:=]?\s*(\d{4,6})", xml_text, flags=re.I)
        if match:
            try:
                crs = rasterio.crs.CRS.from_epsg(int(match.group(1)))
                crs_method = "EPSG token found in XML"
            except Exception:
                pass

    # 5) Bounding-coordinate fallback for north-up imagery.
    if transform is None:
        values = {}

        aliases = {
            "xmin": "xmin", "minx": "xmin", "left": "xmin", "west": "xmin", "westbc": "xmin",
            "xmax": "xmax", "maxx": "xmax", "right": "xmax", "east": "xmax", "eastbc": "xmax",
            "ymin": "ymin", "miny": "ymin", "bottom": "ymin", "south": "ymin", "southbc": "ymin",
            "ymax": "ymax", "maxy": "ymax", "top": "ymax", "north": "ymax", "northbc": "ymax",
        }

        for name, value, attrs in elements:
            if name in aliases:
                nums = _numbers_from_text(value)
                if nums:
                    values[aliases[name]] = nums[0]

            # Also inspect XML attributes such as xmin="..." etc.
            for key, attr_value in attrs.items():
                key_name = _xml_local_name(key)
                if key_name in aliases:
                    nums = _numbers_from_text(attr_value)
                    if nums:
                        values[aliases[key_name]] = nums[0]

        if all(k in values for k in ("xmin", "ymin", "xmax", "ymax")):
            if values["xmax"] > values["xmin"] and values["ymax"] > values["ymin"]:
                transform = from_bounds(
                    values["xmin"], values["ymin"],
                    values["xmax"], values["ymax"],
                    width, height,
                )
                transform_method = "XML bounds"

    details = {
        "xml": str(xml_path),
        "transform_method": transform_method,
        "crs_method": crs_method,
    }
    return transform, crs, details


def load_effective_georeferencing(src, image_path: Path, xml_path=None, crs_override=None):
    """
    Resolve georeferencing for GeoTIFF or JPEG.

    Returns:
      georef: {"kind": "affine", "transform": Affine} OR
              {"kind": "polynomial_gcp", ...}
      crs: image/output CRS
      source_description: printable provenance
    """
    stored_transform = src.transform
    crs = src.crs
    source_parts = []

    suffix = image_path.suffix.lower()
    is_jpeg = suffix in {".jpg", ".jpeg"}

    # Non-JPEG: use the normal affine raster georeferencing.
    if not is_jpeg:
        if stored_transform is None or stored_transform == Affine.identity():
            raise ValueError("Input raster has no usable affine geotransform.")
        georef = {"kind": "affine", "transform": stored_transform}
        source_parts.append("raster metadata")

    else:
        georef = None
        xml_candidates = find_companion_xmls(image_path, xml_path)

        # Prefer ArcGIS polynomial GCP transform when present.
        for xml_used in xml_candidates:
            try:
                poly = parse_arcgis_polynomial_georef(xml_used, src.width, src.height)
            except Exception as exc:
                source_parts.append(f"{xml_used.name} (polynomial parse failed: {exc})")
                poly = None

            if poly is not None:
                georef = poly
                source_parts.append(
                    f"{xml_used.name} ArcGIS PolynomialXform "
                    f"(order={poly['order']}, GCPs={poly['n_gcps']}, "
                    f"source={poly['source_mode']}, "
                    f"forward RMS={poly['forward_rms_map_units']:.3f} map units, "
                    f"inverse RMS={poly['inverse_rms_pixels']:.3f} px)"
                )

                # Parse CRS from the same XML using the generic parser.
                try:
                    _, xml_crs, details = parse_jpeg_xml_georef(
                        xml_used, src.width, src.height
                    )
                    if xml_crs is not None:
                        crs = xml_crs
                        source_parts.append(f"CRS from {xml_used.name}: {xml_crs}")
                except Exception:
                    pass
                break

        # If no polynomial transform was found, try affine XML/world-file methods.
        if georef is None:
            transform = stored_transform

            for xml_used in xml_candidates:
                try:
                    xml_transform, xml_crs, details = parse_jpeg_xml_georef(
                        xml_used, src.width, src.height
                    )
                except Exception as exc:
                    source_parts.append(f"{xml_used.name} (parse failed: {exc})")
                    continue

                if (
                    (transform is None or transform == Affine.identity())
                    and xml_transform is not None
                ):
                    transform = xml_transform

                if crs is None and xml_crs is not None:
                    crs = xml_crs

                source_parts.append(
                    f"{xml_used.name} "
                    f"(transform={details['transform_method']}, crs={details['crs_method']})"
                )

                if transform is not None and transform != Affine.identity() and crs is not None:
                    break

            if transform is None or transform == Affine.identity():
                world_transform, world_path = read_world_file(image_path)
                if world_transform is not None:
                    transform = world_transform
                    source_parts.append(f"world file {world_path.name}")

            if transform is not None and transform != Affine.identity():
                georef = {"kind": "affine", "transform": transform}

        if georef is None:
            raise ValueError(
                "No usable JPEG georeferencing was found. The script checked ArcGIS "
                "PolynomialXform GCP metadata, affine XML metadata, and world files."
            )

    if crs_override:
        old_crs = crs
        crs = rasterio.crs.CRS.from_user_input(crs_override)
        source_parts.append(f"CRS override {old_crs} -> {crs}")

    if crs is None:
        raise ValueError(
            "A spatial transform was found, but no CRS could be resolved. "
            "Supply --image-crs EPSG:xxxx."
        )

    return georef, crs, "; ".join(source_parts)


def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = [float(x) for x in a]
    bx1, by1, bx2, by2 = [float(x) for x in b]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def prepare_ground_truth_for_image(
    gt_path: Path,
    effective_crs,
    image_bounds,
    explicit_gt_crs=None,
):
    """
    Load GT and align it to the image CRS.

    Conservative CRS auto-fix:
      * Image CRS is trusted.
      * GT stored CRS is tried first.
      * If it produces no spatial overlap, likely ETRS89/UTM and WGS84/UTM zones 29..35 are
        tested as the ACTUAL source CRS of the raw GT coordinates.
      * Only GT is reinterpreted; the image CRS is never silently changed.
    """
    gt_raw = gpd.read_file(gt_path)
    if gt_raw.empty:
        raise ValueError(f"Ground-truth shapefile is empty: {gt_path}")

    gt_raw = gt_raw[gt_raw.geometry.notna() & ~gt_raw.geometry.is_empty].copy()
    if gt_raw.empty:
        raise ValueError("No usable geometries remain in the ground-truth SHP.")

    stored_crs = gt_raw.crs

    if explicit_gt_crs:
        actual_crs = explicit_gt_crs
        gt = gt_raw.set_crs(actual_crs, allow_override=True).to_crs(effective_crs)
        score = bbox_iou(image_bounds, gt.total_bounds)
        print(
            f"Ground-truth CRS override: stored={stored_crs} | "
            f"actual={actual_crs} -> image CRS={effective_crs} | bbox overlap={score:.6f}"
        )
        return gt, actual_crs, False

    if stored_crs is None:
        stored_score = 0.0
        gt_stored = None
    else:
        try:
            gt_stored = gt_raw.to_crs(effective_crs)
            stored_score = bbox_iou(image_bounds, gt_stored.total_bounds)
        except Exception:
            gt_stored = None
            stored_score = 0.0

    # If the stored CRS already yields spatial overlap, keep it.
    if gt_stored is not None and stored_score > 0.0:
        print(
            f"Ground truth CRS accepted: stored={stored_crs} -> {effective_crs} "
            f"| bbox overlap={stored_score:.6f}"
        )
        return gt_stored, str(stored_crs), False

    best = None
    for candidate in AUTO_UTM_CANDIDATES:
        try:
            candidate_gt = (
                gt_raw
                .set_crs(candidate, allow_override=True)
                .to_crs(effective_crs)
            )
            score = bbox_iou(image_bounds, candidate_gt.total_bounds)
        except Exception:
            continue

        if best is None or score > best["score"]:
            best = {
                "crs": candidate,
                "score": float(score),
                "gdf": candidate_gt,
            }

    if best is None or best["score"] <= 0.0:
        raise ValueError(
            "Ground truth does not spatially overlap the georeferenced image, and "
            "automatic ETRS89/UTM CRS repair could not find a plausible alignment. "
            "Use --ground-truth-crs EPSG:xxxx if you know the GT's actual CRS."
        )

    print(
        f"[CRS AUTO-FIX APPLIED] Ground truth stored={stored_crs} | "
        f"interpreted as {best['crs']} -> image CRS={effective_crs} "
        f"| bbox overlap={best['score']:.6f}"
    )
    return best["gdf"], best["crs"], True


def safe_div(num, denom, eps=1e-12):
    return float(num) / float(denom + eps)


def counts_to_metrics(label, kind, counts):
    tp = int(counts["tp"])
    fp = int(counts["fp"])
    fn = int(counts["fn"])
    tn = int(counts["tn"])
    return {
        "model": label,
        "type": kind,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "tn_pixels": tn,
        "dice": safe_div(2 * tp, 2 * tp + fp + fn),
        "iou": safe_div(tp, tp + fp + fn),
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "specificity": safe_div(tn, tn + fp),
        "accuracy": safe_div(tp + tn, tp + tn + fp + fn),
    }


def update_counts(counts, pred_mask, gt_mask, valid_mask):
    pred = pred_mask & valid_mask
    gt = gt_mask & valid_mask
    counts["tp"] += int(np.count_nonzero(pred & gt))
    counts["fp"] += int(np.count_nonzero(pred & ~gt & valid_mask))
    counts["fn"] += int(np.count_nonzero(~pred & gt & valid_mask))
    counts["tn"] += int(np.count_nonzero(~pred & ~gt & valid_mask))


def rasterize_ground_truth_window(gt_gdf, gt_sindex, win, src_transform, out_h, out_w, all_touched=False):
    win_transform = rasterio.windows.transform(win, src_transform)
    left, bottom, right, top = rasterio.windows.bounds(win, src_transform)
    query_geom = box(left, bottom, right, top)

    try:
        idx = list(gt_sindex.query(query_geom, predicate="intersects"))
        subset = gt_gdf.iloc[idx] if idx else gt_gdf.iloc[0:0]
    except Exception:
        # Compatibility fallback for older GeoPandas spatial-index APIs.
        idx = list(gt_sindex.intersection(query_geom.bounds))
        subset = gt_gdf.iloc[idx] if idx else gt_gdf.iloc[0:0]
        if not subset.empty:
            subset = subset[subset.intersects(query_geom)]

    if subset.empty:
        return np.zeros((out_h, out_w), dtype=bool)

    gt_mask = rasterize(
        ((geom, 1) for geom in subset.geometry if geom is not None and not geom.is_empty),
        out_shape=(out_h, out_w),
        transform=win_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=all_touched,
    )
    return gt_mask.astype(bool)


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


def compute_valid_mask(src, win, rgb, h, w, args):
    """Decide which pixels of a source window contain real imagery.

    An alpha band is authoritative when present. Otherwise the mosaic background has to
    be detected from the pixel values themselves: orthomosaics exported to JPEG carry no
    alpha and no nodata value, so without this check the large white background areas are
    fed to the models as if they were imagery. That is far outside the training
    distribution (training tiles blank invalid pixels to black) and makes some
    architectures respond with near-1.0 probabilities over empty background.
    """
    if src.count >= 4:
        alpha = src.read(4, window=win)
        return alpha >= args.alpha_threshold

    # Rasterio's dataset mask honours an explicit nodata value / internal mask if one exists.
    try:
        valid_mask = src.dataset_mask(window=win) > 0
    except Exception:
        valid_mask = np.ones((h, w), dtype=bool)

    if valid_mask.shape != (h, w):
        valid_mask = np.ones((h, w), dtype=bool)

    if args.white_nodata is not None and args.white_nodata >= 0:
        valid_mask &= ~np.all(rgb >= args.white_nodata, axis=0)
    if args.black_nodata is not None and args.black_nodata >= 0:
        valid_mask &= ~np.all(rgb <= args.black_nodata, axis=0)

    return valid_mask


def scale_rgb_to_01(rgb, valid_mask):
    """Match the training source handling: convert RGB to float [0,1], then blank invalid pixels.

    The scale factor is taken from the source dtype rather than from the window contents.
    Testing rgb.max() per window silently skips the /255 division for any window whose
    brightest pixel happens to be 0 or 1, which turns a nearly black window into a white one.
    """
    if np.issubdtype(rgb.dtype, np.integer):
        info = np.iinfo(rgb.dtype)
        denom = 255.0 if info.max <= 255 else float(info.max)
        rgb = rgb.astype(np.float32) / denom
    else:
        rgb = rgb.astype(np.float32)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
    rgb[:, ~valid_mask] = 0.0
    return rgb


def imagenet_normalize_chw(rgb_01):
    """Match A.Normalize(mean=ImageNet, std=ImageNet, max_pixel_value=255) from the trainer."""
    return ((rgb_01.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


def mask_to_geoms(mask_full, win_transform, min_area, geometry_mapper=None):
    out = []
    mask_u8 = mask_full.astype(np.uint8) * 255
    for geom, value in shapes(mask_u8, mask=mask_u8 == 255, transform=win_transform):
        if int(value) != 255:
            continue
        geom_obj = shape(geom)
        if geom_obj.is_empty:
            continue

        if geometry_mapper is not None:
            geom_obj = geometry_mapper(geom_obj)
            if geom_obj is None or geom_obj.is_empty:
                continue

        # Area is checked after optional map transformation, so --min-area always
        # means output CRS units squared rather than raw pixels.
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
    out_dir = args.out_dir or args.input_image.parent / f"{args.input_image.stem}_model_outputs"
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
                "loss": str(ckpt_args.get("loss", "unknown")),
                "geoms": [],
                "metrics": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            }
        )

    print(f"Using device: {device} | AMP: {amp_enabled}")
    print(f"Input image: {args.input_image}")
    print(f"Output directory: {out_dir}")
    print(f"Models: {len(models)}")
    for m in models:
        print(
            f"  - {m['label']}: arch={m['arch']} encoder={m['encoder']} loss={m['loss']} "
            f"img_size={m['img_size']} checkpoint={m['path']}"
        )
    print(f"Scale path: source {args.read_size} -> saved {args.save_size} -> model checkpoint img_size")
    print("Preprocessing: [0,1] RGB -> ImageNet mean/std normalization (matches trainer)")
    nodata_bits = []
    if args.white_nodata >= 0:
        nodata_bits.append(f"RGB all >= {args.white_nodata} (white)")
    if args.black_nodata >= 0:
        nodata_bits.append(f"RGB all <= {args.black_nodata} (black)")
    print(
        "Background detection: "
        + (" and ".join(nodata_bits) if nodata_bits else "disabled (alpha band / dataset mask only)")
    )
    if amp_enabled:
        print(
            "AMP is enabled (fp16). If a model saturates to ~1.0 everywhere, re-run with --no-amp "
            "to rule out numerical overflow in the encoder/decoder."
        )

    ensemble_geoms = []
    ensemble_metrics = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    debug_windows_left = int(max(0, args.debug_windows))
    gt_gdf = None
    gt_sindex = None
    gt_pixel_gdf = None
    gt_pixel_sindex = None

    with rasterio.open(args.input_image) as src:
        if src.count < 3:
            raise ValueError(f"Expected at least 3 bands (RGB), got {src.count}")

        georef, effective_crs, georef_source = load_effective_georeferencing(
            src,
            args.input_image,
            xml_path=args.image_xml,
            crs_override=args.image_crs,
        )

        height, width = src.height, src.width

        if georef["kind"] == "affine":
            image_transform = georef["transform"]
            image_bounds = array_bounds(height, width, image_transform)
        else:
            image_transform = None
            image_bounds = polynomial_image_bounds(georef, width, height)

        print(f"Image georeferencing: {georef_source}")
        print(f"Image CRS: {effective_crs}")
        print(f"Image bounds: {image_bounds}")
        print(f"Georeferencing mode: {georef['kind']}")
        if georef["kind"] == "affine":
            print(f"Image transform: {image_transform}")
        else:
            print(
                f"Polynomial GCP diagnostics: order={georef['order']} | "
                f"GCPs={georef['n_gcps']} | "
                f"forward RMS={georef['forward_rms_map_units']:.3f} map units | "
                f"inverse RMS={georef['inverse_rms_pixels']:.3f} pixels"
            )

        if args.ground_truth_shp is not None:
            gt_gdf, gt_actual_crs, gt_crs_fixed = prepare_ground_truth_for_image(
                args.ground_truth_shp,
                effective_crs,
                image_bounds,
                explicit_gt_crs=args.ground_truth_crs,
            )
            if georef["kind"] == "polynomial_gcp":
                gt_pixel_gdf = ground_truth_to_pixel_gdf(gt_gdf, georef)
                if gt_pixel_gdf.empty:
                    raise ValueError(
                        "Ground truth became empty after inverse GCP transformation to image pixels."
                    )
                gt_pixel_sindex = gt_pixel_gdf.sindex
                gt_sindex = None
            else:
                gt_pixel_gdf = None
                gt_pixel_sindex = None
                gt_sindex = gt_gdf.sindex

            print(
                f"Ground truth: {args.ground_truth_shp} | features={len(gt_gdf)} "
                f"| comparison CRS={gt_gdf.crs} | actual source CRS={gt_actual_crs}"
            )

        total_tiles_y = (height + args.read_size - 1) // args.read_size
        total_tiles_x = (width + args.read_size - 1) // args.read_size
        total_tiles = total_tiles_y * total_tiles_x
        pbar = tqdm(total=total_tiles, desc="Inference windows", dynamic_ncols=True)

        for y in range(0, height, args.read_size):
            for x in range(0, width, args.read_size):
                h = min(args.read_size, height - y)
                w = min(args.read_size, width - x)
                win = Window(x, y, w, h)

                rgb = src.read([1, 2, 3], window=win)
                valid_mask = compute_valid_mask(src, win, rgb, h, w, args)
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

                if georef["kind"] == "affine":
                    win_transform = rasterio.windows.transform(win, image_transform)
                    geometry_mapper = None
                else:
                    # Keep polygonization in global image-pixel coordinates, then
                    # warp resulting polygon vertices through the ArcGIS polynomial.
                    win_transform = Affine.translation(float(x), float(y))
                    geometry_mapper = lambda geom: pixel_geom_to_map(
                        geom,
                        georef,
                        segmentize_pixels=args.gcp_segmentize_pixels,
                    )

                gt_mask = None
                if gt_gdf is not None:
                    if georef["kind"] == "affine":
                        gt_mask = rasterize_ground_truth_window(
                            gt_gdf,
                            gt_sindex,
                            win,
                            image_transform,
                            h,
                            w,
                            all_touched=args.gt_all_touched,
                        )
                    else:
                        gt_mask = rasterize_ground_truth_pixel_window(
                            gt_pixel_gdf,
                            gt_pixel_sindex,
                            win,
                            h,
                            w,
                            all_touched=args.gt_all_touched,
                        )
                    gt_mask &= valid_full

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

                    if debug_windows_left > 0:
                        inside = probs_full[valid_full]
                        if inside.size:
                            print(
                                f"[debug] window x={x} y={y} valid={valid_fraction:.2%} "
                                f"{m['label']}: p_min={inside.min():.3f} p_mean={inside.mean():.3f} "
                                f"p_max={inside.max():.3f} positive={float((inside >= args.threshold).mean()):.2%}"
                            )

                    m["geoms"].extend(mask_to_geoms(model_mask, win_transform, args.min_area, geometry_mapper=geometry_mapper))
                    if gt_mask is not None:
                        update_counts(m["metrics"], model_mask, gt_mask, valid_full)

                    if not args.no_ensemble:
                        probs_for_ensemble.append(probs_full)

                if not args.no_ensemble and probs_for_ensemble:
                    mean_probs = np.mean(np.stack(probs_for_ensemble, axis=0), axis=0)
                    ensemble_mask = mean_probs >= ensemble_threshold
                    ensemble_geoms.extend(mask_to_geoms(ensemble_mask, win_transform, args.min_area, geometry_mapper=geometry_mapper))
                    if gt_mask is not None:
                        update_counts(ensemble_metrics, ensemble_mask, gt_mask, valid_full)

                if debug_windows_left > 0:
                    debug_windows_left -= 1

                pbar.update(1)
                pbar.set_postfix(valid=f"{valid_fraction:.2%}")

        pbar.close()
        crs = effective_crs

    # 1) Separate shapefile for each model.
    cleaned_model_gdfs = []
    for m in models:
        out_shp = out_dir / f"{args.input_image.stem}__{m['label']}.shp"
        gdf = write_model_shp(
            m["geoms"], crs, out_shp,
            label=m["label"], arch=m["arch"], encoder=m["encoder"],
            threshold=args.threshold, min_area=args.min_area,
        )
        m["output_gdf"] = gdf
        if gdf is not None and not gdf.empty:
            cleaned_model_gdfs.append(gdf)

    # 2) Combined overlay: all individual model polygons in one shapefile, tagged by model.
    if cleaned_model_gdfs:
        combined = gpd.GeoDataFrame(
            pd.concat(cleaned_model_gdfs, ignore_index=True),
            geometry="geometry",
            crs=crs,
        )
        combined_path = out_dir / f"{args.input_image.stem}__all_models_overlay.shp"
        combined.to_file(combined_path)
        print(f"[combined] Wrote {len(combined)} tagged polygons to {combined_path}")
    else:
        print("[combined] No individual model polygons were available to combine.")

    # 3) Mean-probability ensemble: one consensus-like segmentation from all models.
    if not args.no_ensemble:
        ensemble_path = out_dir / f"{args.input_image.stem}__ensemble_mean.shp"
        write_ensemble_shp(
            ensemble_geoms, crs, ensemble_path,
            threshold=ensemble_threshold, n_models=len(models), min_area=args.min_area,
        )

    # 4) If ground truth was provided, write a comparison overlay and a metrics CSV.
    if gt_gdf is not None:
        comparison_parts = []
        for m in models:
            gdf = m.get("output_gdf")
            if gdf is not None and not gdf.empty:
                part = gdf[["geometry"]].copy()
                part["source"] = m["label"]
                comparison_parts.append(part)

        gt_part = gt_gdf[["geometry"]].copy()
        gt_part["source"] = "ground_truth"
        comparison_parts.append(gt_part)

        if comparison_parts:
            comparison = gpd.GeoDataFrame(
                pd.concat(comparison_parts, ignore_index=True), geometry="geometry", crs=crs
            )
            comparison_path = out_dir / f"{args.input_image.stem}__models_plus_ground_truth.shp"
            comparison.to_file(comparison_path)
            print(f"[comparison] Wrote models + ground truth to {comparison_path}")

        metric_rows = []
        for m in models:
            row = counts_to_metrics(m["label"], "individual", m["metrics"])
            row.update({
                "architecture": m["arch"],
                "encoder": m["encoder"],
                "loss": m["loss"],
                "threshold": float(args.threshold),
            })
            metric_rows.append(row)

        if not args.no_ensemble:
            row = counts_to_metrics("ensemble_mean", "ensemble", ensemble_metrics)
            row.update({
                "architecture": "ensemble",
                "encoder": "mixed",
                "loss": "mixed",
                "threshold": float(ensemble_threshold),
            })
            metric_rows.append(row)

        metrics_df = pd.DataFrame(metric_rows)
        metrics_path = out_dir / f"{args.input_image.stem}__metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        print(f"[metrics] Wrote evaluation table to {metrics_path}")
        print("\nEvaluation against ground truth:")
        print(metrics_df[["model", "dice", "iou", "precision", "recall", "accuracy"]].to_string(index=False))

    print("Done.")


if __name__ == "__main__":
    run()
