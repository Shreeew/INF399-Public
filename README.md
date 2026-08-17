

## Layout

```
data_prep/    Build the training tile grid and export image/label PNG tiles from a raster.
training/     Train a single model (train_river_seg.py) or run per-model HPO (optimize.py).
prediction/   Run trained checkpoints over full orthomosaics and write wet-area shapefiles.
evaluation/   Compare a prediction shapefile against ground truth (vector-level metrics).
docs/         Example command lines used for this thesis's actual training/HPO runs.
```

## Pipeline order

1. **data_prep** — for each scene, build a tile grid over the source raster
   (`build_grid.py`), then extract resized PNG image/label tile pairs for the
   `train` and `val` splits (`tiles_from_grid.py`). `check_tif_geo.py` is a
   standalone sanity check you can run at any point to confirm a raster is properly
   georeferenced and that a shapefile's bounds overlap it.
2. **training** — point `train_river_seg.py` at the folder of scene tile directories
   (see "Expected data layout" below) and train one architecture/encoder/loss
   combination per run. `optimize.py` wraps the same trainer in an Optuna search to tune
   learning rate, weight decay, batch size, scheduler, and (optionally) encoder per
   architecture.
3. **prediction** — pick the prediction script that matches your input: a single GeoTIFF,
   a GeoTIFF split across several tiles, or a GeoTIFF/JPEG needing a CRS fix or JPEG
   georeferencing recovery. Each takes one or more trained checkpoints and writes a
   shapefile per model plus a mean-probability ensemble shapefile.
4. **evaluation** — `compare_prediction_to_ground_truth.py` gives a quick polygon-level
   Dice/IoU/precision/recall readout for a single prediction shapefile against ground
   truth, independent of the pixel-level metrics the `prediction/*_with_gt_*` scripts
   already compute during inference.

## Expected data layout (training)

```
<data-root>/<scene>/tiles_<split>_*/img_png/*.png
<data-root>/<scene>/tiles_<split>_*/lbl_png/*.png   (0=land, 1=water, 255=ignore)
```


## Quick start

```bash
pip install -r requirements.txt

# 1. Data prep (repeat per scene)
python data_prep/build_grid_buffer.py --img path/to/scene.cog.tif --river-shp path/to/river.shp --out path/to/scene_grid.npz
python data_prep/tiles_from_grid_buffer.py --img path/to/scene.cog.tif --river-shp path/to/river.shp --grid path/to/scene_grid.npz --split train --out-dir path/to/train_val/scene/tiles_train_
python data_prep/tiles_from_grid_buffer.py --img path/to/scene.cog.tif --river-shp path/to/river.shp --grid path/to/scene_grid.npz --split val   --out-dir path/to/train_val/scene/tiles_val_

# 2. Train one model
python training/train_river_seg.py --data-root path/to/train_val --model unet --encoder resnet50 --epochs 60

# 3. Predict over a full orthomosaic with 4 checkpoints
python prediction/predict_tif_with_gt_to_shp_4models_crsfix.py \
    --checkpoints unet_best.pth fpn_best.pth deeplabv3plus_best.pth manet_best.pth \
    --input-tif path/to/scene.tif --ground-truth-shp path/to/wetted_area.shp



See `docs/usage_examples.md` for the fuller command lines 


