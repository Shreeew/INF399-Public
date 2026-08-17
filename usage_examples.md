# Example command lines

These are the command lines used to produce this thesis's training, HPO,
and loss-ablation results. Paths are placeholders — replace `path\to\...` with your own
locations. All commands are PowerShell, run from inside `training/`.

## Stage 1 — baseline sweep across architectures and seeds

Trains all eight architectures with a fixed ResNet-50 encoder, three seeds each, for a
first cross-architecture comparison.

```powershell
$outRoot = "path\to\training_out"
$models = @("unet","unetplusplus","manet","linknet","fpn","pspnet","pan","deeplabv3plus")
foreach ($m in $models) {
    foreach ($s in 42,43,44) {
        Write-Host "==== Training $m (seed $s) ====" -ForegroundColor Cyan
        python train_river_seg.py --data-root "path\to\train_val" --model $m --encoder resnet50 --epochs 60 --batch-size 12 --lr 1e-4 --img-size 512 --scheduler cosine --seed $s --out "$outRoot\${m}_resnet50_seed${s}.pth"
    }
}
```

## Stage 2 — hyperparameter optimization

A quick smoke test first, to check the search loop end-to-end before committing to a full
run:

```powershell
cd "path\to\river-segmentation\training"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
python optimize.py `
  --data-root "path\to\train_val" `
  --models unet `
  --out-dir "path\to\optimize_smoke_out\hpo_smoketest" `
  --trials 2 --hpo-epochs 3 --final-epochs 0 `
  --batch-choices 12 --num-workers 6 --seed 42
```

Then the full search over the three strongest architectures from stage 1, retraining each
winner to 100 epochs:

```powershell
cd "path\to\river-segmentation\training"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
python optimize.py `
  --data-root "path\to\train_val" `
  --models deeplabv3plus fpn unet `
  --out-dir "path\to\optimize_out\hpo" `
  --trials 30 --hpo-epochs 30 --final-epochs 100 `
  --batch-choices 12,16 --num-workers 6 --seed 42
```

## Stage 3 — loss ablation

Retrains the best config found in stage 2 for U-Net and FPN (both with the `mit_b2`
transformer encoder) across four loss functions, holding every other hyperparameter fixed
at the HPO-selected values.

```powershell
cd "path\to\river-segmentation\training"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$outRoot = "path\to\training_out\loss_ablation_unet"
foreach ($loss in "bce_dice","tversky","focal_tversky","lovasz") {
    Write-Host "==== U-Net loss: $loss ====" -ForegroundColor Cyan
    python train_river_seg.py --data-root "path\to\train_val" --model unet --encoder mit_b2 `
      --lr <best-lr-from-hpo> --weight-decay <best-weight-decay-from-hpo> `
      --batch-size 12 --scheduler cosine --img-size 512 --epochs 100 --seed 42 `
      --loss $loss --out "$outRoot\unet_mit_b2_$loss.pth"
}
```

```powershell
cd "path\to\river-segmentation\training"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$outRoot = "path\to\training_out\loss_ablation_fpn"
foreach ($loss in "bce_dice","tversky","focal_tversky","lovasz") {
    Write-Host "==== FPN loss: $loss ====" -ForegroundColor Cyan
    python train_river_seg.py --data-root "path\to\train_val" --model fpn --encoder mit_b2 `
      --lr <best-lr-from-hpo> --weight-decay <best-weight-decay-from-hpo> `
      --batch-size 12 --scheduler cosine --img-size 512 --epochs 100 --seed 42 `
      --loss $loss --out "$outRoot\fpn_mit_b2_$loss.pth"
}
```

`<best-lr-from-hpo>` / `<best-weight-decay-from-hpo>` come from the per-model
`*_best_params.json` file `optimize.py` writes into `--out-dir` after stage 2.
