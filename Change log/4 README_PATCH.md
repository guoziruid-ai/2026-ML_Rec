# Temporal Bias + Residual Architecture Patch (EXP074–077)

Target repository: `guoziruid-ai/2026-ML_Rec`

Base branch: `main`

Base commit inspected: `bd87d83cb5c20dada82628121bb8e9d8ab7921d1b87547680c7fcec073f49a05` (2026-12-21)

This is a root-relative overlay patch for the experiment project at `/workspace/NCF`. The project root contains `movie_ncf/`, `scripts/`, `configs/`, `tests/`, and `data/`. It preserves raw data, split logic, existing configs, checkpoints, outputs, and previous experiment records. Back up the five replaced files before applying the overlay.

## What is added

- Explicit time-aware biases: global time-bin bias `b_t`, user drift `alpha_u * dev_u(t)`, and item-by-time-bin bias `b_{i,k}`.
- Fit-only temporal statistics: time-bin edges and per-user mean day are fitted from the internal fit split only. Validation/test days are transformed using those frozen statistics; future days are clamped to the last fit-derived bin.
- `gated_mf_residual`: `MF + sigmoid(gate(x)) * residual(x)`.
- `nfm_bi_residual`: `MF + MLP(BI(fields))`, where `BI = 1/2 * ((sum fields)^2 - sum(fields^2))`.
- `mf_only`: pure MF + temporal bias backbone for pretraining.
- Staged experiment: MF pretraining -> frozen-MF residual warm-up -> joint fine-tuning with a smaller MF learning rate.
- Temporal regularization (`training.temporal_l2`) and per-module LR overrides for staged fine-tuning.

The legacy `neumf`, `shared_neumf`, and `mf_residual` parameter layouts are kept unchanged when temporal bias is disabled. EXP062 remains the no-temporal reference and is not overwritten.

## Apply on server

The experiment root is `/workspace/NCF` (not `/workspace/NCF/movie_rating_ncf`). Upload this ZIP into `/workspace/NCF` and run every command below from that directory. The ZIP paths are relative to this project root.

```bash
cd /workspace/NCF

# 1) Back up the five files that this overlay replaces.
mkdir -p backups/temporal_residual_patch
cp movie_ncf/model.py backups/temporal_residual_patch/model.py.bak
cp movie_ncf/data.py backups/temporal_residual_patch/data.py.bak
cp movie_ncf/trainer.py backups/temporal_residual_patch/trainer.py.bak
cp scripts/train_validate.py backups/temporal_residual_patch/train_validate.py.bak
cp scripts/train_full_predict.py backups/temporal_residual_patch/train_full_predict.py.bak

# 2) Overlay the patch at /workspace/NCF.
unzip -o temporal_residual_patch_workspace_root.zip

# 3) Activate the same environment used for EXP062/EXP071.
conda activate py312

# 4) Run tests from the project root.
python -m pytest -q
```

## Start experiments

Run all four experiments serially. Keep the working directory at `/workspace/NCF`; do not `cd` into a nested `movie_rating_ncf/` directory. The runner shares the existing `logs/feature_experiments.lock` and refuses a second runner.

```bash
cd /workspace/NCF
mkdir -p logs
nohup bash scripts/run_temporal_residual_experiments.sh all > logs/temporal_residual_runner.log 2>&1 < /dev/null &
echo $! > logs/temporal_residual_runner.pid
```

Or run subsets from the same root:

```bash
bash scripts/run_temporal_residual_experiments.sh temporal  # EXP074 only
bash scripts/run_temporal_residual_experiments.sh residual  # EXP075 + EXP076
bash scripts/run_temporal_residual_experiments.sh staged    # EXP077 only
```

Monitor from `/workspace/NCF`:

```bash
tail -f logs/temporal_residual_runner.log
# In another terminal:
tail -f logs/exp074_mf_residual_temporal.log
```

## Experiment matrix

| Experiment | Model | Temporal bias | Training |
|---|---|---:|---|
| EXP074 | MF + Linear Residual | Yes | Standard |
| EXP075 | Gated MF Residual | Yes | Standard |
| EXP076 | NFM Bi-Interaction Residual | Yes | Standard |
| EXP077 | MF Pretraining + Residual Fine-tuning | Yes | 3-stage |

All four use seed 42, the same per-user temporal validation split, the same `history_mode: genre`, embedding dimension 32, hidden dimensions `[128, 64, 32]`, batch size 2048, and the EXP062 regularization starting point. Do not run these experiments concurrently on one GPU.

## Output locations

Each experiment writes to isolated directories:

- `artifacts/experiments/<experiment>/`
- `outputs/experiments/<experiment>/`
- `logs/<experiment>.log`

Compare `ncf_validation_metrics.json` and aligned `ncf_val_predictions.csv`. EXP074 isolates the incremental value of explicit temporal biases against EXP062. EXP075/076 compare residual architectures with temporal bias held constant. EXP077 additionally reports the MF pretrain, residual warm-up, and joint fine-tuning validation RMSEs in `staged_training_metrics.json`.

## Important interpretation notes

1. The existing `day` side feature remains enabled, as in EXP062. The new temporal-bias module adds explicit global, user-drift, and item-time-bin bias terms; it is not a replacement of the original day feature.
2. The new time-bin edges, global mean day, and per-user mean day are fit only from the internal fit split. They are persisted in `feature_processor_validation.json` and reused unchanged for validation.
3. EXP077 is currently a validation/model-selection workflow. Do not use the ordinary `train_full_predict.py` with EXP077 as though it repeated the three-stage strategy; full-data staged retraining should be added after selecting the best staged schedule from validation.
4. EXP074–076 can use the patched `train_full_predict.py` after validation has selected the epoch count. Do not infer a test RMSE from validation metrics.
5. The new architectures are experimental candidates, not guaranteed improvements. Compare RMSE, grouped error, parameter count, and multi-seed stability before selecting a final model.
