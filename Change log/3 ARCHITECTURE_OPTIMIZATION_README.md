# NCF architecture optimization patch (EXP061–073)

Prerequisite: the previous `ncf_feature_engineering_patch.zip` and regularization patch are installed. Apply at `/workspace/NCF`. This patch updates only `movie_ncf/model.py`, the validation/full prediction entry points, adds tests, eight YAML files and a runner. Back up existing source/config before overwriting. Do not apply while training jobs are running. Keep the `py312` environment; no new dependencies.

## Model settings

Under `model`:
- `architecture: neumf` (legacy independent GMF/MLP tables), `shared_neumf` (shared tables, same learnable GMF head), `mf_residual` (shared tables, explicit dot product plus MLP residual).
- `output_mode: linear` (legacy) or `sigmoid` (mean-calibrated bounded 1–5 regression).
- `embedding_init_std: 0.02` (legacy), 0.05, or 0.10. Only user/item latent factor tables change; biases remain zero, side embeddings stay at std=0.02.

Sigmoid maps raw score x using p0=(mu-1)/4, scale=4*p0*(1-p0), z0=logit(p0), rating=1+4*sigmoid(z0+(x-mu)/scale). For numerical safety p0 is clamped to [1e-6,1-1e-6]. The mean and derivative at x=mu are preserved for the normal interior rating mean. No label rescaling and no BCE. Trainer MSE, RMSE, early stopping, and prediction clipping remain unchanged. Shared embeddings are regularized once per table per interaction; no duplicate parameter registration. Keeping lambda=0.05 across architectures is an initial comparison, not equal total regularization; retune after architecture selection.

## Run

```
conda activate py312
cd /workspace/NCF
python -m pytest -q
mkdir -p logs
nohup bash scripts/run_architecture_experiments.sh core > logs/architecture_core.log 2>&1 < /dev/null &
echo $! > logs/architecture_core.pid
```

Use `combo` after core, or `all` instead of core+combo. Runner uses flock and the prior feature runner's lock, skips experiments with all expected artifacts, reruns incomplete ones; does not prevent manually started jobs. Do not run concurrently on the same GPU. All configs derive from actual EXP038: seed 42, same split, history_mode=genre (LOO train, frozen fit statistics for validation), year embedding, original side feature encoding, 32-d embeddings, [128,64,32], dropout .2, lr .001, batch 2048, L2 .05, 100 epochs with patience 10. The existing baseline is not overwritten.

| experiment | architecture | output | ID init std |
|---|---|---|---|
| exp061_shared_embedding | shared_neumf | linear | .02 |
| exp062_mf_residual | mf_residual | linear | .02 |
| exp063_sigmoid_mse | neumf | sigmoid | .02 |
| exp067_init005 | neumf | linear | .05 |
| exp068_init010 | neumf | linear | .10 |
| exp071_mf_residual_sigmoid | mf_residual | sigmoid | .02 |
| exp072_mf_residual_sigmoid_init005 | mf_residual | sigmoid | .05 |
| exp073_mf_residual_sigmoid_init010 | mf_residual | sigmoid | .10 |

New checkpoints store model options. To reconstruct: `HybridNeuMF(ck['cardinalities'], global_mean=ck['global_mean'], **ck['model_config'])`, then `load_state_dict`. For final full-data prediction, use the corresponding YAML with `scripts/train_full_predict.py`; the script retains the previous fixed-epoch/fixed-LR final retraining behavior (if the validation LR had already decreased, consider explicitly replaying the schedule in a later experiment). Old default checkpoints retain their exact parameter names/shapes. Do not load a legacy independent checkpoint into a shared model.

This is an offline rating prediction experiment; no temporal-prefix modification is made. LOO historical features do not guarantee strict chronological isolation. All new results should be compared on the same split; independent holdout/multiple seeds needed before drawing generalization conclusions. At most one deep learner may be selected for the final course blend.

Validation performed locally: 46 CPU unit tests, legacy default exact state/forward/penalty comparison, combined MF-residual+sigmoid+std=.05 two-epoch validation and full training on a 20-user subset of original data, 1372 test predictions passing ID/range checks, both checkpoint types restored. No server GPU run or full-data new RMSE claims.
