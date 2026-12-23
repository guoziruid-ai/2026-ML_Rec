# EXP062 Kaggle submission helper

This is a root-overlay patch for the project directory `/workspace/NCF`.

## Selected model

EXP062 MF + Deep Residual, Linear output:
- embedding_dim: 32
- hidden_dims: [128, 64, 32]
- dropout: 0.2
- embedding_init_std: 0.02
- embedding_l2: 0.05
- history_mode: genre
- seed: 42
- full-data final training: 7 epochs (the best epoch recorded for EXP062)
- temporal bias: disabled, matching EXP062

## Install

Upload this ZIP to `/workspace/NCF`, then run:

```bash
cd /workspace/NCF
unzip -o exp062_kaggle_submission_patch.zip
conda activate py312
```

The ZIP overlays only these paths:
- `configs/experiments/exp062_submission_full.yaml`
- `scripts/make_submission.py`
- `scripts/run_exp062_submission.sh`

It does not overwrite the existing model, data, experiment checkpoints, or training scripts.

## Run

```bash
cd /workspace/NCF
bash scripts/run_exp062_submission.sh
```

Or run detached:

```bash
cd /workspace/NCF
mkdir -p logs
nohup bash scripts/run_exp062_submission.sh > logs/exp062_submission.log 2>&1 < /dev/null &
echo $! > logs/exp062_submission.pid
```

The runner uses the existing `scripts/train_full_predict.py` to retrain the selected EXP062 architecture on all `data/raw/train.csv` rows for 7 epochs, predict `data/raw/test.csv`, then map predictions by `id` into the original `data/raw/sample_submission.csv` template. The final output is `/workspace/NCF/submission.csv`.

Intermediate outputs:
- `outputs/submission_exp062_full/ncf_test_predictions.csv`
- `outputs/submission_exp062_full/ncf_full_training.json`
- `artifacts/submission_exp062_full/ncf_full.pt`
- `artifacts/submission_exp062_full/feature_processor_full.json`

The submission builder checks ID coverage, uniqueness, row count, original sample-submission column order, missing values, finite predictions, and rating range [1, 5].

The actual `submission.csv` is generated only after running the training/prediction command against the server-side project and data. No prediction values are fabricated in this patch.
