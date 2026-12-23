# EXP082 — Paper-faithful HCF-MFGB reproduction

Target project root: `/workspace/NCF`

## Architecture

This experiment intentionally removes the previous EXP080 enhancements:
- no NCF branch;
- no MF + Deep Residual;
- no temporal bias;
- no genre-preference/history features;
- no residual XGBoost target.

It follows the paper's architecture:

1. PyTorch SVD++ temporary rating prediction.
2. Cosine-similarity-based Item_Avg.
3. Cosine-similarity-based U_Avg.
4. Global average rating.
5. K-Means genre cluster (5 clusters).
6. K-Means demographic cluster (5 clusters).
7. XGBoost direct rating regression.

Paper reference:
https://www.techscience.com/cmc/v86n2/64807/html

## Paper parameter alignment

MovieLens 1M parameter tables:
- SVD++: 200 factors, 80 epochs, lr=0.003, reg=0.005.
- K-Means: 5 clusters for genre and demographics, random_state=42.
- XGBoost: 800 estimators, lr=0.015, max_depth=7, subsample=0.9,
  colsample_bytree=0.9, reg_alpha=0.01, reg_lambda=0.05, gamma=0.1,
  min_child_weight=3, random_state=42, n_jobs=1.

PyTorch Adam is retained as requested. Mini-batches (default 65,536 rows) are
used so Adam performs multiple updates per epoch; this is closer to the iterative
training regime of standard SVD++ implementations. The paper does not specify
the optimizer implementation details for SVD++; therefore this is an
implementation-level adaptation, not a claim of optimizer-level reproduction.

## Similarity aggregation note

The paper gives cosine-similarity equations and the Figure 1 outputs
`Item_Avg` and `U_Avg`, but does not fully specify the aggregation details.
This patch uses similarity-weighted rating averages:

Item_Avg(u,i) = sum_j sim(i,j) * r(u,j) / sum_j sim(i,j) * I(u,j)

U_Avg(u,i) = sum_v sim(u,v) * r(v,i) / sum_v sim(u,v) * I(v,i)

Self-similarity diagonals are set to zero. Similarities are calculated from
the prefix rating matrix only; target-fold ratings are not inserted.

## OOF and split policy

The project Per-User Temporal Split is retained for validation. Within the
fit split, five chronological folds are assigned separately for each user,
keeping all same-day records together. Fold 0 is warm-up; folds 1–4 generate
forward-chaining OOF features. This avoids feeding an in-sample SVD++ prediction
for a row into XGBoost.

The paper does not report a temporal OOF procedure; this is a leakage-control
adaptation required by the competition's temporal split.

## Install/check

The current environment should already contain torch, scipy, scikit-learn,
xgboost, pandas, numpy and pyyaml. Check:

```bash
python - <<'PY'
import torch, scipy, sklearn, xgboost, pandas, yaml
print(torch.__version__, scipy.__version__, sklearn.__version__, xgboost.__version__)
print("CUDA:", torch.cuda.is_available())
PY
```

## Deploy

Upload `exp082_hcf_mfgb_paper_patch.zip` to `/workspace`, then:

```bash
cd /workspace/NCF
conda activate py312

unzip -o /workspace/exp082_hcf_mfgb_paper_patch.zip -d /workspace/NCF

python -m pytest -q tests/test_hcf_mfgb_paper.py
python -m pytest -q
```

## Run validation

Foreground:

```bash
python -u scripts/run_hcf_mfgb_paper.py \
  --mode validate \
  --config configs/experiments/exp082_hcf_mfgb_paper.yaml
```

Background:

```bash
mkdir -p logs
nohup bash scripts/run_hcf_mfgb_paper.sh validate \
  > logs/exp082_hcf_mfgb_paper_validate.log 2>&1 < /dev/null &
echo $! > logs/exp082_hcf_mfgb_paper_validate.pid
tail -f logs/exp082_hcf_mfgb_paper_validate.log
```

## Outputs

- `outputs/experiments/exp082_hcf_mfgb_paper/hcf_paper_validation_metrics.json`
- `outputs/experiments/exp082_hcf_mfgb_paper/hcf_paper_val_predictions.csv`
- `outputs/experiments/exp082_hcf_mfgb_paper/hcf_paper_oof_features.csv`
- `outputs/experiments/exp082_hcf_mfgb_paper/hcf_paper_feature_importance.csv`
- `artifacts/experiments/exp082_hcf_mfgb_paper/hcf_paper_xgboost.json`
- `artifacts/experiments/exp082_hcf_mfgb_paper/hcf_paper_svdpp.pt`

## Kaggle submission after validation

Only after validation is complete:

```bash
nohup bash scripts/run_hcf_mfgb_paper.sh full \
  > logs/exp082_hcf_mfgb_paper_full.log 2>&1 < /dev/null &
echo $! > logs/exp082_hcf_mfgb_paper_full.pid
```

Submission:
`outputs/experiments/exp082_hcf_mfgb_paper/submission_exp082_hcf_mfgb_paper.csv`
