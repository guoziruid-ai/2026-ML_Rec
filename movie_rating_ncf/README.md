# Movie Rating Prediction — Hybrid NeuMF / NCF

A runnable PyTorch project for the course Movie Rating Prediction dataset. It uses the supplied `train.csv`, `test.csv`, `users.csv`, `items.csv`, and `sample_submission.csv`.

> This package implements **one deep-learning base learner** (Hybrid NeuMF/NCF) for the assignment. It exports validation/test predictions in an ID-keyed format so the team can blend them with Bias, KNN, and SVD. The final course submission should be the team's blended prediction, not this NCF-only output.

## 1. Dataset layout

The package includes the five supplied CSV files under `data/raw/` so it can run immediately after installing dependencies.

| File | Rows | Role |
|---|---:|---|
| `train.csv` | 800,193 | Explicit ratings, target `rating` in [1, 5] |
| `test.csv` | 200,016 | Prediction rows, no rating label |
| `users.csv` | 6,040 | `gender`, `age_group`, `occupation` |
| `items.csv` | 3,883 | `year`, multi-valued `genres` |
| `sample_submission.csv` | 200,016 | Required `id,rating` layout |

The training rating mean is approximately 3.6172. In the supplied test set, no user is unseen, while 39 item IDs are unseen in `train.csv` (54 test rows). For those unseen items, the ID embedding maps to UNK=0 and the model can still use year/genre metadata.

## 2. Model architecture

The model is an explicit-rating adaptation of NeuMF:

- **GMF branch:** independent user/item ID embeddings followed by element-wise product.
- **MLP branch:** another pair of ID embeddings concatenated with side features, then an MLP.
- **Side information:** gender, age group, occupation, release year, 18-dimensional genre multi-hot vector, and standardized `log1p(day)`.
- **Bias terms:** global mean + user bias + item bias.
- **Prediction head:** linear regression output; training objective is MSE, evaluation metric is clipped RMSE on [1, 5].

This is intentionally not the original implicit-feedback NCF objective. No negative sampling, BCE, HR@K, or NDCG training objective is used because the course task predicts explicit 1–5 ratings and is evaluated by RMSE.

## 3. Split protocol

`train.csv` is split internally using **Per-User Temporal Split**:

1. Group records by `user_id`.
2. Sort each user by `day` ascending.
3. When a user has multiple ratings on the same day, apply a seeded random tie-breaker because the provided file has no within-day timestamp.
4. Hold out `round(0.2 * user_rating_count)` latest records for validation, retaining at least one fit record per user.

The source data strongly exhibits a similar user-wise 80/20 split: every user has a test fraction equal to `round(20% of that user's combined train+test records)`, and for all 6,040 users `max(train.day) <= min(test.day)`. However, the original within-day ordering cannot be recovered from the provided `day` column. The internal split is therefore a reproducible approximation of the source split, not an exact reconstruction of its hidden tie-breaking rule.

All learned ID maps and the day normalization statistics are fit on the fit portion only. User/item metadata vocabularies are fit from the supplied metadata tables, which are available for both train and test at prediction time. Validation/test-only item IDs map to ID index 0.

## 4. Environment setup

Recommended Python: 3.10 or 3.11.

### CPU installation

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install torch               # CPU build is sufficient for a smoke test
pip install -r requirements.txt
pip install -e .
```

### NVIDIA GPU installation

Install the PyTorch build matching the server's CUDA driver/runtime from the official PyTorch selector first: https://pytorch.org/get-started/locally/

Then:

```bash
pip install -r requirements.txt
pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Do not install a second CPU-only PyTorch build over the CUDA-enabled build.

## 5. Run the project

Run commands from the project root.

### A. Inspect data

```bash
python scripts/01_eda.py --data-dir data/raw
```

### B. Train and validate NCF

```bash
python scripts/train_validate.py --config configs/ncf.yaml
```

Main outputs:

- `artifacts/ncf_best_validation.pt`: best validation checkpoint and selected epoch.
- `artifacts/feature_processor_validation.json`: validation feature maps.
- `outputs/ncf_val_predictions.csv`: `id,rating_true,rating_pred`.
- `outputs/ncf_training_history.csv`: epoch-level train/validation metrics.
- `outputs/ncf_validation_metrics.json`: best epoch, RMSE, parameter count, device.
- `outputs/split_summary.json`: split diagnostics.
- `outputs/internal_split_ids.csv`: exact `id,split` membership (`fit` or `val`) for sharing the same split with the team's Bias/KNN/SVD implementations.

### C. Retrain on all `train.csv` and predict `test.csv`

```bash
python scripts/train_full_predict.py --config configs/ncf.yaml
```

By default, the script uses the best epoch selected in validation and retrains a fresh model on all 800,193 training rows. To override the epoch count:

```bash
python scripts/train_full_predict.py --config configs/ncf.yaml --epochs 15
```

Main outputs:

- `artifacts/ncf_full.pt`
- `artifacts/feature_processor_full.json`
- `outputs/ncf_test_predictions.csv`: `id,rating_pred` in test row order.

### D. Check the NCF prediction file

```bash
python scripts/check_predictions.py \
  --data-dir data/raw \
  --prediction outputs/ncf_test_predictions.csv
```

The output file is a **base-model prediction**, not the final assignment submission. Join it with other models by `id`, learn blending weights on the internal validation set, and then blend test predictions.

## 6. Initial hyperparameters

`configs/ncf.yaml` is a conservative starting point, not a tuned optimum:

| Parameter | Initial value | Suggested search |
|---|---:|---|
| GMF/MLP ID embedding dim | 32 | 16, 32, 64 |
| MLP hidden layers | 128, 64, 32 | 64-32; 128-64-32; 256-128-64 |
| Dropout | 0.20 | 0.0, 0.1, 0.2, 0.3 |
| Batch size | 1,024 | 512, 1,024, 2,048 |
| Learning rate | 0.001 | 0.0003, 0.001, 0.003 |
| Weight decay | 1e-5 | 1e-6, 1e-5, 1e-4 |
| Epoch limit | 40 | Early stopping |
| Patience | 6 | 4–8 |
| ID dropout | 0.00 | optional 0.01–0.05 ablation |

First establish a stable baseline. Change one group of parameters at a time and compare validation RMSE. ID dropout is disabled by default; test it as an ablation rather than assuming it helps.

## 7. Compute requirements

This is a small recommender model compared with current LLM/CV workloads:

- 800k labelled interactions; internal fit set is about 640k rows.
- 6,040 users, 3,667 train-seen items, 18 genres.
- With 32-dimensional ID embeddings and the default MLP, the model has 654,268 trainable parameters (the exact count is printed by the training script).
- The dense feature arrays and model weights are small; data loading and embedding lookups dominate more than GPU memory capacity.

Recommended rentals:

| Tier | Suggested machine | Use case |
|---|---|---|
| Minimum | 4 vCPU, 8 GB RAM, CPU only | Smoke test, one or two runs, slower tuning |
| Good value | 8 vCPU, 16 GB RAM, one RTX 3090 24 GB / RTX A5000 24 GB / L4 24 GB | Recommended for repeated experiments |
| Comfortable | 8–16 vCPU, 32 GB RAM, one RTX 4090 24 GB | Faster repeated experiments, also useful for other coursework |

For this project, one GPU is enough. No multi-GPU, A100, H100, NVLink, or 80 GB VRAM is justified. If cost is the priority, a CPU instance can run the code; a GPU is mainly useful to shorten repeated hyperparameter and ablation runs. Keep at least 20–30 GB disk for the environment, data, checkpoints, and logs.

Estimated planning envelope (not a benchmark guarantee): a single 24 GB consumer/datacenter GPU should be sufficient for batch size 1,024–4,096. A first validation run with early stopping is likely to be measured in minutes rather than hours; allow a few hours of rental time for environment setup, multiple seeds, hyperparameter experiments, and final full-data retraining. Exact runtime depends strongly on provider CPU, GPU generation, storage speed, DataLoader settings, and selected epochs. Benchmark the first 2–3 epochs before committing to a long rental.

See also [`SERVER_GUIDE.md`](SERVER_GUIDE.md) for the machine specification and a CPU timing smoke benchmark.

## 8. References and what to borrow

These repositories/notebooks are reference material, not drop-in code for this assignment:

1. **PyTorch NCF implementation:** https://github.com/yihong-chen/neural-collaborative-filtering — useful separation of `gmf.py`, `mlp.py`, `neumf.py`, data preparation, and engine. Its README describes implicit feedback, negative sampling, HR/NDCG, so do not copy its objective directly.
2. **NVIDIA NCF PyTorch:** https://github.com/NVIDIA/DeepLearningExamples/tree/master/PyTorch/Recommendation/NCF — useful engineering reference for a NeuMF training recipe and GPU execution. NVIDIA explicitly describes the benchmark as implicit feedback; adapt only architecture/training engineering concepts.
3. **RecBole NeuMF docs:** https://recbole.io/docs/user_guide/model/general/neumf.html — useful reference for MF/MLP embedding sizes and NeuMF configuration. Its documented NCF task is based on implicit-feedback collaborative filtering.
4. **Kaggle MovieLens 20M NCF:** https://www.kaggle.com/code/gpreda/neural-collaborative-filtering-movielens-20m — useful notebook-level walkthrough. Its page reports a P100 run around 51m 41s on MovieLens 20M; that is a different dataset/objective/environment, so it is not a direct runtime estimate for this package.
5. **Kaggle PyTorch NCF on MovieLens 100K:** https://www.kaggle.com/code/shahrukhkhan/rec-sys-neural-collaborative-filtering-pytorch — compact notebook for the GMF/MLP/NeuMF concept; it is an implicit ranking task and much smaller than this dataset.
6. **Hybrid explicit-rating example:** https://github.com/noornashef/Movie-Recommendation-System — README describes NeuMF, content features, user-wise holdout, and rating regression, but it also uses BPR pretraining, title/tag data, and WRMSE. Treat it as a design reference, not as an exact match.
7. **Traditional rating-prediction benchmark:** https://github.com/silasmcas/movielens-recommender-benchmark — useful for Bias, item/user KNN, explicit MF, temporal split, and RMSE comparisons; it is LensKit-based, not a PyTorch NCF implementation.

## 9. Important caveats

- The original NCF paper and many reference implementations are designed for implicit feedback. This package changes the final layer/objective to explicit rating regression because the course task provides 1–5 ratings and evaluates RMSE.
- The provided `day` field has day-level resolution only. Same-day order is unknown; the internal split randomizes same-day ties with a fixed seed.
- No rating-derived user/item aggregates are included in the first version, avoiding target leakage. Add such features only with fold-safe or time-safe construction.
- Do not fit user/item ID maps on validation/test IDs. Unknown IDs map to 0; metadata can still be used.
- Final assignment score must be calculated on the Kaggle private test set; local validation RMSE is only a model-selection estimate.
