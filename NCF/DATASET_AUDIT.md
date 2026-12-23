# Dataset audit and split evidence

The following figures were computed from the CSV files bundled in `data/raw/`.

## Supplied files

| File | Rows |
|---|---:|
| train.csv | 800,193 |
| test.csv | 200,016 |
| users.csv | 6,040 |
| items.csv | 3,883 |
| sample_submission.csv | 200,016 |

## Rating and coverage

- Training rating mean: 3.6172186
- Training rating standard deviation (sample): 1.1102448
- Rating counts: 1: 42,310; 2: 81,962; 3: 205,202; 4: 280,962; 5: 189,757
- Users in train/test: 6,040 / 6,040
- Items in train/test: 3,667 / 3,535
- Test users unseen in train: 0
- Test rows whose item is unseen in train: 54, covering 39 distinct item IDs
- Train matrix density against the metadata catalogue: about 3.41%

## Evidence for user-wise temporal holdout

For each user, let `n_all = n_train + n_test`. In the supplied files, every one of the 6,040 users satisfies:

`n_test == round(0.2 * n_all)`

For each user, the maximum training `day` is also no later than the minimum test `day`:

- `train_max_day < test_min_day`: 110 users
- `train_max_day == test_min_day`: 5,930 users
- `train_max_day > test_min_day`: 0 users

The global day ranges overlap (`train`: 0–1035; `test`: 0–1039), so the evidence is consistent with a user-wise time holdout rather than one global cutoff.

This is strong empirical evidence, not proof of the original generator implementation. The `day` column has day-level granularity only; same-day ordering cannot be recovered. The package therefore uses a seeded random tie-break among same-day records.

## Internal split produced by the default package settings

Using `val_ratio=0.20`, seed 42, and the package's per-user temporal split:

- Fit rows: 640,166
- Validation rows: 160,027
- Users in fit/validation: 6,040 / 6,040
- Items in fit: 3,627
- Validation cold-item rows: 45, across 40 distinct item IDs
- Validation users absent from fit: 0
- User-level temporal boundary violations: 0

The internal validation set is intended for model selection and blending weight estimation. Do not use `test.csv` ratings (they are not supplied) for any training or model-selection decision.
