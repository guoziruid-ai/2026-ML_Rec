# EXP081 — Strict Temporal-Prefix HistoryFeatures

## Why this patch exists

The previous `HistoryFeatures` implementation used Leave-One-Out (LOO):
it removed the current training row from user/item aggregates, but still used
other fit rows that could occur *after* the current row's day. This is not a
causal historical feature and creates a train/inference mismatch.

## New semantics

For every query row with day `t`, history aggregates include only fit-partition
interactions with `day < t`.

- Fit rows: every row is queried against the other fit interactions, but all
  same-day interactions are excluded.
- Validation rows: history comes only from the fit partition and only from
  days strictly earlier than the validation row.
- Test rows: history comes only from the full train partition and only from
  days strictly earlier than the test row.
- Query-row labels are never read by `transform`, even when `training=True`.
- Same-day interactions are excluded because source timestamps have day-level
  granularity and do not reveal within-day ordering.

The public API is unchanged:
`HistoryFeatures(mode).fit(frame, genres).transform(frame, genres, training=...)`.

Feature widths are preserved:
- `counts`: 2
- `stats`: 6
- `genre`: 6 + number_of_genres (24 for the current 18-genre vocabulary)

Global prior mean and second moment are also temporal prefixes. When there is no
earlier global history, the fixed fallback prior is mean=3.0 and second moment=10.0.

## Serialization and old artifacts

The new `HistoryFeatures` state uses a versioned compressed NPZ payload inside
the existing JSON processor state. This keeps `FeatureProcessor.save/load`
compatible with the new implementation without writing large nested Python
lists.

Old serialized LOO states do not contain event days, so they cannot be safely
converted to temporal-prefix history. Loading such a state raises an explicit
error. Refit `FeatureProcessor` from the raw fit partition instead.

**Important:** old EXP062 checkpoints were trained with LOO features. Do not
evaluate those weights with the new temporal-prefix features. Run EXP081 from
scratch with the same MF + Deep Residual architecture and hyperparameters.
Keep EXP062 outputs unchanged as the historical reference.

## Deploy

Run from `/workspace/NCF`:

```bash
unzip -o exp081_history_prefix_patch.zip -d /workspace/NCF
conda activate py312
python -m pytest -q
```

Start validation:

```bash
mkdir -p logs
nohup bash scripts/run_exp081_history_prefix.sh validate \
  > logs/exp081_temporal_prefix_history.log 2>&1 < /dev/null &
echo $! > logs/exp081_temporal_prefix_history.pid
```

Watch:

```bash
tail -f logs/exp081_temporal_prefix_history.log
```

Expected outputs:

```text
artifacts/experiments/exp081_temporal_prefix_history/
  feature_processor_validation.json
  ncf_best_validation.pt

outputs/experiments/exp081_temporal_prefix_history/
  split_summary.json
  ncf_validation_metrics.json
  ncf_val_predictions.csv
  ncf_training_history.csv
```

After validation, use the best epoch reported in
`ncf_validation_metrics.json` for full-data retraining:

```bash
bash scripts/run_exp081_history_prefix.sh full <BEST_EPOCH>
```

## Interpretation

Compare EXP081 against EXP062 on the exact same internal temporal split.
Because the feature semantics changed, EXP081 is a new experiment; do not
compare its training loss directly with EXP062's old training loss.

Also rerun HCF-MFGB after this patch if its feature pipeline uses
`FeatureProcessor`/`HistoryFeatures`. An EXP080 run that started before this
patch loaded the old Python module and should be treated as an old-feature
result, not as an EXP081 result.
