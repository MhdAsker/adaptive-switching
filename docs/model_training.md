# Training and experiment tracking

The local entry point is `scripts/train_experts.py`. Use a development-only audited Parquet
and JSON manifest. Keep reserved test targets in a separate file. The runner also excludes rows
at or beyond the reserved test issuance cutoff and excludes labels that mature at or beyond it.

```powershell
python scripts/train_experts.py data/processed/development.parquet --manifest data/metadata/development.json --test-start <ISO-8601-UTC-boundary> --output artifacts/phase2/run_001
```

Provide manifest keys `source`, `license_basis`, `methodology_version`,
`availability_audit`, `target` and `sha256`. Target is `epex_id1_15m` for official index
rows (`data_kind=index`) or `id1_style_15m` for audited trade aggregates
(`data_kind=transaction`). Quoted manifest text documents upstream verification. The CLI
checks the SHA-256 against the input file. Review snapshot source records and the Phase 1
target reconciliation before building the manifest. Choose dates after checking coverage.

1. Use contiguous, nonoverlapping outer-validation blocks with expanding or rolling
   training and a configurable purge gap. Fit only on finite labels observable by the cutoff.
2. Reserve the tail of each training block for inner chronological validation. Remove inner
   training labels arriving after the inner boundary. Tune pooled XGBoost on all three
   objectives and the shared seeded parameter list using early stopping on unweighted MAE.
3. Use the pooled-selected objective for all five experts within that fold. Each expert
   searches the same number of tree configurations at each of four weight strengths. Ridge
   uses a similarly sized penalty search. Refit using selected round counts on eligible outer
   training data and score only the future validation block. The static expert identity is
   chosen on the first inner validation and carried forward. Its own parameters can be refit.
4. Score conditional slices using relevance bounds and tail thresholds from each training
   fold. Report per-model coverage and an all-model paired panel. Resample whole UTC days
   for descriptive 95% MAE and paired loss-difference intervals. Dependence across days
   and small regime sample sizes warrant longer-block sensitivity before inference.

Each output is staged in a temporary sibling directory. The completed run contains
`run.json` with configuration, source manifest, package versions, fold cutoffs, missingness,
relevance bounds, objective/weight/tree candidates, rounds, inner scores and fit times.
`models/fold_NNN/<expert>/model.ubj` contains a booster. Adjacent `metadata.json` records its
schema and measured fit and inference times. `ridge.joblib` is a local scikit-learn artifact.
Use trusted local artifacts for deserialization. The experiment root stores validation
Parquet tables and `figures/` with PNGs. Keep licensed outputs under ignored paths.

Early stopping uses the validation iteration count and the final models refit for exactly
those rounds. TreeSHAP uses that same fitted range. [XGBoost prediction and SHAP API](https://xgboost.readthedocs.io/en/release_3.2.0/python/python_api.html#xgboost.Booster.predict).
