# Chronological backtesting protocol

Phase 2 creates purged, genuinely out-of-sample expert forecasts using nested chronological
training and validation. Phase 3 replays those immutable forecasts and reveals each outcome
according to the observation column. Earlier out-of-sample pairs supply priors and the static
comparators only if their targets matured before the replay segment. Earlier forecasts whose
observations fall inside the replay segment can remain pending. The engine preserves time
ordering across model versions and delivery days.

| Strategies | Implementation |
|---|---|
| B01–B04 | Persistence, day-ahead, regularized linear, pooled XGBoost from Phase 2 |
| B05–B07 | Validation-selected static expert, equal mixture, validation-optimized simplex mixture |
| B08–B11 | Error-only hard, fundamental-only hard, error-only soft, fundamental-only soft |
| B12–B15 | Combined hard/soft, then drift-aware hard/soft |
| Hedge | Fixed-share exponential weights with the fundamental gate |
| Oracle | Hindsight minimum absolute expert error on complete cases, included in offline diagnostics |

Use the development command on an audited Phase 2 artifact directory. Choose a validation start
after an earlier calibration history and freeze the final end before scoring. The reserved
start comes from Phase 2. Forecasts and outcomes at or beyond the respective segment end stay
outside that segment's scored sample. A forecast near the end can have an eligible issuance
with a label that is still outstanding. Coverage includes these forecasts.

```powershell
python scripts/run_phase3.py develop --phase2 $phase2Run --validation-start $validationStart --test-end $reservedEnd --output $phase3Run
python scripts/run_phase3.py final --development $phase3Run --phase2 $phase2Run --snapshots $auditedSnapshots --manifest $auditedManifest
```

The first command writes `frozen.json` with code and Phase 2 input SHA-256 digests, the
development configuration, the selected candidate, the static comparator choices and both
reserved boundaries. Development rankings for the chosen sensitivity candidate are exploratory,
since the same validation rows rank settings. The predefined benchmark family is carried
forward separately from the additional selected policy. The final command verifies the freeze
and writes the single `final/` output under that run. It accepts a Phase 2-format snapshot
Parquet and a matching market and methodology manifest that covers training history and the
reserved interval. Snapshot provenance must be audited upstream.

The default fits each expert once at the start of the holdout from labels then observable.
`--retrain-days` declares a schedule during development and `--rolling-days` limits the
lookback at each scheduled fit. Both use the Phase 2 recipe chosen in development and keep its
parameters fixed during final refits. Models remain fixed between cuts. Model cutoffs and then
available data constrain predictions. Forecast rows, the artifact manifest and config versions
preserve the data and code lineage. Observations from inside the final period can enter later
scheduled fits or online updates only after publication. This is a predeclared sequential
evaluation, with a fixed-model default.
