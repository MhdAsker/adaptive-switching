# Reproducibility

The source is organized under `src/electricity_moe/` for data, features, models, regimes,
online decisions, backtesting, evaluation, trading and visualization. Entry points are under
`scripts/`, configurations under `configs/`, tests under `tests/`, the dashboard under
`dashboard/`, and Overleaf sources under `paper/`. Store raw and processed data, registries
and run bundles under the indicated local directories. The project keeps licensed market
files and commercial artifacts out of Git.

## Installation and verification

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,dashboard]"
python -m pytest -q
python -m ruff check .
```

Python 3.11 or later is supported. The software verification environment used Python 3.12.
No exchange credentials are required for tests, methodological figures or the empty dashboard.

## Licensed research workflow

1. Obtain licensed EPEX or otherwise authorized German continuous trades or official ID1
   indices. Obtain archived issue-time fundamentals and a dated quote/depth feed for the
   executable-market simulation. Use the independent [data audit](data_availability_audit.md)
   and [execution schema](trading_execution_model.md) to review file permissions and units.
2. Normalize vendor product labels, timezones and trade corrections, retaining raw data and
   per-source provenance. The optional CLI consolidates an audited trade export and writes
   a checksum sidecar. Build point-in-time snapshots by joining documented vintages using the
   Phase 1 as-of functions. Preserve the release and availability evidence for every input.
3. Keep the final forecast and economic intervals reserved. Validate and train on the
   development input. The [training guide](model_training.md) defines the manifest and
   [snapshot dictionary](data_dictionary.md) defines feature timestamps.
4. Develop and freeze the Phase 3 protocol, render the reserved forecasts once, then freeze
   and replay economics on separate development and reserved market bundles. The economic
   replay uses audited fixed listings and never consumes the Phase 3 scored file as a
   decision input. The scored bundle supports offline accuracy and regime attribution.

```powershell
python scripts/research_data.py ingest-trades $products $trades $targets --publication-delay-minutes $delay
python scripts/research_data.py validate $developmentSnapshots
python scripts/research_data.py features $developmentSnapshots $featureAudit
python scripts/train_experts.py $developmentSnapshots --manifest $developmentManifest --test-start $testStart --output $phase2
python scripts/run_phase3.py develop --phase2 $phase2 --validation-start $validationStart --test-end $testEnd --output $phase3
python scripts/run_phase3.py final --development $phase3 --phase2 $phase2 --snapshots $allSnapshots --manifest $forecastManifest
python scripts/run_phase4.py develop --phase3 $phase3 --market $validationMarket --output $phase4 --sensitivity
python scripts/run_phase4.py final --phase3 $phase3 --market $testMarket --output $phase4
python scripts/analyze_research.py "$phase3/final"
python scripts/analyze_research.py "$phase4/final" --economic
python scripts/publication_assets.py --phase3 "$phase3/final" --phase4 "$phase4/final"
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Set the PowerShell variables to audited paths and explicit ISO-8601 UTC cutoffs. The default
economic config requests quote mode. Select `index_proxy` in a copied configuration and pass
`--config` during development only when a verified index history exists and executable
quotes are unavailable. The final CLI restores development settings and checks source, rule
version and compatibility with the reserved Phase 3 interval. Review incomplete and
unsupported runs in `coverage.parquet`. A dashboard can also be opened locally before data
acquisition to confirm its empty state.

The receipts record file digests, model version, configuration, seed, package versions,
UTC timestamps and a Git commit when available. Record the repository revision used for
each new run.
The economic receipt and Phase 3 freeze also store source-code hashes. Capture
`python -m pip freeze` alongside a formal research run for full environment replication.
The [paper README](../paper/README.md) provides the LaTeX build and figure export commands.
