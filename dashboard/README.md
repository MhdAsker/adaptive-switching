# Local research dashboard

From the repository root, install the optional dashboard dependencies and launch.

```powershell
python -m pip install -e ".[dashboard]"
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

In the sidebar, enter saved Phase 2, Phase 3 and Phase 4 run directories. The viewer reads
existing Parquet and JSON files. Use the forecast date filters and policy or strategy selectors
to inspect a saved run. Views are populated according to the available data. The optional
`market_overview.parquet` table carries forecast fundamentals and volatility when supplied by
the upstream run. For files with restrictive licenses, keep the server bound to localhost.
