"""Read forecasting metrics or recompute paired economic comparisons."""

import argparse
from pathlib import Path

import pandas as pd

from electricity_moe.evaluation.economics import compare_daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--economic", action="store_true")
    args = parser.parse_args()
    if args.economic:
        summary = pd.read_parquet(args.run / "summary.parquet")
        daily = pd.read_parquet(args.run / "daily.parquet")
        complete = set(summary.loc[summary["status"].eq("complete"), "strategy"])
        print(summary.to_string(index=False))
        print(compare_daily(daily.loc[daily["strategy"].isin(complete)]).to_string(index=False))
    else:
        for name in ("evaluation", "statistical_tests"):
            table = pd.read_parquet(args.run / f"{name}.parquet")
            print(table.loc[table["slice"].eq("overall")].to_string(index=False))


if __name__ == "__main__":
    main()
