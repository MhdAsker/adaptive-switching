from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a CSV/Parquet dataset without modifying it")
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    frame = (
        pd.read_parquet(args.input)
        if args.input.suffix.lower() == ".parquet"
        else pd.read_csv(args.input)
    )
    report = {
        "path": str(args.input.resolve()),
        "rows": len(frame),
        "columns": list(frame.columns),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "missing_by_column": {column: int(frame[column].isna().sum()) for column in frame},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

