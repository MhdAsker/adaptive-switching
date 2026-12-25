from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from electricity_moe.visualization.eda import generate_real_intraday_eda


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA from verified real intraday data")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frame = (
        pd.read_parquet(args.input)
        if args.input.suffix.lower() == ".parquet"
        else pd.read_csv(args.input)
    )
    for path in generate_real_intraday_eda(frame, args.output):
        print(path)


if __name__ == "__main__":
    main()

