"""Ingest authorized trades, validate snapshots, or build expert feature matrices."""

import argparse
import hashlib
import json
from pathlib import Path

from electricity_moe.data.ingestion import LocalTabularSource
from electricity_moe.data.transform import build_id1_style_targets
from electricity_moe.features.expert_inputs import build_expert_features


def load(path):
    return LocalTabularSource(path).fetch()[0]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    ingest = commands.add_parser("ingest-trades")
    ingest.add_argument("products", type=Path)
    ingest.add_argument("trades", type=Path)
    ingest.add_argument("output", type=Path)
    ingest.add_argument("--publication-delay-minutes", required=True, type=int)
    for action in ("validate", "features"):
        command = commands.add_parser(action)
        command.add_argument("input", type=Path)
        if action == "features":
            command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "ingest-trades":
        if args.publication_delay_minutes < 0:
            parser.error("publication delay must be nonnegative")
        products, trades = load(args.products), load(args.trades)
        if trades.duplicated().any():
            parser.error("Resolve duplicate rows against vendor trade IDs before aggregation")
        table = build_id1_style_targets(
            products, trades, publication_delay_minutes=args.publication_delay_minutes
        )
        table["data_kind"] = "transaction"
        table["bidding_zone"] = "DE_LU"
        provenance = {
            "products": digest(args.products),
            "transactions": digest(args.trades),
            "publication_delay_minutes": args.publication_delay_minutes,
        }
    else:
        source = load(args.input)
        matrix = build_expert_features(source)
        provenance = {"input": digest(args.input), "rows": len(matrix)}
        if args.action == "validate":
            print(
                json.dumps(
                    {**provenance, "missing_features": matrix.isna().sum().to_dict()}, indent=2
                )
            )
            return
        table = source[["forecast_issued_at", "delivery_start"]].join(matrix)
    manifest = args.output.with_suffix(".provenance.json")
    if args.output.exists() or manifest.exists():
        parser.error("choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.output, index=False)
    manifest.write_text(
        json.dumps({**provenance, "output": digest(args.output)}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
