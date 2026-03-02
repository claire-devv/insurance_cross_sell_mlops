"""
Generate a data‑drift report using Evidently.

This script compares the distribution of features in a reference dataset
(typically your training data) to a production dataset (a new batch of
customer records) and outputs an HTML report summarising drift statistics.

Example usage:

    python monitoring.py --reference data/train.csv --production data/live.csv --out report.html
"""

import argparse
from pathlib import Path
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a data drift report")
    parser.add_argument("--reference", type=str, required=True, help="Path to the reference CSV dataset")
    parser.add_argument("--production", type=str, required=True, help="Path to the production CSV dataset")
    parser.add_argument("--out", type=str, default="drift_report.html", help="Output HTML file for the report")
    return parser.parse_args()


def main():
    args = parse_args()
    ref_path = Path(args.reference)
    prod_path = Path(args.production)
    out_path = Path(args.out)

    # Load datasets
    ref_data = pd.read_csv(ref_path)
    prod_data = pd.read_csv(prod_path)

    # Generate data drift report
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_data, current_data=prod_data)
    report.save_html(out_path)
    print(f"Data drift report saved to {out_path}")


if __name__ == "__main__":
    main()