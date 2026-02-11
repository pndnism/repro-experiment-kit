#!/usr/bin/env python3
"""
leakage_sanity.py - Basic leakage detection tests.

Usage:
    # Check with synthetic data
    python scripts/leakage_sanity.py --data examples/minimal/synthetic_data.csv --config examples/minimal/config_timeseries_split.yaml

    # Verbose output
    python scripts/leakage_sanity.py --data path/to/data.csv --config path/to/config.yaml --verbose
"""

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_csv_data(path: Path) -> tuple[list[str], list[dict]]:
    """Load CSV data and return headers and rows."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        rows = list(reader)
    return headers, rows


def parse_float(s: str) -> float | None:
    """Safely parse float from string."""
    if not s or s.strip() == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def compute_correlation(x: list[float], y: list[float]) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n < 2:
        return 0.0

    mean_x = sum(x) / n
    mean_y = sum(y) / n

    num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    den_x = sum((xi - mean_x) ** 2 for xi in x) ** 0.5
    den_y = sum((yi - mean_y) ** 2 for yi in y) ** 0.5

    if den_x == 0 or den_y == 0:
        return 0.0

    return num / (den_x * den_y)


def compute_rank_correlation(x: list[float], y: list[float]) -> float:
    """Compute Spearman rank correlation (Information Coefficient)."""
    n = len(x)
    if n < 2:
        return 0.0

    # Convert to ranks
    def to_ranks(values):
        sorted_idx = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        for rank, idx in enumerate(sorted_idx):
            ranks[idx] = rank
        return ranks

    rank_x = to_ranks(x)
    rank_y = to_ranks(y)

    return compute_correlation(rank_x, rank_y)


class LeakageSanityChecker:
    """Check for common data leakage patterns."""

    def __init__(self, config: dict[str, Any], verbose: bool = False):
        self.config = config
        self.verbose = verbose
        self.results: list[dict] = []

    def check_feature_target_naming(self) -> bool:
        """Check if any feature name contains target name or suspicious keywords."""
        features_config = self.config.get("features", {})
        target_config = features_config.get("target", {})
        target_name = target_config.get("name", "").lower()

        columns = features_config.get("columns", [])
        # Keywords that suggest future data when at START of feature name
        suspicious_prefixes = ["future_", "forward_", "next_", "target_", "label_", "y_"]
        # Keywords that suggest future data anywhere in name
        suspicious_anywhere = ["_future", "_forward", "_target", "_label"]

        passed = True
        for col in columns:
            if isinstance(col, dict):
                feature_name = col.get("name", "").lower()
            else:
                feature_name = str(col).lower()

            # Check if feature name contains target name
            if target_name and target_name in feature_name:
                self.results.append({
                    "check": "FEATURE_TARGET_NAMING",
                    "status": "FAIL",
                    "message": f"Feature '{feature_name}' contains target name '{target_name}'",
                })
                passed = False
                continue

            # Check for suspicious prefixes (feature starts with these)
            for prefix in suspicious_prefixes:
                if feature_name.startswith(prefix):
                    self.results.append({
                        "check": "SUSPICIOUS_FEATURE_NAME",
                        "status": "WARNING",
                        "message": f"Feature '{feature_name}' starts with suspicious prefix '{prefix}'",
                    })
                    break

            # Check for suspicious substrings anywhere
            for keyword in suspicious_anywhere:
                if keyword in feature_name:
                    self.results.append({
                        "check": "SUSPICIOUS_FEATURE_NAME",
                        "status": "WARNING",
                        "message": f"Feature '{feature_name}' contains suspicious keyword '{keyword}'",
                    })
                    break

        if passed:
            self.results.append({
                "check": "FEATURE_TARGET_NAMING",
                "status": "PASS",
                "message": "No feature names contain target name",
            })

        return passed

    def check_feature_target_correlation(
        self, data: list[dict], feature_columns: list[str], target_column: str
    ) -> bool:
        """Check correlation between features and target."""
        # Extract target values
        target_values = []
        feature_values = {col: [] for col in feature_columns}

        for row in data:
            target_val = parse_float(row.get(target_column, ""))
            if target_val is None:
                continue

            # Check all features have values
            all_features_valid = True
            row_features = {}
            for col in feature_columns:
                val = parse_float(row.get(col, ""))
                if val is None:
                    all_features_valid = False
                    break
                row_features[col] = val

            if all_features_valid:
                target_values.append(target_val)
                for col in feature_columns:
                    feature_values[col].append(row_features[col])

        if len(target_values) < 10:
            self.results.append({
                "check": "FEATURE_TARGET_CORRELATION",
                "status": "SKIP",
                "message": f"Insufficient data points ({len(target_values)})",
            })
            return True

        # Check correlations
        high_correlation_threshold = 0.5
        passed = True

        for col in feature_columns:
            corr = abs(compute_correlation(feature_values[col], target_values))
            if corr > high_correlation_threshold:
                self.results.append({
                    "check": "HIGH_CORRELATION",
                    "status": "WARNING",
                    "message": f"Feature '{col}' has high correlation with target: {corr:.3f}",
                })
                if corr > 0.8:
                    passed = False

        if passed:
            self.results.append({
                "check": "FEATURE_TARGET_CORRELATION",
                "status": "PASS",
                "message": f"No features with correlation > {high_correlation_threshold}",
            })

        return passed

    def run_shuffle_test(
        self, data: list[dict], feature_columns: list[str], target_column: str, seed: int = 42
    ) -> bool:
        """
        Run shuffle test: if shuffling labels doesn't destroy correlation,
        there may be leakage (features contain target info).
        """
        random.seed(seed)

        # Extract valid data points
        valid_data = []
        for row in data:
            target_val = parse_float(row.get(target_column, ""))
            if target_val is None:
                continue

            features_valid = all(
                parse_float(row.get(col, "")) is not None for col in feature_columns
            )
            if features_valid:
                valid_data.append({
                    "features": [parse_float(row.get(col, "")) for col in feature_columns],
                    "target": target_val,
                })

        if len(valid_data) < 50:
            self.results.append({
                "check": "SHUFFLE_TEST",
                "status": "SKIP",
                "message": f"Insufficient data for shuffle test ({len(valid_data)} rows)",
            })
            return True

        # Compute original correlation (using mean of feature correlations as proxy)
        targets = [d["target"] for d in valid_data]
        original_correlations = []

        for i, col in enumerate(feature_columns):
            feature_vals = [d["features"][i] for d in valid_data]
            corr = abs(compute_rank_correlation(feature_vals, targets))
            original_correlations.append(corr)

        mean_original_corr = sum(original_correlations) / len(original_correlations) if original_correlations else 0

        # Shuffle targets and recompute
        shuffled_targets = targets.copy()
        random.shuffle(shuffled_targets)

        shuffled_correlations = []
        for i, col in enumerate(feature_columns):
            feature_vals = [d["features"][i] for d in valid_data]
            corr = abs(compute_rank_correlation(feature_vals, shuffled_targets))
            shuffled_correlations.append(corr)

        mean_shuffled_corr = sum(shuffled_correlations) / len(shuffled_correlations) if shuffled_correlations else 0

        # Analysis
        if self.verbose:
            print(f"\nShuffle Test Details:")
            print(f"  Original mean |correlation|: {mean_original_corr:.4f}")
            print(f"  Shuffled mean |correlation|: {mean_shuffled_corr:.4f}")

        # If shuffled correlation is still high, there might be issues
        if mean_shuffled_corr > 0.1:
            self.results.append({
                "check": "SHUFFLE_TEST",
                "status": "WARNING",
                "message": f"Shuffled correlation still notable: {mean_shuffled_corr:.3f} (expected ~0)",
            })
            return False
        else:
            drop_ratio = (mean_original_corr - mean_shuffled_corr) / max(mean_original_corr, 0.001)
            self.results.append({
                "check": "SHUFFLE_TEST",
                "status": "PASS",
                "message": f"Correlation dropped {drop_ratio*100:.1f}% when labels shuffled (expected)",
            })
            return True

    def check_temporal_feature_alignment(self, data: list[dict]) -> bool:
        """
        Basic check: verify that features don't use future dates.
        This is a naming/config check, not a computation check.
        """
        features_config = self.config.get("features", {})
        columns = features_config.get("columns", [])

        issues = []
        for col in columns:
            if isinstance(col, dict):
                lookback = col.get("lookback")
                name = col.get("name", "unknown")
                if lookback is not None and lookback <= 0:
                    issues.append(f"Feature '{name}' has lookback={lookback} (should be > 0)")

        if issues:
            for issue in issues:
                self.results.append({
                    "check": "TEMPORAL_ALIGNMENT",
                    "status": "FAIL",
                    "message": issue,
                })
            return False
        else:
            self.results.append({
                "check": "TEMPORAL_ALIGNMENT",
                "status": "PASS",
                "message": "All features have positive lookback periods",
            })
            return True

    def run_all_checks(self, data: list[dict] | None = None) -> bool:
        """Run all leakage sanity checks."""
        self.results = []

        # Config-based checks (no data needed)
        naming_ok = self.check_feature_target_naming()
        temporal_ok = self.check_temporal_feature_alignment(data or [])

        # Data-based checks (need data)
        if data:
            features_config = self.config.get("features", {})
            columns = features_config.get("columns", [])
            target_config = features_config.get("target", {})
            target_column = target_config.get("name", "")

            feature_columns = []
            for col in columns:
                if isinstance(col, dict):
                    feature_columns.append(col.get("name", ""))
                else:
                    feature_columns.append(str(col))

            correlation_ok = self.check_feature_target_correlation(data, feature_columns, target_column)
            shuffle_ok = self.run_shuffle_test(data, feature_columns, target_column)
        else:
            self.results.append({
                "check": "DATA_CHECKS",
                "status": "SKIP",
                "message": "No data provided - skipping data-based checks",
            })
            correlation_ok = True
            shuffle_ok = True

        return all([naming_ok, temporal_ok, correlation_ok, shuffle_ok])

    def print_report(self):
        """Print formatted report."""
        print("\nLeakage Sanity Check Results")
        print("=" * 40)

        status_symbols = {"PASS": "✓", "FAIL": "✗", "WARNING": "⚠", "SKIP": "○"}

        for result in self.results:
            symbol = status_symbols.get(result["status"], "?")
            print(f"[{symbol}] {result['check']}: {result['message']}")

        # Summary
        print()
        fails = sum(1 for r in self.results if r["status"] == "FAIL")
        warnings = sum(1 for r in self.results if r["status"] == "WARNING")

        if fails > 0:
            print(f"Overall: LIKELY LEAKAGE ({fails} failures, {warnings} warnings)")
            print("Review the failures above before trusting results.")
        elif warnings > 0:
            print(f"Overall: REVIEW NEEDED ({warnings} warnings)")
            print("Check the warnings - they may indicate subtle issues.")
        else:
            print("Overall: LIKELY CLEAN")
            print("No obvious leakage detected. Manual review still recommended.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run leakage sanity checks on experiment configuration and data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to data CSV file (optional, enables data-based checks)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )

    args = parser.parse_args()

    try:
        # Load config
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        config = load_config(config_path)

        # Load data if provided
        data = None
        if args.data:
            data_path = Path(args.data)
            if not data_path.is_absolute():
                data_path = PROJECT_ROOT / data_path
            _, data = load_csv_data(data_path)
            print(f"Loaded {len(data)} rows from {data_path}")

        # Run checks
        checker = LeakageSanityChecker(config, verbose=args.verbose)
        all_passed = checker.run_all_checks(data)
        checker.print_report()

        return 0 if all_passed else 1

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
