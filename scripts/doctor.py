#!/usr/bin/env python3
"""
doctor.py - Self-diagnosis tool for experiment runs.

Usage:
    # Check config before running
    python scripts/doctor.py --config configs/my_experiment.yaml

    # Check completed run
    python scripts/doctor.py --run-id run_20250101_120000_abc12345

    # Full diagnosis with verbose output
    python scripts/doctor.py --config configs/my_experiment.yaml --verbose
"""

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class Severity(Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"
    OK = "OK"


@dataclass
class DiagnosticResult:
    check: str
    severity: Severity
    message: str
    details: str = ""


class ExperimentDoctor:
    """Diagnoses experiment configurations and runs for common issues."""

    ALLOWED_CV_METHODS = {"expanding_window", "rolling_window", "walk_forward"}
    FORBIDDEN_CV_METHODS = {"kfold", "stratified", "shuffle", "random", "leave_one_out"}
    REQUIRED_FIELDS = {
        "experiment": ["name"],
        "data": ["manifest", "train_start", "train_end", "test_start", "test_end", "gap_days"],
        "features": ["columns", "target"],
        "model": ["type"],
        "evaluation": ["metrics", "cv_method"],
    }
    CONTRACT_REQUIRED = ["contract_version", "hypothesis", "author"]

    def __init__(self, config: dict[str, Any], verbose: bool = False):
        self.config = config
        self.verbose = verbose
        self.results: list[DiagnosticResult] = []

    def diagnose(self) -> list[DiagnosticResult]:
        """Run all diagnostic checks."""
        self.results = []

        # Core checks
        self._check_required_fields()
        self._check_contract_compliance()
        self._check_temporal_ordering()
        self._check_gap_vs_horizon()
        self._check_feature_lookbacks()
        self._check_cv_method()
        self._check_random_seed()
        self._check_normalization()
        self._check_target_specification()
        self._check_metric_alignment()

        return self.results

    def _add_result(self, check: str, severity: Severity, message: str, details: str = ""):
        """Add a diagnostic result."""
        self.results.append(DiagnosticResult(check, severity, message, details))

    def _check_required_fields(self):
        """Check all required fields are present."""
        for section, fields in self.REQUIRED_FIELDS.items():
            if section not in self.config:
                self._add_result(
                    "MISSING_SECTION",
                    Severity.ERROR,
                    f"Missing required section: {section}",
                )
                continue

            for field in fields:
                if field not in self.config[section]:
                    self._add_result(
                        "MISSING_FIELD",
                        Severity.ERROR,
                        f"Missing required field: {section}.{field}",
                    )

        # Check nested required fields
        if "features" in self.config and "target" in self.config["features"]:
            target = self.config["features"]["target"]
            for field in ["name", "type", "horizon"]:
                if field not in target:
                    self._add_result(
                        "MISSING_FIELD",
                        Severity.ERROR,
                        f"Missing required field: features.target.{field}",
                    )

    def _check_contract_compliance(self):
        """Check experiment contract compliance."""
        exp = self.config.get("experiment", {})

        for field in self.CONTRACT_REQUIRED:
            if field not in exp:
                self._add_result(
                    "CONTRACT_FIELD_MISSING",
                    Severity.WARNING,
                    f"Contract field missing: experiment.{field}",
                    "Consider adding for Level 2+ compliance",
                )
            else:
                if field == "contract_version":
                    self._add_result(
                        "CONTRACT_VERSION",
                        Severity.OK,
                        f"Contract version: {exp[field]}",
                    )
                elif field == "hypothesis":
                    self._add_result(
                        "HYPOTHESIS_DECLARED",
                        Severity.OK,
                        "Hypothesis pre-registered",
                        f"'{exp[field][:50]}...'" if len(exp.get(field, "")) > 50 else exp.get(field, ""),
                    )

    def _check_temporal_ordering(self):
        """Check that train/validation/test periods are correctly ordered."""
        data = self.config.get("data", {})

        def parse_date(s):
            if not s:
                return None
            try:
                return datetime.strptime(s, "%Y-%m-%d")
            except ValueError:
                return None

        train_start = parse_date(data.get("train_start"))
        train_end = parse_date(data.get("train_end"))
        val_start = parse_date(data.get("validation_start"))
        val_end = parse_date(data.get("validation_end"))
        test_start = parse_date(data.get("test_start"))
        test_end = parse_date(data.get("test_end"))

        # Basic ordering checks
        if train_start and train_end:
            if train_start >= train_end:
                self._add_result(
                    "TEMPORAL_VIOLATION",
                    Severity.ERROR,
                    "train_start must be before train_end",
                )
            else:
                self._add_result(
                    "TRAIN_PERIOD",
                    Severity.OK,
                    f"Train period: {data.get('train_start')} to {data.get('train_end')}",
                )

        if test_start and test_end:
            if test_start >= test_end:
                self._add_result(
                    "TEMPORAL_VIOLATION",
                    Severity.ERROR,
                    "test_start must be before test_end",
                )

        # Check train before test
        if train_end and test_start:
            if train_end >= test_start:
                self._add_result(
                    "TEMPORAL_VIOLATION",
                    Severity.ERROR,
                    "train_end must be before test_start",
                    f"train_end={data.get('train_end')}, test_start={data.get('test_start')}",
                )
            else:
                self._add_result(
                    "TEMPORAL_ORDER",
                    Severity.OK,
                    "Train period ends before test period starts",
                )

        # Check validation if present
        if val_start and val_end:
            if train_end and val_start <= train_end:
                self._add_result(
                    "TEMPORAL_VIOLATION",
                    Severity.ERROR,
                    "validation_start must be after train_end",
                )
            if test_start and val_end >= test_start:
                self._add_result(
                    "TEMPORAL_VIOLATION",
                    Severity.ERROR,
                    "validation_end must be before test_start",
                )
        elif val_start or val_end:
            self._add_result(
                "INCOMPLETE_VALIDATION",
                Severity.WARNING,
                "Validation period partially specified",
            )
        else:
            self._add_result(
                "NO_VALIDATION_PERIOD",
                Severity.WARNING,
                "No validation period specified",
                "Recommend separate validation period for hyperparameter tuning",
            )

    def _check_gap_vs_horizon(self):
        """Check that gap_days is sufficient given prediction horizon."""
        data = self.config.get("data", {})
        features = self.config.get("features", {})
        target = features.get("target", {})

        gap_days = data.get("gap_days", 0)
        horizon = target.get("horizon", 1)

        if gap_days == 0:
            self._add_result(
                "NO_GAP",
                Severity.WARNING,
                "gap_days is 0",
                "No gap between periods may cause information leakage",
            )
        elif gap_days < horizon:
            self._add_result(
                "GAP_TOO_SMALL",
                Severity.WARNING,
                f"gap_days ({gap_days}) < horizon ({horizon})",
                "Gap should be >= prediction horizon to prevent overlapping targets",
            )
        else:
            self._add_result(
                "GAP_SUFFICIENT",
                Severity.OK,
                f"gap_days ({gap_days}) >= horizon ({horizon})",
            )

    def _check_feature_lookbacks(self):
        """Check that all features have valid lookback periods."""
        features = self.config.get("features", {})
        columns = features.get("columns", [])

        zero_lookback = []
        missing_lookback = []

        for col in columns:
            if isinstance(col, dict):
                name = col.get("name", "unknown")
                lookback = col.get("lookback")

                if lookback is None:
                    missing_lookback.append(name)
                elif lookback == 0:
                    zero_lookback.append(name)
            else:
                missing_lookback.append(str(col))

        if zero_lookback:
            self._add_result(
                "ZERO_LOOKBACK",
                Severity.ERROR,
                f"Features with lookback=0: {zero_lookback}",
                "Lookback=0 means using same-day data, potential look-ahead bias",
            )

        if missing_lookback:
            self._add_result(
                "MISSING_LOOKBACK",
                Severity.WARNING,
                f"Features without lookback specified: {missing_lookback}",
                "Document lookback for all features to ensure no leakage",
            )

        valid_count = len(columns) - len(zero_lookback) - len(missing_lookback)
        if valid_count > 0:
            self._add_result(
                "LOOKBACKS_VALID",
                Severity.OK,
                f"{valid_count} features have valid lookback > 0",
            )

    def _check_cv_method(self):
        """Check cross-validation method is time-aware."""
        evaluation = self.config.get("evaluation", {})
        cv_method = evaluation.get("cv_method", "").lower()

        if cv_method in self.FORBIDDEN_CV_METHODS:
            self._add_result(
                "FORBIDDEN_CV",
                Severity.ERROR,
                f"CV method '{cv_method}' violates temporal order",
                f"Use one of: {', '.join(self.ALLOWED_CV_METHODS)}",
            )
        elif cv_method in self.ALLOWED_CV_METHODS:
            self._add_result(
                "CV_METHOD_OK",
                Severity.OK,
                f"CV method '{cv_method}' respects temporal order",
            )
        elif cv_method:
            self._add_result(
                "UNKNOWN_CV",
                Severity.WARNING,
                f"Unknown CV method: '{cv_method}'",
                f"Recommended: {', '.join(self.ALLOWED_CV_METHODS)}",
            )

        # Check CV folds
        cv_folds = evaluation.get("cv_folds", 0)
        if cv_folds < 3:
            self._add_result(
                "FEW_CV_FOLDS",
                Severity.WARNING,
                f"Only {cv_folds} CV folds specified",
                "Recommend at least 3-5 folds for robust estimation",
            )

    def _check_random_seed(self):
        """Check random seed is specified for reproducibility."""
        model = self.config.get("model", {})
        params = model.get("params", {})

        seed_keys = ["random_state", "seed", "random_seed"]
        has_seed = any(key in params for key in seed_keys)

        if has_seed:
            seed_value = next((params.get(k) for k in seed_keys if k in params), None)
            self._add_result(
                "RANDOM_SEED_OK",
                Severity.OK,
                f"Random seed specified: {seed_value}",
            )
        else:
            self._add_result(
                "NO_SEED",
                Severity.WARNING,
                "No random seed in model params",
                "Add random_state for reproducibility",
            )

    def _check_normalization(self):
        """Check normalization is correctly specified."""
        preprocessing = self.config.get("preprocessing", {})
        normalization = preprocessing.get("normalization", {})

        if not normalization:
            self._add_result(
                "NO_NORMALIZATION_SPEC",
                Severity.INFO,
                "No normalization specified",
                "If normalizing data, specify method and fit_on",
            )
            return

        fit_on = normalization.get("fit_on", "")
        if fit_on != "train_only":
            self._add_result(
                "NORM_ON_FULL",
                Severity.ERROR,
                f"Normalization fit_on='{fit_on}' may cause leakage",
                "Must be 'train_only' to prevent future data contamination",
            )
        else:
            self._add_result(
                "NORMALIZATION_OK",
                Severity.OK,
                "Normalization fit on train_only",
            )

        window = normalization.get("window", "")
        if window not in ["expanding", "fixed"]:
            self._add_result(
                "NORM_WINDOW_UNCLEAR",
                Severity.WARNING,
                f"Normalization window='{window}' unclear",
                "Specify 'expanding' or 'fixed' window",
            )

    def _check_target_specification(self):
        """Check target variable is properly specified."""
        features = self.config.get("features", {})
        target = features.get("target", {})

        target_type = target.get("type", "")
        horizon = target.get("horizon", 0)

        if target_type not in ["regression", "classification"]:
            self._add_result(
                "UNKNOWN_TARGET_TYPE",
                Severity.WARNING,
                f"Target type '{target_type}' not recognized",
                "Use 'regression' or 'classification'",
            )

        if horizon < 1:
            self._add_result(
                "INVALID_HORIZON",
                Severity.ERROR,
                f"Target horizon={horizon} is invalid",
                "Horizon must be >= 1 for forward-looking prediction",
            )

    def _check_metric_alignment(self):
        """Check metrics are appropriate for target type."""
        features = self.config.get("features", {})
        evaluation = self.config.get("evaluation", {})

        target_type = features.get("target", {}).get("type", "")
        metrics = evaluation.get("metrics", [])

        regression_metrics = {"mse", "rmse", "mae", "r2", "ic", "mape"}
        classification_metrics = {"accuracy", "precision", "recall", "f1", "auc", "log_loss"}

        if target_type == "regression":
            invalid = [m for m in metrics if m.lower() in classification_metrics]
            if invalid:
                self._add_result(
                    "METRIC_MISMATCH",
                    Severity.WARNING,
                    f"Classification metrics for regression target: {invalid}",
                )
        elif target_type == "classification":
            invalid = [m for m in metrics if m.lower() in regression_metrics - {"ic"}]
            if invalid:
                self._add_result(
                    "METRIC_MISMATCH",
                    Severity.WARNING,
                    f"Regression metrics for classification target: {invalid}",
                )

    def get_compliance_level(self) -> int:
        """Determine compliance level based on results."""
        has_error = any(r.severity == Severity.ERROR for r in self.results)
        has_warning = any(r.severity == Severity.WARNING for r in self.results)

        # Check for contract fields
        exp = self.config.get("experiment", {})
        has_contract = all(f in exp for f in ["contract_version", "hypothesis", "author"])

        if has_error:
            return 0  # Non-compliant
        elif has_warning and not has_contract:
            return 1  # Basic
        elif not has_warning and has_contract:
            return 3  # Full
        else:
            return 2  # Standard

    def print_report(self):
        """Print formatted diagnostic report."""
        exp = self.config.get("experiment", {})
        config_name = exp.get("name", "unknown")

        print(f"\nContract Compliance Check: {config_name}")
        print("=" * 50)

        contract_version = exp.get("contract_version", "not specified")
        compliance_level = self.get_compliance_level()
        level_names = {0: "NON-COMPLIANT", 1: "Basic", 2: "Standard", 3: "Full"}

        print(f"Contract Version: {contract_version}")
        print(f"Compliance Level: {compliance_level} ({level_names[compliance_level]})")
        print()

        # Group by severity
        errors = [r for r in self.results if r.severity == Severity.ERROR]
        warnings = [r for r in self.results if r.severity == Severity.WARNING]
        info = [r for r in self.results if r.severity == Severity.INFO]
        ok = [r for r in self.results if r.severity == Severity.OK]

        if errors:
            print("ERRORS:")
            for r in errors:
                print(f"  ✗ [{r.check}] {r.message}")
                if r.details and self.verbose:
                    print(f"      → {r.details}")
            print()

        if warnings:
            print("WARNINGS:")
            for r in warnings:
                print(f"  ⚠ [{r.check}] {r.message}")
                if r.details and self.verbose:
                    print(f"      → {r.details}")
            print()

        if self.verbose and info:
            print("INFO:")
            for r in info:
                print(f"  ℹ [{r.check}] {r.message}")
            print()

        if self.verbose and ok:
            print("PASSED:")
            for r in ok:
                print(f"  ✓ {r.message}")
            print()

        # Summary
        print("-" * 50)
        if compliance_level == 0:
            print("Status: NON-COMPLIANT - Fix errors before running experiment")
        elif compliance_level == 1:
            print("Status: BASIC COMPLIANCE - Consider addressing warnings")
        elif compliance_level == 2:
            print("Status: STANDARD COMPLIANCE - Good for most experiments")
        else:
            print("Status: FULL COMPLIANCE - Research-grade configuration")


def load_config(path: Path) -> dict[str, Any]:
    """Load configuration from YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_run_config(run_id: str) -> dict[str, Any]:
    """Load configuration from a completed run."""
    config_path = PROJECT_ROOT / "runs" / run_id / "config_resolved.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Run config not found: {config_path}")
    return load_config(config_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose experiment configuration or run",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=str, help="Path to config YAML file")
    group.add_argument("--run-id", type=str, help="Run ID to diagnose")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    args = parser.parse_args()

    try:
        if args.config:
            config_path = Path(args.config)
            if not config_path.is_absolute():
                config_path = PROJECT_ROOT / config_path
            config = load_config(config_path)
        else:
            config = load_run_config(args.run_id)

        doctor = ExperimentDoctor(config, verbose=args.verbose)
        results = doctor.diagnose()

        if args.json:
            output = {
                "compliance_level": doctor.get_compliance_level(),
                "results": [
                    {
                        "check": r.check,
                        "severity": r.severity.value,
                        "message": r.message,
                        "details": r.details,
                    }
                    for r in results
                ],
            }
            print(json.dumps(output, indent=2))
        else:
            doctor.print_report()

        # Exit code based on compliance
        return 0 if doctor.get_compliance_level() > 0 else 1

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
