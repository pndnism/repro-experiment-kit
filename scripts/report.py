#!/usr/bin/env python3
"""
report.py - Generate markdown report for an experiment run.

Usage:
    python scripts/report.py --run-id run_20250101_120000_abc12345
    python scripts/report.py --run-id run_20250101_120000_abc12345 --output custom_report.md
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_run_data(run_id: str) -> tuple[dict, dict, dict, Path]:
    """Load all data from a run directory."""
    run_dir = PROJECT_ROOT / "runs" / run_id

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    # Load config
    config_path = run_dir / "config_resolved.yaml"
    config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

    # Load environment
    env_path = run_dir / "env.json"
    env_info = {}
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            env_info = json.load(f)

    # Load metrics
    metrics_path = run_dir / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return config, env_info, metrics, run_dir


def generate_report(
    run_id: str,
    config: dict,
    env_info: dict,
    metrics: dict,
) -> str:
    """Generate markdown report content."""

    meta = config.get("_meta", {})
    experiment = config.get("experiment", {})

    lines = [
        f"# Experiment Report: {run_id}",
        "",
        f"**Generated**: {datetime.now().isoformat()}",
        "",
        "---",
        "",
        "## Overview",
        "",
        f"- **Experiment Name**: {experiment.get('name', 'N/A')}",
        f"- **Description**: {experiment.get('description', 'N/A')}",
        f"- **Run ID**: {run_id}",
        f"- **Config Hash**: {meta.get('config_hash', 'N/A')}",
        f"- **Resolved At**: {meta.get('resolved_at', 'N/A')}",
        "",
    ]

    # Reproduction info
    if meta.get("reproduced_from"):
        lines.extend([
            "### Reproduction Info",
            "",
            f"- **Reproduced From**: {meta.get('reproduced_from')}",
            f"- **Original Config Hash**: {meta.get('original_config_hash', 'N/A')}",
            "",
        ])

    # Environment section
    lines.extend([
        "## Environment",
        "",
        f"- **Python**: {env_info.get('python_version', 'N/A').split()[0] if env_info.get('python_version') else 'N/A'}",
        f"- **Platform**: {env_info.get('platform', 'N/A')}",
        f"- **Timestamp**: {env_info.get('timestamp', 'N/A')}",
        "",
    ])

    # Key packages
    packages = env_info.get("packages", [])
    if packages:
        key_packages = ["numpy", "pandas", "scikit-learn", "torch", "tensorflow", "pyyaml"]
        found_packages = []
        for pkg in packages:
            for key in key_packages:
                if pkg.lower().startswith(key):
                    found_packages.append(pkg)
                    break

        if found_packages:
            lines.extend([
                "### Key Packages",
                "",
            ])
            for pkg in sorted(found_packages):
                lines.append(f"- {pkg}")
            lines.append("")

    # Data section
    data_config = config.get("data", {})
    if data_config:
        lines.extend([
            "## Data Configuration",
            "",
            f"- **Manifest**: {data_config.get('manifest', 'N/A')}",
        ])

        if data_config.get("train_start"):
            lines.append(f"- **Train Period**: {data_config.get('train_start')} to {data_config.get('train_end', 'N/A')}")
        if data_config.get("test_start"):
            lines.append(f"- **Test Period**: {data_config.get('test_start')} to {data_config.get('test_end', 'N/A')}")

        lines.append("")

    # Features section
    features_config = config.get("features", {})
    if features_config:
        lines.extend([
            "## Features",
            "",
        ])
        columns = features_config.get("columns", [])
        if columns:
            lines.append(f"**Feature Count**: {len(columns)}")
            lines.append("")
            lines.append("| Feature | Type |")
            lines.append("|---------|------|")
            for col in columns[:20]:  # Limit to first 20
                if isinstance(col, dict):
                    lines.append(f"| {col.get('name', 'N/A')} | {col.get('type', 'N/A')} |")
                else:
                    lines.append(f"| {col} | - |")
            if len(columns) > 20:
                lines.append(f"| ... | ({len(columns) - 20} more) |")
            lines.append("")

    # Model section
    model_config = config.get("model", {})
    if model_config:
        lines.extend([
            "## Model",
            "",
            f"- **Type**: {model_config.get('type', 'N/A')}",
        ])
        params = model_config.get("params", {})
        if params:
            lines.append("- **Parameters**:")
            for k, v in params.items():
                lines.append(f"  - {k}: {v}")
        lines.append("")

    # Evaluation section
    eval_config = config.get("evaluation", {})
    if eval_config:
        lines.extend([
            "## Evaluation Configuration",
            "",
            f"- **Metrics**: {', '.join(eval_config.get('metrics', ['N/A']))}",
        ])
        if eval_config.get("cv_folds"):
            lines.append(f"- **CV Folds**: {eval_config.get('cv_folds')}")
        lines.append("")

    # Results section
    lines.extend([
        "## Results",
        "",
        f"- **Status**: {metrics.get('status', 'N/A')}",
        f"- **Completed At**: {metrics.get('completed_at', 'N/A')}",
        "",
    ])

    if metrics.get("evaluation"):
        lines.extend([
            "### Evaluation Results",
            "",
        ])
        eval_results = metrics.get("evaluation", {})
        if isinstance(eval_results, dict):
            for k, v in eval_results.items():
                lines.append(f"- **{k}**: {v}")
        lines.append("")

    # Reproduction comparison
    if metrics.get("original_metrics"):
        lines.extend([
            "### Comparison with Original Run",
            "",
            "| Metric | Original | Reproduction |",
            "|--------|----------|--------------|",
        ])
        orig = metrics.get("original_metrics", {})
        lines.append(f"| Status | {orig.get('status', 'N/A')} | {metrics.get('status', 'N/A')} |")
        lines.append("")

    # Disclaimer
    lines.extend([
        "---",
        "",
        "## Disclaimer",
        "",
        "> This report is generated automatically for experiment tracking purposes.",
        "> It does not constitute investment advice, trading recommendations, or profit guarantees.",
        "> Past performance does not guarantee future results.",
        "",
    ])

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate markdown report for an experiment run",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="ID of the run to generate report for",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: runs/<run_id>/report.md)",
    )

    args = parser.parse_args()

    print(f"Generating report for: {args.run_id}")

    try:
        # Load run data
        config, env_info, metrics, run_dir = load_run_data(args.run_id)

        # Generate report
        report_content = generate_report(args.run_id, config, env_info, metrics)

        # Determine output path
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = run_dir / "report.md"

        # Write report
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_content)

        print(f"Report saved to: {output_path}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
