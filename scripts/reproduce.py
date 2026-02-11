#!/usr/bin/env python3
"""
reproduce.py - Reproduce a previous experiment run.

Usage:
    python scripts/reproduce.py --run-id run_20250101_120000_abc12345
    python scripts/reproduce.py --run-id run_20250101_120000_abc12345 --new-run-id repro_001
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run import execute_pipeline, collect_environment, save_outputs, setup_run_directory, resolve_config


def load_original_run(run_id: str) -> tuple[dict, dict, Path]:
    """Load the original run's config and environment."""
    run_dir = PROJECT_ROOT / "runs" / run_id

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    # Load resolved config
    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Load environment
    env_path = run_dir / "env.json"
    original_env = {}
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            original_env = json.load(f)

    return config, original_env, run_dir


def compare_environments(original: dict, current: dict) -> list[str]:
    """Compare original and current environments, return warnings."""
    warnings = []

    # Check Python version
    orig_py = original.get("python_version", "").split()[0]
    curr_py = current.get("python_version", "").split()[0]
    if orig_py and curr_py and orig_py != curr_py:
        warnings.append(f"Python version mismatch: original={orig_py}, current={curr_py}")

    # Check platform
    if original.get("platform") != current.get("platform"):
        warnings.append(
            f"Platform mismatch: original={original.get('platform')}, "
            f"current={current.get('platform')}"
        )

    # Check key packages (if available)
    orig_packages = set(original.get("packages", []))
    curr_packages = set(current.get("packages", []))

    # Find critical package differences
    critical_packages = ["numpy", "pandas", "scikit-learn", "torch", "tensorflow"]
    for pkg_prefix in critical_packages:
        orig_pkg = [p for p in orig_packages if p.startswith(pkg_prefix + "==")]
        curr_pkg = [p for p in curr_packages if p.startswith(pkg_prefix + "==")]
        if orig_pkg and curr_pkg and orig_pkg != curr_pkg:
            warnings.append(f"Package version mismatch: {orig_pkg[0]} vs {curr_pkg[0]}")

    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce a previous experiment run",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="ID of the run to reproduce",
    )
    parser.add_argument(
        "--new-run-id",
        type=str,
        default=None,
        help="ID for the reproduction run (default: repro_<original_run_id>)",
    )
    parser.add_argument(
        "--ignore-warnings",
        action="store_true",
        help="Continue even if environment warnings are detected",
    )

    args = parser.parse_args()

    print(f"Reproducing run: {args.run_id}")

    try:
        # Load original run
        original_config, original_env, original_run_dir = load_original_run(args.run_id)

        # Collect current environment
        current_env = collect_environment()

        # Compare environments
        warnings = compare_environments(original_env, current_env)
        if warnings:
            print("\nEnvironment warnings:")
            for w in warnings:
                print(f"  - {w}")

            if not args.ignore_warnings:
                print("\nUse --ignore-warnings to proceed anyway")
                return 1
            print("\nProceeding despite warnings...")

        # Generate new run ID
        new_run_id = args.new_run_id or f"repro_{args.run_id}"

        # Remove meta from config for re-resolution
        config_for_run = {k: v for k, v in original_config.items() if not k.startswith("_")}

        # Re-resolve config with new run ID
        resolved_config = resolve_config(config_for_run, new_run_id)
        resolved_config["_meta"]["reproduced_from"] = args.run_id
        resolved_config["_meta"]["original_config_hash"] = original_config.get("_meta", {}).get("config_hash")

        # Setup new run directory
        run_dir = setup_run_directory(new_run_id)

        # Execute pipeline
        metrics = execute_pipeline(resolved_config, run_dir)
        metrics["reproduced_from"] = args.run_id

        # Load original metrics for comparison
        original_metrics_path = original_run_dir / "metrics.json"
        if original_metrics_path.exists():
            with open(original_metrics_path, "r", encoding="utf-8") as f:
                original_metrics = json.load(f)
            metrics["original_metrics"] = original_metrics

        # Save outputs
        save_outputs(run_dir, resolved_config, current_env, metrics)

        print(f"\nReproduction completed: {new_run_id}")
        print(f"Run directory: {run_dir}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
