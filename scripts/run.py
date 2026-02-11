#!/usr/bin/env python3
"""
run.py - Main experiment pipeline runner.

Usage:
    python scripts/run.py --config configs/example.yaml
    python scripts/run.py --config configs/example.yaml --run-id my_experiment_001
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Basic validation
    required_keys = ["experiment", "data", "features", "model", "evaluation"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")

    return config


def resolve_config(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Resolve any dynamic values in config."""
    resolved = config.copy()
    resolved["_meta"] = {
        "run_id": run_id,
        "resolved_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest()[:12],
    }
    return resolved


def collect_environment() -> dict[str, Any]:
    """Collect environment information for reproducibility."""
    env_info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cwd": str(Path.cwd()),
    }

    # Collect installed packages (if pip available)
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            env_info["packages"] = result.stdout.strip().split("\n")
    except Exception:
        env_info["packages"] = []

    return env_info


def setup_run_directory(run_id: str) -> Path:
    """Create and return the run output directory."""
    run_dir = PROJECT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def execute_pipeline(config: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """
    Execute the ML pipeline.

    This is a minimal implementation. In a real project, this would:
    1. Load data based on config["data"]
    2. Generate features based on config["features"]
    3. Train/load model based on config["model"]
    4. Evaluate based on config["evaluation"]

    Returns metrics dictionary.
    """
    metrics = {
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }

    # Placeholder: In real implementation, load data manifest
    data_config = config.get("data", {})
    manifest_path = data_config.get("manifest")
    if manifest_path:
        full_manifest_path = PROJECT_ROOT / manifest_path
        if full_manifest_path.exists():
            with open(full_manifest_path, "r", encoding="utf-8") as f:
                manifest = yaml.safe_load(f)
            metrics["data_manifest"] = manifest.get("name", "unknown")
            metrics["data_rows"] = manifest.get("expected_rows", 0)

    # Placeholder: Feature engineering
    feature_config = config.get("features", {})
    metrics["feature_count"] = len(feature_config.get("columns", []))

    # Placeholder: Model training/evaluation
    model_config = config.get("model", {})
    metrics["model_type"] = model_config.get("type", "unknown")

    # Placeholder: Evaluation metrics
    # In a real implementation, these would be computed from actual predictions
    eval_config = config.get("evaluation", {})
    if eval_config.get("metrics"):
        # Simulate metrics for demonstration
        metrics["evaluation"] = {
            "note": "Placeholder metrics - replace with actual computation",
            "requested_metrics": eval_config.get("metrics", []),
        }

    return metrics


def save_outputs(
    run_dir: Path,
    resolved_config: dict[str, Any],
    env_info: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    """Save all run outputs to the run directory."""

    # Save resolved config
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.dump(resolved_config, f, default_flow_style=False, allow_unicode=True)

    # Save environment info
    with open(run_dir / "env.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    # Save metrics
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"Outputs saved to: {run_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ML experiment pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML file",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Custom run ID (default: auto-generated UUID)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config without executing pipeline",
    )

    args = parser.parse_args()

    # Generate run ID
    run_id = args.run_id or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    print(f"Starting experiment run: {run_id}")
    print(f"Config: {args.config}")

    try:
        # Load and resolve config
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path

        config = load_config(config_path)
        resolved_config = resolve_config(config, run_id)

        if args.dry_run:
            print("Dry run - config validated successfully")
            print(f"Resolved config hash: {resolved_config['_meta']['config_hash']}")
            return 0

        # Setup run directory
        run_dir = setup_run_directory(run_id)

        # Collect environment
        env_info = collect_environment()

        # Execute pipeline
        metrics = execute_pipeline(resolved_config, run_dir)

        # Save outputs
        save_outputs(run_dir, resolved_config, env_info, metrics)

        print(f"\nRun completed successfully: {run_id}")
        print(f"Run directory: {run_dir}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
