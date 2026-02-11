#!/usr/bin/env python3
"""
generate_synthetic_data.py - Generate synthetic time-series for demonstration.

This script creates synthetic financial data to demonstrate:
1. Correct temporal splitting
2. Feature engineering with proper lookbacks
3. Target variable construction without leakage

Usage:
    python examples/minimal/generate_synthetic_data.py

Output:
    examples/minimal/synthetic_data.csv
"""

import math
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def generate_synthetic_prices(
    start_date: str,
    end_date: str,
    initial_price: float = 100.0,
    drift: float = 0.0001,
    volatility: float = 0.02,
    seed: int = 12345,
) -> list[dict]:
    """
    Generate synthetic prices using geometric Brownian motion.

    This is NOT meant to model real markets - it's for demonstrating
    correct data handling and splitting procedures.
    """
    random.seed(seed)

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    data = []
    price = initial_price
    current_date = start

    while current_date <= end:
        # Skip weekends (simplified)
        if current_date.weekday() < 5:
            # GBM: dS/S = mu*dt + sigma*dW
            # For daily: return ~ N(drift, volatility)
            daily_return = random.gauss(drift, volatility)

            # Compute new price
            new_price = price * math.exp(daily_return)

            # Synthetic volume (random, uncorrelated with returns)
            volume = int(random.gauss(1_000_000, 200_000))
            volume = max(100_000, volume)  # Floor

            data.append({
                "date": current_date.strftime("%Y-%m-%d"),
                "price": round(new_price, 4),
                "returns": round(daily_return, 6),
                "volume": volume,
            })

            price = new_price

        current_date += timedelta(days=1)

    return data


def compute_features(data: list[dict]) -> list[dict]:
    """
    Compute features with explicit lookback periods.

    IMPORTANT: Each feature only uses past data relative to the current row.
    This is demonstrated here but would be done more efficiently with pandas in practice.
    """
    prices = [d["price"] for d in data]
    returns = [d["returns"] for d in data]

    for i, row in enumerate(data):
        # Momentum 5d: current price vs price 5 days ago
        # Lookback = 5, so we need at least 5 prior observations
        if i >= 5:
            row["momentum_5d"] = round(math.log(prices[i] / prices[i - 5]), 6)
        else:
            row["momentum_5d"] = None

        # Momentum 20d: current price vs price 20 days ago
        if i >= 20:
            row["momentum_20d"] = round(math.log(prices[i] / prices[i - 20]), 6)
        else:
            row["momentum_20d"] = None

        # Volatility 20d: std of returns over past 20 days
        if i >= 20:
            past_returns = returns[i - 19 : i + 1]  # 20 returns ending at i
            mean_ret = sum(past_returns) / len(past_returns)
            variance = sum((r - mean_ret) ** 2 for r in past_returns) / len(past_returns)
            row["volatility_20d"] = round(math.sqrt(variance), 6)
        else:
            row["volatility_20d"] = None

        # Mean reversion signal: (price - SMA20) / volatility
        if i >= 20 and row["volatility_20d"] and row["volatility_20d"] > 0:
            sma_20 = sum(prices[i - 19 : i + 1]) / 20
            row["mean_reversion_signal"] = round(
                (prices[i] - sma_20) / (prices[i] * row["volatility_20d"]), 6
            )
        else:
            row["mean_reversion_signal"] = None

    return data


def compute_target(data: list[dict], horizon: int = 5) -> list[dict]:
    """
    Compute forward-looking target variable.

    CRITICAL: The target at time T is the return from T to T+horizon.
    This is FUTURE data relative to T - exactly what we're trying to predict.
    """
    prices = [d["price"] for d in data]
    n = len(data)

    for i, row in enumerate(data):
        # Forward return: log(price[t+horizon] / price[t])
        if i + horizon < n:
            row["forward_return_5d"] = round(
                math.log(prices[i + horizon] / prices[i]), 6
            )
        else:
            # No target for last 'horizon' rows (can't see the future)
            row["forward_return_5d"] = None

    return data


def save_to_csv(data: list[dict], output_path: Path):
    """Save data to CSV format."""
    if not data:
        raise ValueError("No data to save")

    columns = list(data[0].keys())

    with open(output_path, "w", encoding="utf-8") as f:
        # Header
        f.write(",".join(columns) + "\n")

        # Data rows
        for row in data:
            values = []
            for col in columns:
                val = row.get(col)
                if val is None:
                    values.append("")
                else:
                    values.append(str(val))
            f.write(",".join(values) + "\n")


def main():
    print("Generating synthetic time-series data...")
    print()

    # Parameters (match manifest)
    start_date = "2020-01-01"
    end_date = "2023-12-31"
    seed = 12345

    # Generate base price series
    data = generate_synthetic_prices(
        start_date=start_date,
        end_date=end_date,
        initial_price=100.0,
        drift=0.0001,
        volatility=0.02,
        seed=seed,
    )

    print(f"Generated {len(data)} daily observations")
    print(f"Date range: {data[0]['date']} to {data[-1]['date']}")

    # Compute features (using only past data)
    data = compute_features(data)
    print("Computed features with proper lookbacks")

    # Compute target (forward-looking)
    data = compute_target(data, horizon=5)
    print("Computed 5-day forward return target")

    # Count valid rows (where all features and target are available)
    valid_rows = sum(
        1 for d in data
        if d.get("momentum_20d") is not None and d.get("forward_return_5d") is not None
    )
    print(f"Valid rows (all features + target): {valid_rows}")

    # Save
    output_path = PROJECT_ROOT / "examples" / "minimal" / "synthetic_data.csv"
    save_to_csv(data, output_path)
    print(f"\nSaved to: {output_path}")

    # Print sample
    print("\nSample rows (first 3 valid):")
    print("-" * 80)
    valid_count = 0
    for d in data:
        if d.get("momentum_20d") is not None and d.get("forward_return_5d") is not None:
            print(f"Date: {d['date']}")
            print(f"  Price: {d['price']}")
            print(f"  Features: momentum_5d={d['momentum_5d']}, momentum_20d={d['momentum_20d']}")
            print(f"            volatility_20d={d['volatility_20d']}, mean_rev={d['mean_reversion_signal']}")
            print(f"  Target:   forward_return_5d={d['forward_return_5d']}")
            print()
            valid_count += 1
            if valid_count >= 3:
                break

    print("=" * 80)
    print("IMPORTANT: This is SYNTHETIC data for demonstration only.")
    print("It shows correct temporal handling, not realistic market dynamics.")
    print("=" * 80)


if __name__ == "__main__":
    main()
