# Minimal Example: Walk-Forward Time-Series Split

This example demonstrates correct temporal handling in financial time-series ML experiments.

## Purpose

Show how to:
1. Generate synthetic data with proper feature lookbacks
2. Split data respecting temporal order
3. Avoid target leakage through correct gap configuration
4. Run walk-forward cross-validation

## Files

| File | Description |
|------|-------------|
| `config_timeseries_split.yaml` | Experiment configuration |
| `synthetic_manifest.yaml` | Data schema definition |
| `generate_synthetic_data.py` | Synthetic data generator |
| `synthetic_data.csv` | Generated data (after running generator) |

## Usage

```bash
# 1. Generate synthetic data
python examples/minimal/generate_synthetic_data.py

# 2. Check configuration compliance
python scripts/doctor.py --config examples/minimal/config_timeseries_split.yaml --verbose

# 3. Run experiment
python scripts/run.py --config examples/minimal/config_timeseries_split.yaml

# 4. Generate report
python scripts/report.py --run-id <run_id>
```

## Key Concepts Demonstrated

### 1. Feature Lookbacks

Every feature documents how many days of past data it uses:

```yaml
features:
  columns:
    - name: "momentum_5d"
      lookback: 5    # Uses prices from t-5 to t
```

In `generate_synthetic_data.py`:
```python
# Momentum uses ONLY past data
if i >= 5:
    row["momentum_5d"] = log(prices[i] / prices[i - 5])
```

### 2. Target Construction

The target is explicitly forward-looking:

```python
# Target at time t is the FUTURE return from t to t+horizon
row["forward_return_5d"] = log(prices[i + horizon] / prices[i])
```

This is what we're predicting - it's NOT available at prediction time.

### 3. Gap Configuration

```yaml
data:
  train_end: "2022-12-31"
  test_start: "2023-01-06"    # 5-day gap
  gap_days: 5                  # Must be >= horizon (5)
```

Why the gap?
- Prediction horizon is 5 days
- Target at train_end uses data up to train_end + 5
- Without gap, test period would overlap with training targets

### 4. Walk-Forward CV

```yaml
evaluation:
  cv_method: "walk_forward"
  cv_folds: 5
```

This creates sequential folds where each fold:
- Trains on all prior data
- Tests on the next period
- Never sees future data during training

## What This Example Does NOT Do

- Model real market dynamics (it's synthetic noise)
- Demonstrate profitable trading (not the goal)
- Include transaction costs (out of scope)
- Handle multiple assets (kept minimal)

## Output

After running, check `runs/<run_id>/` for:
- `config_resolved.yaml` - Full configuration
- `env.json` - Environment snapshot
- `metrics.json` - Evaluation results
- `report.md` - Human-readable report

---

*This example prioritizes correct methodology over impressive results.*
