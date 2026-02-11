# Validation Policy for Financial Time-Series ML

This document defines the validation policy to ensure rigorous, reproducible, and leak-free experiments.

## Core Principles

### 1. Temporal Integrity (No Future Leakage)

**Rule**: Training data must NEVER contain information from the future relative to prediction time.

- All features must be computed using only data available at prediction time
- Use point-in-time (PIT) data when available
- Account for data publication delays (e.g., economic data releases)

### 2. Time-Based Splits Only

**Rule**: NEVER use random train/test splits for time-series data.

Acceptable split strategies:
- **Expanding Window**: Train on [0, t], test on [t+gap, t+gap+window]
- **Rolling Window**: Train on [t-lookback, t], test on [t+gap, t+gap+window]
- **Walk-Forward**: Sequential expanding/rolling validation

The `gap` parameter prevents look-ahead bias in features computed with recent data.

### 3. Feature Timestamp Validation

Each feature must document:
- **Computation Time**: When the feature value is known
- **Data Dependencies**: What raw data is required
- **Publication Delay**: For external data sources

```yaml
# Example feature metadata
feature:
  name: "sma_20"
  computation_time: "T"
  data_dependency: "close prices from T-19 to T"
  publication_delay: "0 days"  # real-time
```

### 4. Cross-Validation for Time-Series

Use time-series specific CV methods:

```
Fold 1: Train [-----] Gap [] Test [--]
Fold 2: Train [-------] Gap [] Test [--]
Fold 3: Train [---------] Gap [] Test [--]
```

**Never use**:
- K-Fold CV (shuffles temporal order)
- Stratified K-Fold (same issue)
- Leave-One-Out (temporal contamination)

### 5. Data Leakage Checklist

Before any experiment, verify:

- [ ] No future prices in features
- [ ] No future labels in training data
- [ ] No overlapping samples between train/validation/test
- [ ] Features computed with proper lookback windows
- [ ] External data respects publication delays
- [ ] Target variable computed correctly (future returns, not current)

## Implementation Guidelines

### Gap Parameter

Always use a gap between train and test periods:

```yaml
validation:
  gap_days: 1  # Minimum 1 day gap
  reason: "Prevents end-of-day feature contamination"
```

### Embargo Period

For models predicting multi-day returns:

```yaml
validation:
  embargo_days: 5  # Match prediction horizon
  reason: "Prevents overlapping prediction horizons"
```

### Data Freshness

Document data freshness for each source:

| Data Source | Update Frequency | Delay |
|-------------|-----------------|-------|
| Market prices | Real-time | 0 |
| Earnings | Quarterly | 0-45 days |
| Economic indicators | Monthly | 30-60 days |

## Validation Metrics

### Required Metrics

1. **Out-of-Sample Performance**: Never report in-sample metrics as primary results
2. **Statistical Significance**: Include confidence intervals or p-values
3. **Risk-Adjusted Returns**: Sharpe ratio, Sortino ratio (if applicable)

### Prohibited Practices

- Cherry-picking test periods
- Optimizing hyperparameters on test data
- Multiple testing without correction
- Reporting best-case scenarios only

## Disclaimer

This validation policy is designed for research and educational purposes. It does not guarantee profitable trading strategies. Financial markets involve substantial risk of loss.

---

*Last updated: 2025-02*
