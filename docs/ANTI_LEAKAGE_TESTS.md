# Anti-Leakage Tests

This document describes common data leakage patterns and how to detect them.

---

## Why Leakage Detection Matters

Data leakage produces **artificially inflated performance** that:
- Cannot be reproduced in live deployment
- Misleads researchers about model quality
- Wastes resources on false positives

The tests below help identify leakage before you waste time on a flawed experiment.

---

## Leakage Pattern 1: Target in Features (Direct Leakage)

### What It Is

The target variable or a highly correlated proxy appears in the feature set.

**Example**: Using "next_day_return" as a feature when predicting "forward_return_1d"

### Symptom

- Perfect or near-perfect R² (> 0.9)
- Information Coefficient > 0.5 (suspicious for daily returns)
- Model converges instantly

### Detection Method

**Shuffle Test**: If you shuffle the target labels and performance barely drops, you have leakage.

```python
# Pseudo-code for shuffle test
original_ic = compute_ic(predictions, targets)
shuffled_ic = compute_ic(predictions, np.random.permutation(targets))

if abs(shuffled_ic) > 0.1:
    print("WARNING: Possible leakage - performance survives label shuffle")
```

**Expected behavior**:
- Legitimate model: IC drops to ~0 when labels are shuffled
- Leaky model: IC remains high because features contain target info

### Prevention in This Kit

- `scripts/leakage_sanity.py` runs shuffle test automatically
- `scripts/doctor.py` checks feature names against target name
- Contract requires explicit feature lookback documentation

---

## Leakage Pattern 2: Future Data in Normalization

### What It Is

Normalizing features using statistics computed from the full dataset, including future data.

**Example**:
```python
# LEAKY: uses mean/std from entire dataset including test period
df['feature_norm'] = (df['feature'] - df['feature'].mean()) / df['feature'].std()
```

### Symptom

- Validation performance close to training performance
- Performance degrades significantly when using online normalization
- Different results when re-running with different train/test splits

### Detection Method

**Expanding vs Full-Sample Comparison**: Compute features two ways and check for divergence.

```python
# Compare normalizations
full_sample_norm = (x - x.mean()) / x.std()
expanding_norm = (x - x.expanding().mean()) / x.expanding().std()

divergence = (full_sample_norm - expanding_norm).std()
if divergence > threshold:
    print("WARNING: Significant difference between normalization methods")
```

### Prevention in This Kit

- `EXPERIMENT_CONTRACT.md` requires declaring normalization method
- Config schema has `preprocessing.normalization.fit_on` field
- `scripts/doctor.py` flags `fit_on != "train_only"` as ERROR

---

## Quick Sanity Checks

### Check 1: Impossibly Good Performance

| Metric | Suspicious Threshold | Action |
|--------|---------------------|--------|
| IC (daily returns) | > 0.3 | Investigate immediately |
| R² (daily returns) | > 0.5 | Almost certainly leakage |
| Accuracy (direction) | > 60% | Check for obvious patterns |

### Check 2: Train ≈ Test Performance

If training and test performance are nearly identical:
- Legitimate: Unlikely for financial data (markets change)
- Leaky: Test data information has leaked into training

### Check 3: Consistent Across Time Periods

If performance is suspiciously consistent across different market regimes:
- Legitimate: Model captures stable relationships (rare)
- Leaky: Model has learned something that shouldn't generalize

---

## Using the Leakage Sanity Script

```bash
# Run leakage sanity checks
python scripts/leakage_sanity.py --config examples/minimal/config_timeseries_split.yaml

# With synthetic data
python scripts/leakage_sanity.py --data examples/minimal/synthetic_data.csv --config examples/minimal/config_timeseries_split.yaml
```

### What the Script Checks

1. **Shuffle Test**: Shuffles target labels and checks if "predictions" remain correlated
2. **Feature-Target Correlation**: Flags features with suspiciously high correlation to target
3. **Temporal Consistency**: Checks if features at time t use data from t+k (k > 0)

### Interpreting Results

```
Leakage Sanity Check Results
============================

[✓] Shuffle test passed: IC dropped from 0.05 to 0.001 (expected)
[✓] No features named similarly to target
[✓] No features with correlation > 0.5 to target
[⚠] Feature 'future_price' has suspicious name (contains 'future')

Overall: LIKELY CLEAN (review warnings)
```

---

## Manual Audit Checklist

When automated tests pass but you still suspect leakage:

- [ ] Trace one prediction manually: "At time T, what data was used?"
- [ ] Check all data joins for timestamp misalignment
- [ ] Verify external data publication dates
- [ ] Review any data preprocessing code for full-sample statistics
- [ ] Check if any feature is a transformation of the target

---

## False Positives

Not all high performance is leakage. Legitimate high performance can occur:

- On very predictable targets (e.g., quarterly vs daily)
- With strong, known relationships (e.g., interest rate → bond price)
- On synthetic data with embedded signal (intentional)

When in doubt:
1. Run shuffle test
2. Check with different time periods
3. Verify with domain expert

---

## Summary

| Leakage Type | Primary Detection | Kit Prevention |
|--------------|-------------------|----------------|
| Target in features | Shuffle test | Automatic naming check |
| Future normalization | Expanding comparison | Config requirement |
| Look-ahead features | Manual trace | Lookback documentation |
| Publication delay | Date audit | Manifest delay field |

---

*Leakage detection is not optional. Every experiment should pass these checks before results are trusted.*
