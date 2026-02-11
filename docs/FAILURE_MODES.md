# Failure Modes in Financial Time-Series ML

This document catalogs **12 common failure patterns** that compromise the reproducibility and credibility of financial time-series ML experiments. Each pattern is documented with symptoms, causes, detection methods, fixes, and how this kit prevents it.

---

## 1. Look-Ahead Bias in Features

### Symptoms
- Unrealistically high out-of-sample performance
- Performance degrades dramatically when deployed live
- Features show suspiciously high correlation with target

### Cause
Features are computed using data that would not be available at prediction time. Common examples:
- Using closing price to predict closing price direction
- Computing rolling statistics that include the current observation
- Using same-day economic data that's released after market close

### Detection
1. Compare feature computation timestamps with prediction time
2. Manually trace one sample: "At time T, what data was actually available?"
3. Check if performance is "too good" (>0.7 IC is suspicious for daily returns)

### Fix
- Implement strict point-in-time (PIT) feature computation
- Add explicit lag: `feature = price.shift(1).rolling(20).mean()`
- Document publication delays for external data sources

### Kit Prevention
- `config.features.columns[].lookback` requires explicit documentation
- `scripts/doctor.py` warns when lookback is 0 or undefined
- `docs/checklist_validation.md` mandates lookback audit

---

## 2. Target Leakage via Normalization

### Symptoms
- Perfect or near-perfect predictions in early experiments
- Model learns to predict the scaling factor, not the signal
- Results unreproducible with different normalization windows

### Cause
Normalizing features (z-score, min-max) using statistics computed from the entire dataset, including future data.

```python
# WRONG: uses full dataset statistics
df['feature_normalized'] = (df['feature'] - df['feature'].mean()) / df['feature'].std()

# CORRECT: uses only past data
df['feature_normalized'] = (df['feature'] - df['feature'].expanding().mean()) / df['feature'].expanding().std()
```

### Detection
1. Check if normalization is computed before train/test split
2. Verify expanding window (not full-sample) statistics
3. Run experiment with and without normalization; if normalized version is dramatically better, suspect leakage

### Fix
- Always use expanding window statistics
- Fit scaler on training data only, transform test data
- Document normalization method in config

### Kit Prevention
- `EXPERIMENT_CONTRACT.md` requires normalization method declaration
- Example configs show correct expanding normalization pattern

---

## 3. Overlapping Samples in Train/Test

### Symptoms
- Validation performance similar to training performance
- Test performance suspiciously close to validation
- Model appears to generalize perfectly

### Cause
When predicting multi-period returns, adjacent samples share overlapping data:
- Sample at T predicts return from T to T+5
- Sample at T+1 predicts return from T+1 to T+6
- 4 days of overlap cause information leakage

### Detection
1. Calculate overlap ratio: `overlap_days / prediction_horizon`
2. Check if gap between train end and test start equals prediction horizon
3. Shuffle test labels; if performance drops less than expected, samples may be dependent

### Fix
- Implement embargo period equal to prediction horizon
- Use non-overlapping samples for evaluation
- Document overlap handling in experiment spec

### Kit Prevention
- `config.data.gap_days` enforces minimum gap
- `scripts/doctor.py` verifies gap >= prediction horizon
- Walk-forward CV in examples demonstrates correct splitting

---

## 4. Survivorship Bias in Asset Universe

### Symptoms
- Strategy works on historical data but fails forward
- Backtest shows fewer losing trades than expected
- Universe appears to have consistent upward drift

### Cause
Training on assets that exist today, ignoring those that were delisted, bankrupted, or merged. Survivors have inherent positive bias.

### Detection
1. Count universe size over time; should not shrink significantly going backward
2. Check for point-in-time index membership data
3. Verify delistings are handled (not just dropped)

### Fix
- Use point-in-time universe membership
- Include delisted assets with their final status
- Handle delistings as events, not missing data

### Kit Prevention
- `data/manifests` schema includes `delisting_handling` field
- Documentation warns about survivorship bias in asset selection

---

## 5. Inconsistent Random Seeds

### Symptoms
- Results vary between runs with "same" configuration
- Cannot reproduce published results exactly
- Confidence intervals are artificially narrow (single seed)

### Cause
Random number generators not seeded consistently:
- Data shuffling
- Model initialization
- Cross-validation fold generation
- Dropout/regularization

### Detection
1. Run same experiment twice; results should be identical
2. Check all random operations have seed parameter
3. Verify seed is logged in `env.json`

### Fix
- Set seeds for: numpy, random, torch, tensorflow
- Use `config.random_seed` as single source of truth
- Document which operations depend on randomness

### Kit Prevention
- `config.model.params.random_state` required for models
- `env.json` captures Python hash seed
- `reproduce.py` restores exact random state from original run

---

## 6. In-Sample Hyperparameter Selection

### Symptoms
- Train performance and test performance are both high
- Hyperparameters seem "optimal" for the specific dataset
- Strategy fails on new data period

### Cause
Optimizing hyperparameters using test data, even indirectly:
- Running many experiments and reporting best test result
- Using test performance to decide when to stop tuning
- Grid search including test period

### Detection
1. Count number of experiments run before "final" result
2. Check if hyperparameters were ever adjusted based on test performance
3. Verify validation set is truly held out during tuning

### Fix
- Use three-way split: train/validation/test
- Lock hyperparameters before seeing test data
- Report all experiments, not just best result

### Kit Prevention
- `config.data` has separate validation period
- `EXPERIMENT_CONTRACT.md` requires declaring tuning strategy
- `scripts/doctor.py` checks that test period was not used before final evaluation

---

## 7. Improper Cross-Validation for Time-Series

### Symptoms
- CV performance much better than forward test
- Fold variances are suspiciously low
- Model appears to "know" future regimes

### Cause
Using k-fold CV that shuffles temporal order:
```python
# WRONG: shuffles time
from sklearn.model_selection import KFold

# CORRECT: respects time
from sklearn.model_selection import TimeSeriesSplit
```

### Detection
1. Check CV implementation; must be time-aware
2. Verify folds are contiguous time periods
3. Ensure no future data in any training fold

### Fix
- Use `TimeSeriesSplit` or expanding/rolling window CV
- Implement custom CV that respects time ordering
- Add embargo between folds

### Kit Prevention
- `config.evaluation.cv_method` only accepts: `expanding_window`, `rolling_window`, `walk_forward`
- Example shows correct time-series CV implementation
- `scripts/doctor.py` validates CV configuration

---

## 8. Metric Mismatch with Objective

### Symptoms
- Model optimizes wrong thing (e.g., MSE when you care about direction)
- Good metric performance but poor economic outcome
- Predictions are correct on average but wrong when it matters

### Cause
Optimizing model for metric A while evaluating on metric B:
- Training with MSE but evaluating with directional accuracy
- Optimizing likelihood but caring about quantile performance
- Using regression when problem is classification

### Detection
1. List all metrics computed; verify alignment with model objective
2. Check if loss function matches evaluation metric
3. Analyze prediction distribution vs. target distribution

### Fix
- Align model loss function with evaluation metric
- Use appropriate model type for problem type
- Document the gap between training objective and evaluation metric

### Kit Prevention
- `config.features.target.type` distinguishes regression/classification
- `config.evaluation.metrics` must be compatible with target type
- `scripts/doctor.py` warns on metric/objective mismatch

---

## 9. Publication Delay Ignorance

### Symptoms
- Strategy works in backtest but not live
- Features using economic data show unusual predictive power
- Timestamps appear correct but data wasn't actually available

### Cause
Economic indicators, earnings, and other data have publication delays:
- GDP released 30 days after quarter end
- Earnings released 0-45 days after quarter end
- Revisions change historical values

### Detection
1. Document publication schedule for each data source
2. Compare data timestamp vs. actual release date
3. Check if using "as-reported" vs. "revised" values

### Fix
- Add explicit publication delay to each data source
- Use point-in-time databases when available
- Lag features by maximum possible publication delay

### Kit Prevention
- `data/manifests` includes `publication_delay_days` field
- `scripts/doctor.py` warns when external data has no delay specified
- Documentation provides publication delay reference table

---

## 10. Ignoring Transaction Costs and Slippage

### Symptoms
- Strategy is profitable in backtest but loses money live
- High turnover strategies appear most profitable
- Edge disappears when realistic costs are applied

### Cause
Backtests assume:
- Zero transaction costs
- Instant execution at exact price
- Unlimited liquidity at any size

### Detection
1. Compute turnover rate: number of trades / number of days
2. Calculate break-even transaction cost
3. Test sensitivity: what cost level makes strategy unprofitable?

### Fix
- Include realistic transaction costs in backtest
- Model slippage based on volume
- Penalize turnover in objective function

### Kit Prevention
- `EXPERIMENT_CONTRACT.md` requires cost assumption documentation
- This kit focuses on ML experiments, not trading simulation
- Clear disclaimer that this kit does not handle execution

**Note**: This kit is for ML experiments, not trading systems. Transaction cost modeling is out of scope.

---

## 11. Multiple Testing Without Correction

### Symptoms
- Many experiments show "significant" results
- Best result is chosen without accounting for number of attempts
- p-values around 0.05 are overrepresented

### Cause
Running many experiments increases chance of finding spurious significance:
- 20 experiments at α=0.05 → expect 1 false positive
- Cherry-picking best result biases estimate

### Detection
1. Count total experiments run (including "failed" ones)
2. Apply Bonferroni or FDR correction
3. Check if "significant" results survive correction

### Fix
- Pre-register hypotheses before experimentation
- Apply multiple testing correction
- Report all experiments, not just successful ones

### Kit Prevention
- Every run is logged in `runs/` with unique ID
- `EXPERIMENT_CONTRACT.md` requires pre-registration of hypothesis
- `scripts/report.py` generates reports for all runs, enabling audit

---

## 12. Confusing Statistical vs. Economic Significance

### Symptoms
- Statistically significant results with tiny effect sizes
- p-value is low but practical impact is negligible
- Confidence interval is narrow but close to zero

### Cause
Large datasets can make tiny effects statistically significant:
- IC of 0.01 can be significant with N=100,000
- Does not mean the signal is tradeable or meaningful

### Detection
1. Report effect sizes, not just p-values
2. Calculate practical impact (e.g., expected return per trade)
3. Compare effect size to noise level

### Fix
- Focus on effect size (IC, R², RMSE) not just significance
- Set minimum meaningful effect size before experiment
- Conduct power analysis to determine required sample size

### Kit Prevention
- `config.evaluation.metrics` includes effect size metrics (IC, R²)
- Reports include effect magnitude, not just significance
- Documentation emphasizes practical vs. statistical significance

---

## Summary Table

| # | Failure Mode | Primary Symptom | Kit Prevention |
|---|-------------|-----------------|----------------|
| 1 | Look-Ahead Bias | Too-good performance | Lookback documentation |
| 2 | Normalization Leakage | Perfect predictions | Normalization spec required |
| 3 | Overlapping Samples | High test performance | Gap enforcement |
| 4 | Survivorship Bias | Works only in backtest | Delisting handling |
| 5 | Random Seed Issues | Non-reproducible | Seed logging |
| 6 | In-Sample HP Selection | Test used for tuning | Three-way split |
| 7 | Wrong CV Method | CV >> forward test | Time-series CV only |
| 8 | Metric Mismatch | Wrong optimization | Type compatibility |
| 9 | Publication Delay | Backtest ≠ live | Delay specification |
| 10 | Ignoring Costs | Profitable backtest only | Out of scope (documented) |
| 11 | Multiple Testing | False positives | All runs logged |
| 12 | Effect Size Confusion | Tiny but "significant" | Effect metrics required |

---

*This document does not guarantee profitable trading. It helps ensure your experiments are reproducible and credible.*
