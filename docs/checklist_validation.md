# Validation Checklist for Financial Time-Series ML Experiments

Use this checklist before running any experiment to ensure proper validation.

## Pre-Experiment Checklist

### Data Integrity

- [ ] **Data Source Documented**: All data sources are clearly documented with URLs/references
- [ ] **No Raw Data in Repo**: Only data manifests are committed, not actual data files
- [ ] **Data Timestamps Verified**: All data points have accurate timestamps
- [ ] **Missing Data Handled**: Strategy for missing values is documented (forward-fill, drop, interpolate)
- [ ] **Data Quality Checked**: Outliers, duplicates, and anomalies reviewed

### Temporal Split

- [ ] **Time-Based Split Used**: Train/validation/test split respects temporal order
- [ ] **No Random Shuffling**: Data is not shuffled before splitting
- [ ] **Gap Period Defined**: Minimum gap between train end and test start
- [ ] **Split Dates Documented**: Exact dates for train/validation/test periods recorded

### Feature Engineering

- [ ] **Point-in-Time Features**: All features use only past data relative to prediction time
- [ ] **Lookback Windows Documented**: Each feature's lookback period is specified
- [ ] **No Future Data in Features**: Verified that no feature uses future information
- [ ] **Publication Delays Respected**: External data accounts for release delays
- [ ] **Feature Timestamp Audit**: Each feature documents when it becomes available

### Target Variable

- [ ] **Target Correctly Defined**: Target is future return/value, not current
- [ ] **Horizon Clearly Stated**: Prediction horizon (1-day, 5-day, etc.) documented
- [ ] **No Target Leakage**: Target is computed from future data only

### Cross-Validation

- [ ] **Time-Series CV Used**: Using expanding window or rolling window CV
- [ ] **Embargo Period Set**: For multi-period predictions, embargo prevents overlap
- [ ] **Sufficient Folds**: Minimum 5 folds for robust estimation
- [ ] **Walk-Forward Documented**: CV strategy diagram included

### Model Training

- [ ] **Hyperparameter Selection**: Method documented (grid search, Bayesian, etc.)
- [ ] **Validation Set Used**: Hyperparameters tuned on validation, not test
- [ ] **Early Stopping Criteria**: If used, criteria documented
- [ ] **Random Seeds Fixed**: All random seeds recorded for reproducibility

## During-Experiment Checklist

### Environment

- [ ] **Python Version Recorded**: Exact Python version logged
- [ ] **Package Versions Frozen**: requirements.txt or env.json captured
- [ ] **Hardware Documented**: CPU/GPU, memory specifications noted
- [ ] **Random Seeds Set**: numpy, torch, tensorflow seeds all fixed

### Execution

- [ ] **Config Saved**: Full resolved config saved before execution
- [ ] **Intermediate Results Logged**: Key checkpoints saved
- [ ] **Errors Captured**: Any warnings or errors logged

## Post-Experiment Checklist

### Results Validation

- [ ] **Out-of-Sample Only**: Primary metrics from test set only
- [ ] **Confidence Intervals**: Statistical uncertainty quantified
- [ ] **Multiple Seeds Tested**: Results averaged over multiple random seeds
- [ ] **Baseline Comparison**: Results compared to naive baseline

### Documentation

- [ ] **Report Generated**: report.md created with all details
- [ ] **Metrics Saved**: metrics.json with all evaluation metrics
- [ ] **Reproducibility Verified**: reproduce.py successfully reruns experiment

### Common Pitfalls Avoided

- [ ] **No Snooping**: Test data never used for any decision
- [ ] **No P-Hacking**: Not running many experiments to find significant results
- [ ] **No Survivorship Bias**: Data includes delisted/failed assets if applicable
- [ ] **No Look-Ahead in Index**: Index composition uses point-in-time membership

## Red Flags Checklist

If any of these are true, STOP and investigate:

- [ ] Test performance much better than validation
- [ ] Perfect or near-perfect predictions
- [ ] Model performs well on all market conditions
- [ ] Features have unusually high correlation with target
- [ ] Results cannot be reproduced with different random seeds

## Quick Reference: Validation Split Diagram

```
|<-------- Train -------->|<-Gap->|<-- Val -->|<-Gap->|<-- Test -->|
|=========================|       |===========|       |============|
      (fit model)           ^         (tune)      ^       (final)
                            |                     |
                      No data from              No data from
                      this period               this period
                      in training               in tuning
```

---

*Use this checklist for every experiment. Shortcuts in validation lead to misleading results.*
