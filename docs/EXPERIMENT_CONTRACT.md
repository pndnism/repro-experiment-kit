# Experiment Contract

**Purpose**: This document defines the minimum requirements for a valid experiment. Runs that do not satisfy this contract **cannot be compared** with conforming runs and should be flagged as non-compliant.

---

## Contract Version

**Contract Version**: 1.0.0

All experiments must declare which contract version they conform to via:
```yaml
experiment:
  contract_version: "1.0.0"
```

---

## Mandatory Fields

Every experiment configuration MUST include the following fields. Missing fields render the experiment **non-compliant**.

### 1. Experiment Metadata

```yaml
experiment:
  contract_version: "1.0.0"    # REQUIRED: Contract version
  name: "string"               # REQUIRED: Unique experiment name
  hypothesis: "string"         # REQUIRED: What are you testing?
  created_at: "YYYY-MM-DD"     # REQUIRED: When was this spec created?
  author: "string"             # REQUIRED: Who created this experiment?
```

**Why required**: Pre-registration of hypothesis prevents p-hacking. Author accountability.

### 2. Data Specification

```yaml
data:
  manifest: "path/to/manifest.yaml"  # REQUIRED: Data schema reference
  train_start: "YYYY-MM-DD"          # REQUIRED: First day of training
  train_end: "YYYY-MM-DD"            # REQUIRED: Last day of training
  validation_start: "YYYY-MM-DD"     # REQUIRED: First day of validation
  validation_end: "YYYY-MM-DD"       # REQUIRED: Last day of validation
  test_start: "YYYY-MM-DD"           # REQUIRED: First day of test
  test_end: "YYYY-MM-DD"             # REQUIRED: Last day of test
  gap_days: integer                  # REQUIRED: Gap between periods (≥1)
```

**Validation Rules**:
- `train_end < validation_start - gap_days`
- `validation_end < test_start - gap_days`
- `gap_days >= prediction_horizon` (from features.target.horizon)

### 3. Feature Specification

```yaml
features:
  columns:
    - name: "string"           # REQUIRED: Feature name
      type: "numeric|categorical"  # REQUIRED: Data type
      lookback: integer        # REQUIRED: Days of past data used (≥1)

  target:
    name: "string"             # REQUIRED: Target variable name
    type: "regression|classification"  # REQUIRED: Problem type
    horizon: integer           # REQUIRED: Prediction horizon in days
```

**Validation Rules**:
- Every feature must have `lookback >= 1` (no same-day features)
- `horizon >= 1` for forward-looking targets

### 4. Model Specification

```yaml
model:
  type: "string"               # REQUIRED: Model class name
  params:
    random_state: integer      # REQUIRED: Reproducibility seed
    # Additional params as needed
```

### 5. Evaluation Specification

```yaml
evaluation:
  metrics: [list]              # REQUIRED: At least one metric
  cv_method: "string"          # REQUIRED: expanding_window|rolling_window|walk_forward
  cv_folds: integer            # REQUIRED: Number of CV folds (≥3)
```

**Allowed cv_method values**:
- `expanding_window`: Train on [0, t], test on [t+gap, t+window]
- `rolling_window`: Train on [t-lookback, t], test on [t+gap, t+window]
- `walk_forward`: Sequential single-fold forward validation

**Prohibited cv_method values**:
- `kfold`, `stratified`, `shuffle`, `random` - These violate temporal order

### 6. Normalization Specification (if applicable)

```yaml
preprocessing:
  normalization:
    method: "string"           # REQUIRED if normalizing: zscore|minmax|robust|none
    fit_on: "train_only"       # REQUIRED if normalizing: Must be "train_only"
    window: "expanding|fixed"  # REQUIRED if normalizing
```

---

## Compliance Levels

### Level 1: Basic Compliance (Minimum)
- All mandatory fields present
- Temporal ordering respected
- Random seed specified

### Level 2: Standard Compliance (Recommended)
- Level 1 requirements
- `gap_days >= horizon`
- Normalization specified
- At least 3 CV folds

### Level 3: Full Compliance (Research Grade)
- Level 2 requirements
- Hypothesis pre-registered before any experiment
- All experiments logged (not just successful ones)
- Effect size metrics included
- Multiple random seeds tested

---

## Non-Compliance Flags

The `scripts/doctor.py` tool will flag the following as non-compliant:

| Flag | Severity | Meaning |
|------|----------|---------|
| `MISSING_FIELD` | ERROR | Required field is missing |
| `TEMPORAL_VIOLATION` | ERROR | Train/test periods overlap or wrong order |
| `ZERO_LOOKBACK` | ERROR | Feature with lookback=0 (potential leakage) |
| `NO_GAP` | WARNING | gap_days=0 (potential overlap) |
| `GAP_TOO_SMALL` | WARNING | gap_days < horizon |
| `FORBIDDEN_CV` | ERROR | Using non-temporal CV method |
| `NO_SEED` | WARNING | random_state not specified |
| `NORM_ON_FULL` | ERROR | Normalization fit on full dataset |

---

## Example: Compliant Configuration

```yaml
experiment:
  contract_version: "1.0.0"
  name: "baseline_momentum_v1"
  hypothesis: "20-day momentum predicts 5-day forward returns with IC > 0.02"
  created_at: "2025-02-01"
  author: "researcher"

data:
  manifest: "data/manifests/equity_daily.yaml"
  train_start: "2018-01-01"
  train_end: "2021-12-31"
  validation_start: "2022-01-06"  # 5-day gap from train_end
  validation_end: "2022-06-30"
  test_start: "2022-07-06"        # 5-day gap from validation_end
  test_end: "2022-12-31"
  gap_days: 5

features:
  columns:
    - name: "momentum_20d"
      type: "numeric"
      lookback: 20
      description: "20-day price momentum"
    - name: "volatility_20d"
      type: "numeric"
      lookback: 20
      description: "20-day realized volatility"
  target:
    name: "forward_return_5d"
    type: "regression"
    horizon: 5
    description: "5-day forward log return"

preprocessing:
  normalization:
    method: "zscore"
    fit_on: "train_only"
    window: "expanding"

model:
  type: "ridge_regression"
  params:
    alpha: 1.0
    random_state: 42

evaluation:
  metrics:
    - "ic"          # Information Coefficient
    - "r2"          # R-squared
    - "mae"         # Mean Absolute Error
  cv_method: "expanding_window"
  cv_folds: 5
```

---

## Example: Non-Compliant Configuration (DO NOT USE)

```yaml
# WRONG: Missing contract_version
experiment:
  name: "quick_test"
  # WRONG: No hypothesis pre-registered

data:
  manifest: "data/manifests/equity_daily.yaml"
  train_start: "2018-01-01"
  train_end: "2022-06-30"
  test_start: "2022-07-01"      # WRONG: No validation period
  test_end: "2022-12-31"
  gap_days: 0                   # WRONG: No gap

features:
  columns:
    - name: "price"
      type: "numeric"
      # WRONG: No lookback specified (defaults to 0)
  target:
    name: "return"
    type: "regression"
    # WRONG: No horizon specified

model:
  type: "xgboost"
  params:
    n_estimators: 100
    # WRONG: No random_state

evaluation:
  metrics:
    - "mse"
  cv_method: "kfold"           # WRONG: Non-temporal CV
  cv_folds: 5
```

---

## Contract Enforcement

### Automated Checks

Run before every experiment:
```bash
python scripts/doctor.py --config configs/my_experiment.yaml
```

Output:
```
Contract Compliance Check: configs/my_experiment.yaml
========================================
Contract Version: 1.0.0
Compliance Level: 2 (Standard)

✓ All mandatory fields present
✓ Temporal ordering valid
✓ Gap >= horizon (5 >= 5)
✓ Random seed specified
✓ Normalization correctly specified
✓ CV method is time-aware

Status: COMPLIANT
```

### Manual Review Checklist

Before publishing results:
- [ ] Contract version declared
- [ ] Hypothesis written before experiment
- [ ] All experiments (not just successful) logged in `runs/`
- [ ] Effect sizes reported, not just p-values

---

## Versioning

When the contract changes:
- Minor version (1.0.x): Clarifications, no new requirements
- Minor version (1.x.0): New optional fields, backwards compatible
- Major version (x.0.0): New required fields, may break existing configs

Existing experiments remain valid under their declared contract version.

---

*Experiments that bypass this contract may produce misleading results. There are no shortcuts to credible research.*
