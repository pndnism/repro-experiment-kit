# Reproducible Experiment Kit for Financial Time-Series ML

> **IMPORTANT DISCLAIMER**
>
> This is NOT investment advice. This is NOT a trading recommendation. There are NO profit guarantees.
>
> This kit is for **educational and research purposes only**. Financial markets involve substantial risk of loss. Past backtested performance does not guarantee future results. You are solely responsible for your trading decisions.

---

A structured template for running **reproducible, leak-free** machine learning experiments on financial time-series data.

## Why Buy Instead of Generating with an LLM?

An LLM can generate a directory structure and boilerplate code. **But it cannot give you:**

| Asset | What It Does | Why It Matters |
|-------|--------------|----------------|
| **FAILURE_MODES.md** | 12 documented failure patterns with symptoms, causes, detection, fixes | Learn from others' mistakes instead of repeating them |
| **EXPERIMENT_CONTRACT.md** | Formal specification for valid experiments | Ensures comparability across runs; catches config errors |
| **doctor.py** | Automated compliance checker | Catches leakage risks BEFORE you run |
| **leakage_sanity.py** | Shuffle tests + correlation checks | Detects if your "great results" are actually leakage |
| **Validation Checklists** | Pre/post experiment verification | Systematic review process, not ad-hoc |
| **Minimal Working Example** | Synthetic data with walk-forward CV | See correct splitting in action, not just theory |

**The value is not in the code quantity—it's in the accumulated knowledge of what goes wrong and how to prevent it.**

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/pndnism/repro-experiment-kit.git
cd repro-experiment-kit

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data for examples
python examples/minimal/generate_synthetic_data.py

# Check your config BEFORE running
python scripts/doctor.py --config examples/minimal/config_timeseries_split.yaml --verbose

# Run an experiment
python scripts/run.py --config configs/example.yaml

# Check for leakage
python scripts/leakage_sanity.py --config examples/minimal/config_timeseries_split.yaml --data examples/minimal/synthetic_data.csv

# Reproduce a previous run
python scripts/reproduce.py --run-id <run_id>

# Generate a report
python scripts/report.py --run-id <run_id>
```

---

## Directory Structure

```
repro-experiment-kit/
├── configs/              # Experiment configurations (YAML)
├── data/
│   └── manifests/        # Data schema definitions (no raw data!)
├── examples/
│   └── minimal/          # Minimal working example with synthetic data
├── features/             # Feature engineering code
├── models/               # Model implementations
├── evaluation/           # Evaluation metrics and utilities
├── reports/              # Generated reports (gitignored)
├── scripts/
│   ├── run.py            # Run experiment
│   ├── reproduce.py      # Reproduce experiment
│   ├── report.py         # Generate report
│   ├── doctor.py         # Configuration compliance checker
│   └── leakage_sanity.py # Leakage detection tests
├── docs/
│   ├── FAILURE_MODES.md      # 12 common failure patterns
│   ├── EXPERIMENT_CONTRACT.md # Valid experiment specification
│   ├── ANTI_LEAKAGE_TESTS.md  # Leakage detection guide
│   ├── validation_policy.md   # Anti-leakage rules
│   ├── checklist_validation.md# Pre/post experiment checklist
│   └── SUPPORT_POLICY.md      # Buy-once policy
└── runs/                 # Experiment outputs (gitignored)
```

---

## What's Included (FREE)

| Component | Description |
|-----------|-------------|
| Directory structure | Organized project layout |
| Pipeline scripts | `run.py`, `reproduce.py`, `report.py` |
| doctor.py | Configuration compliance checker |
| leakage_sanity.py | Basic leakage detection |
| Validation docs | Policies and checklists |
| Example config | Minimal working configuration |
| Data manifests | Schema definitions (no data) |

## What's in the PAID Version

| Component | Description |
|-----------|-------------|
| **FAILURE_MODES.md** | 12 documented failure patterns with full details |
| **EXPERIMENT_CONTRACT.md** | Complete experiment specification framework |
| **Full examples/** | Multiple working examples with synthetic data |
| **Extended leakage tests** | Additional detection patterns |
| **Playbook** | Step-by-step guide for your first experiment |
| **Priority support** | GitHub issues addressed first |

**[Get the Full Kit on Gumroad](https://gumroad.com/l/YOUR_PRODUCT_LINK)**

---

## Output Files

Each run produces:

| File | Description |
|------|-------------|
| `config_resolved.yaml` | Full configuration with resolved values |
| `env.json` | Python version, packages, hardware info |
| `metrics.json` | Evaluation metrics and metadata |
| `report.md` | Human-readable experiment report |

---

## The Doctor Will See You Now

Before running any experiment, check your configuration:

```bash
python scripts/doctor.py --config your_config.yaml --verbose
```

Output:
```
Contract Compliance Check: your_experiment
==========================================
Contract Version: 1.0.0
Compliance Level: 2 (Standard)

✓ All mandatory fields present
✓ Temporal ordering valid
✓ Gap >= horizon (5 >= 5)
✓ Random seed specified
⚠ No hypothesis pre-registered

Status: STANDARD COMPLIANCE
```

---

## Leakage Detection

Don't trust great results until you've checked for leakage:

```bash
python scripts/leakage_sanity.py --config your_config.yaml --data your_data.csv
```

Output:
```
Leakage Sanity Check Results
============================
[✓] FEATURE_TARGET_NAMING: No feature names contain target name
[✓] SHUFFLE_TEST: Correlation dropped 95.2% when labels shuffled (expected)
[✓] FEATURE_TARGET_CORRELATION: No features with correlation > 0.5

Overall: LIKELY CLEAN
```

---

## Validation Policy

This kit enforces strict validation practices:

1. **No Future Leakage**: Training data never contains future information
2. **Time-Based Splits**: No random shuffling of time-series data
3. **Gap Periods**: Configurable gaps between train/validation/test
4. **Feature Audit**: Each feature documents its lookback period
5. **Contract Compliance**: Formal specification for valid experiments

See [docs/validation_policy.md](docs/validation_policy.md) and [docs/EXPERIMENT_CONTRACT.md](docs/EXPERIMENT_CONTRACT.md) for details.

---

## Hard Constraints

This kit is designed with the following constraints:

- **No investment advice**: Research tool only
- **No raw data**: You source your own data legally
- **No always-on server**: Buy once, run locally
- **No profit guarantees**: Backtests ≠ future returns
- **No secrets**: Nothing sensitive in the repo

---

## Requirements

- Python 3.11+
- PyYAML 6.0+
- Additional dependencies based on your needs (pandas, scikit-learn, etc.)

---

## License

MIT License - See [LICENSE](LICENSE) for details.

---

## Support

- **FREE version**: Community support via GitHub Issues
- **PAID version**: Priority support, direct contact

See [docs/SUPPORT_POLICY.md](docs/SUPPORT_POLICY.md) for details.

---

*Built for researchers who value reproducibility over shortcuts.*
