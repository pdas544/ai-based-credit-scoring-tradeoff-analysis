# Explainable and Fair AI-Based Credit Scoring

Evaluating the trade-off between prediction performance, fairness, and actionable recourse in automated credit scoring systems.

## Project Structure

```
conference-paper-fair-credit-scoring/
├── README.md                      # This file
├── fair-credit-scoring.ipynb      # Main analysis notebook (thin, imports from modules/)
├── MEMORY.md                      # Project memory index
├── implementation-tracker.md      # Implementation task tracker
├── model-training.md              # Model training protocol documentation
├── MEMORY.md                      # Project context memory
├── eda.md                         # Exploratory data analysis notes
├── section_e_financial_utility.py # Legacy Section E script (migrated to modules/)
├── data/                          # Raw datasets
│   ├── heloc_dataset_v1.csv
│   ├── german_credit_v1.csv
│   └── lending_club_v1.csv
├── german_credit_main/            # South German Credit source files
│   ├── SouthGermanCredit.asc
│   ├── codetable.txt
│   └── read_SouthGermanCredit.R
├── modules/                       # Reusable Python modules (importable by notebook)
│   ├── __init__.py
│   ├── utils.py                   # Shared constants, imports, helper functions
│   ├── data.py                    # Data loading and preprocessing
│   ├── scaling.py                 # Per-fold scaling utilities (fit/transform)
│   ├── models.py                  # Model training (LR, XGB, LGBM, MLP)
│   ├── calibration.py             # ECE, Platt scaling, Isotonic regression
│   ├── financial.py               # ROC-AUC, Gini, Expected Credit Loss
│   ├── fairness.py                # Group fairness metrics (Equalized Odds, etc.)
│   └── recourse.py                # Counterfactual recourse pipeline
├── plots/                         # Generated figures
├── docs/                          # Paper drafts and methodology
│   └── Explainable and Fair AI-based credit scoring-draft-v3.pdf
├── .venv/                         # Virtual environment
└── .gitignore                     # Git ignore rules
```

## Datasets

| Dataset | Source | Size | Protected Attribute |
|---------|--------|------|---------------------|
| FICO HELOC | FICO Explainable ML Challenge | 10,459 | None |
| German Credit | Statlog / UCI ML Repository | 1,000 | Age (< 25) |
| Lending Club | Kaggle / LendingClub | 396,030 | State proxy, credit-history-age proxy |

## Modules

| Module | Purpose |
|--------|---------|
| `modules/utils.py` | Shared imports, constants (`LOG_COLS`, `SEED`), `_safe_feature_names` |
| `modules/data.py` | Dataset loading and preprocessing (HELOC, German Credit, Lending Club) |
| `modules/scaling.py` | Per-fold `fit_scaler` / `transform_scaler` (no leakage) |
| `modules/models.py` | Generic `train_model` for LR, XGBoost, LightGBM, MLP with class imbalance handling |
| `modules/calibration.py` | ECE computation, Platt scaling, Isotonic regression, reliability curves |
| `modules/financial.py` | ROC-AUC, Gini index, Expected Credit Loss (ECL) |
| `modules/fairness.py` | Group fairness: Demographic Parity, Equalized Odds, Sufficiency |
| `modules/recourse.py` | Counterfactual recourse generation with immutability constraints |

## Usage

```python
# In fair-credit-scoring.ipynb (thin notebook)
from modules.data import load_heloc, load_german_credit, load_lending_club
from modules.models import train_model
from modules.calibration import compute_ece
from modules.financial import compute_ecl

# All model training, calibration, and evaluation delegated to modules/
```

## Reproducibility

- All random seeds fixed at `SEED = 42`
- Class imbalance handled via `class_weight='balanced'` (LR, LGBM), `scale_pos_weight` (XGB), `sample_weight` (MLP)
- Probability calibration via post-hoc Platt scaling and Isotonic regression
- Scalers fit per training fold (no leakage)

## Citation

If you use this work, please cite the associated conference paper draft in `docs/`.