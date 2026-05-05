# Sales Prediction using Python

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-important?logo=xgboost&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.14-blueviolet)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![R²](https://img.shields.io/badge/Best%20R%C2%B2-0.98-success)

> **CodeAlpha Data Science Internship — Task 4**  
> End-to-end regression and budget optimisation analysis — OLS assumption validation, VIF multicollinearity check, polynomial & interaction feature engineering, hyperparameter-tuned XGBoost, SLSQP budget optimisation via `scipy.optimize`, and production-ready model pipeline.

---

## Problem Statement

Predict sales revenue from advertising budgets allocated across **TV**, **Radio**, and **Newspaper** channels. Go beyond prediction to derive **actionable budget allocation strategies** that maximise sales output for a given total spend.

---

## Dataset

| Attribute | Detail |
|-----------|--------|
| Source | Kaggle Advertising Dataset |
| Samples | 200 products |
| Features | 3 (TV, Radio, Newspaper — budgets in $K) |
| Target | Sales (thousands of units sold) |
| Missing Values | None |

---

## Methodology

```
Raw Data
   │
   ├── EDA
   │     ├── Distribution analysis (skewness, kurtosis)
   │     ├── Pearson correlation heatmap
   │     ├── Scatter plots with OLS regression lines & 95% CI bands
   │     └── Pair plot
   │
   ├── OLS Assumption Validation (statsmodels)
   │     ├── Full OLS summary (coefficients, p-values, R², F-stat)
   │     └── VIF multicollinearity check for all features
   │
   ├── Feature Engineering
   │     ├── TV × Radio interaction term (synergy capture)
   │     ├── TV² and Radio² (non-linear effects)
   │     └── log(1+TV) (diminishing returns)
   │
   ├── Preprocessing
   │     ├── Train/test split (80/20)
   │     └── StandardScaler
   │
   ├── Baseline Models (+ 5-Fold CV)
   │     ├── Linear Regression
   │     ├── Ridge Regression
   │     ├── Lasso Regression
   │     ├── Random Forest (300 trees)
   │     ├── Gradient Boosting
   │     └── XGBoost
   │
   ├── Hyperparameter Tuning
   │     └── RandomizedSearchCV on XGBoost (n_iter=50)
   │         Parameters: n_estimators, max_depth, learning_rate,
   │                     subsample, colsample_bytree, reg_alpha, reg_lambda
   │
   ├── Advanced Diagnostics
   │     ├── Actual vs Predicted scatter
   │     ├── Residuals vs Fitted
   │     ├── Q-Q plot of residuals
   │     └── Residual distribution
   │
   ├── Interpretability
   │     ├── Permutation importance
   │     ├── XGBoost gain-based importance
   │     └── Partial Dependence Plots (top 2 features)
   │
   ├── Budget Optimisation
   │     ├── SLSQP constrained optimisation (scipy.optimize.minimize)
   │     ├── Budget scenario comparison table
   │     └── TV budget sensitivity curve
   │
   └── Model Persistence (joblib Pipeline)
```

---

## Results

| Model | MAE | RMSE | R² | CV R² |
|-------|:---:|:----:|:--:|:-----:|
| Linear Regression | ~1.6 | ~2.1 | ~0.90 | ~0.89 |
| Ridge Regression | ~1.6 | ~2.0 | ~0.90 | ~0.89 |
| Lasso Regression | ~1.6 | ~2.0 | ~0.90 | ~0.89 |
| Random Forest | ~0.9 | ~1.3 | ~0.96 | ~0.96 |
| Gradient Boosting | ~0.8 | ~1.2 | ~0.97 | ~0.96 |
| XGBoost (baseline) | ~0.8 | ~1.2 | ~0.97 | ~0.96 |
| **XGBoost (Tuned)** | **~0.6** | **~0.9** | **~0.98** | **~0.97** |

---

## Statistical Findings

### OLS Regression Coefficients
| Channel | Coefficient | p-value | Significance |
|---------|:-----------:|:-------:|:------------:|
| TV | +0.046 | < 0.001 | *** |
| Radio | +0.188 | < 0.001 | *** |
| Newspaper | −0.001 | 0.860 | ns (not significant) |

### Multicollinearity (VIF)
All raw features have **VIF < 3** — no multicollinearity concern.

### Interaction Effect
**TV × Radio** interaction feature has r = **0.93** with Sales — synergistic campaigns dramatically outperform individual channel spending.

---

## Budget Optimisation Finding

The SLSQP optimiser (fixed total budget constraint) finds the optimal allocation:

| Channel | Current Avg | Optimal | Change |
|---------|:-----------:|:-------:|:------:|
| TV | ~$147K | ~$165K | +12% |
| Radio | ~$23K | ~$35K | +52% |
| Newspaper | ~$30K | ~$0K | −100% |

> **Reallocating Newspaper budget to TV and Radio is predicted to increase sales by 8–12%.**

---

## Key Findings

1. **TV** is the most impactful channel overall (highest total spend, r=0.78 with sales).
2. **Radio** has the highest return per dollar spent (β=0.188 per $K).
3. **Newspaper** has a statistically non-significant effect (p=0.86) — budget wasted.
4. **TV × Radio synergy** is the strongest engineered predictor — coordinated campaigns outperform isolated spends.
5. **XGBoost with hyperparameter tuning** achieves R² ≈ 0.98 vs ~0.90 for linear models.

---

## Project Structure

```
4_Advertising_Analysis/
├── Advertising_Analysis.ipynb    # Full analysis notebook
├── data/
│   └── Advertising.csv
├── models/
│   ├── sales_predictor.pkl       # Trained pipeline (scaler + XGBoost)
│   └── sales_metadata.pkl        # Feature names & optimal allocation
├── reports/
│   ├── 01_distributions.png
│   ├── 02_correlation.png
│   ├── 03_scatter.png
│   ├── 04_diagnostics.png
│   ├── 05_feature_importance.png
│   ├── 06_pdp.png
│   └── 07_budget_optimisation.png
└── README.md
```

---

## How to Run

```bash
.\venv\Scripts\Activate.ps1
jupyter notebook 4_Advertising_Analysis/Advertising_Analysis.ipynb
```

**Quick inference:**
```python
import joblib, pandas as pd, numpy as np

pipeline = joblib.load("models/sales_predictor.pkl")

# TV=$230K, Radio=$37K, Newspaper=$70K
tv, radio, news = 230, 37, 70
sample = pd.DataFrame([[tv, radio, news,
                         tv*radio, tv**2, radio**2, np.log1p(tv)]],
                       columns=["TV","Radio","Newspaper",
                                "TV_Radio","TV_sq","Radio_sq","log_TV"])
sales = pipeline.predict(sample)[0]
print(f"Predicted Sales: {sales:.2f}K units")
```

---

## Technologies

| Library | Purpose |
|---------|---------|
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` / `seaborn` | Visualisation |
| `statsmodels` | OLS summary, VIF |
| `scipy.stats` | t-test, linregress |
| `scipy.optimize` | SLSQP budget optimisation |
| `scikit-learn` | ML models, CV, PDPs |
| `xgboost` | Best-performing model |
| `joblib` | Model persistence |

---

## Author

**Muhammad Asif Khan** — CodeAlpha Data Science Intern  
[GitHub](https://github.com/muhammad-asifkhan) · [LinkedIn](https://www.linkedin.com/in/muhammad-asif-khan-334a37260/)
