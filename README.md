# 🏦 Loan Approval Prediction System

> Decision Tree vs Random Forest — Day 32 Take-Home Assignment  
> Week 6, Machine Learning & AI

---

## 📋 Project Overview

A bank needs an ML system to automate loan approval decisions. Regulators require interpretability; leadership wants accuracy. This project builds, tunes, and compares two models:

- **Decision Tree** (max_depth=4) — interpretable, rule-based
- **Random Forest** (tuned with RandomizedSearchCV) — high accuracy

---

## 🎯 Problem Statement

Given 6 applicant features, predict whether a loan should be approved (1) or rejected (0):

| Feature | Description |
|---------|-------------|
| `annual_income` | Applicant's yearly income |
| `credit_score` | FICO score (300–850) |
| `loan_amount` | Requested loan size ($) |
| `employment_years` | Years with current employer |
| `debt_to_income` | Monthly debt / monthly income |
| `num_credit_cards` | Number of active credit cards |

---

## 🧭 Approach

1. **Synthetic data generation** — 2,000 records with realistic approval logic
2. **EDA** — distribution plots and correlation analysis
3. **Model training** — Decision Tree + tuned Random Forest
4. **Evaluation** — Accuracy, F1, ROC-AUC, confusion matrices
5. **Feature importance** — Default (Gini) vs Permutation importance
6. **Recommendation** — Hybrid deployment strategy

---

## 📊 Results Summary

| Model | Accuracy | F1 Score | ROC-AUC | Interpretability |
|-------|----------|----------|---------|-----------------|
| Decision Tree (depth=4) | 0.7875 | 0.7578 | 0.8609 | ⭐⭐⭐⭐⭐ Very High |
| Random Forest (tuned)   | 0.8050 | 0.7692 | 0.8951 | ⭐⭐⭐ Moderate |

**Best RF Hyperparameters:**
- `n_estimators`: 500
- `max_depth`: 15
- `min_samples_leaf`: 4
- `max_features`: 0.5
- `bootstrap`: True

---

## 💡 Key Insights

1. **credit_score** is the most important feature in both models
2. **debt_to_income** is the second-strongest predictor
3. **num_credit_cards** has the least predictive power
4. Optimal Decision Tree depth is **6** (balances bias-variance)
5. Random Forest improves ROC-AUC by ~3.4% over Decision Tree
6. Permutation importance reveals `credit_score` dominance more clearly than Gini-based importance

---

## 🏗️ Project Structure

```
loan-approval-ml/
│
├── data/
│   └── synthetic_loan_data.csv       # 2,000 synthetic records
│
├── notebooks/
│   └── loan_model_analysis.ipynb     # Main analysis notebook
│
├── src/
│   ├── data_generation.py            # Synthetic data logic
│   ├── train_models.py               # Model training functions
│   └── evaluation.py                 # Metrics + visualizations
│
├── outputs/
│   ├── feature_importance.png        # RF feature importance (dual)
│   ├── overfitting_curve.png         # Depth vs accuracy curve
│   └── plots/
│       ├── eda_distributions.png
│       ├── decision_tree_viz.png
│       ├── confusion_matrices.png
│       ├── roc_curves.png
│       └── model_comparison_infographic.png
│
├── extra_trees_comparison.md         # Part B: ExtraTrees study
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/loan-approval-ml.git
cd loan-approval-ml
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate       # macOS / Linux
venv\Scripts\activate          # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Notebook
```bash
jupyter notebook notebooks/loan_model_analysis.ipynb
```

### 5. Run All Cells
- Use **Kernel → Restart & Run All**
- All plots auto-save to `outputs/`

### 6. (Optional) Run Scripts Directly
```bash
cd src
python data_generation.py   # generates data/synthetic_loan_data.csv
```

---

## 📤 Push to GitHub

```bash
git init
git add .
git commit -m "feat: complete loan approval ML assignment — DT + RF"
git branch -M main
git remote add origin https://github.com/<your-username>/loan-approval-ml.git
git push -u origin main
```

---

## 📸 Output Screenshots

| EDA Distributions | Feature Importance |
|---|---|
| ![EDA](outputs/plots/eda_distributions.png) | ![FI](outputs/feature_importance.png) |

| Overfitting Curve | ROC Curves |
|---|---|
| ![OC](outputs/overfitting_curve.png) | ![ROC](outputs/plots/roc_curves.png) |

---

## 🔬 Extra Trees Comparison

See [extra_trees_comparison.md](extra_trees_comparison.md) for a full comparison including:
- Splitting logic differences
- Speed benchmarks (~1.5–2× faster than RF)  
- Performance on the loan dataset
- When to choose each

---

## 📚 References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
- Geurts, P., Ernst, D., Wehenkel, L. (2006). Extremely Randomized Trees. *Machine Learning*, 63, 3–42.
- scikit-learn documentation: https://scikit-learn.org/stable/
