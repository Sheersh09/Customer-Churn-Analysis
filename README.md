# Customer Churn Prediction — Graph Visualization Project

**Course:** DSE3151 – Graph Visualization, Manipal University Jaipur

**Task:** Predict whether a telecom customer will churn (cancel their subscription), using data visualization to understand the dataset and to compare model performance.

---

## Overview

This project has three parts:

1. **EDA** — visualize the dataset itself to understand it, before any model is trained
2. **Modeling** — train 5 standard classification algorithms on the same data
3. **Evaluation** — visualize how well each model performed, and pick the best one

No custom/novel algorithms are used — the focus is on using visualization deliberately at each stage, not just at the end.

---

## Dataset

**IBM Telco Customer Churn** — 7,043 real telecom customers, 21 columns (services subscribed, contract type, billing info, tenure, and whether they churned).

- Source: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- Also included in this project folder as `telco.csv`
- After cleaning (11 rows with missing `TotalCharges` dropped): **7,032 usable rows**
- Target column: `Churn` (Yes/No) — reduced to 5,163 "No" vs 1,869 "Yes"

---

## Project Structure

```
.
├── churn_pipeline.py       # main script — run this
├── telco.csv                # dataset (must be in the same folder)
├── README.md                 # this file
└── outputs/                  # 8 PNG plots, generated when you run the script
    ├── c1_churn_distribution.png
    ├── c2_churn_by_contract.png
    ├── c3_feature_distributions.png
    ├── c4_correlation_heatmap.png
    ├── c5_pca_projection.png
    ├── c6_metric_comparison.png
    ├── c7_confusion_matrices.png
    └── c8_roc_curves.png
```

---

## Requirements

```
pandas
matplotlib
seaborn
scikit-learn
```

Install with:
```bash
pip install pandas matplotlib seaborn scikit-learn
```

---

## How to Run

Make sure `telco.csv` is in the same folder as `churn_pipeline.py`, then:

```bash
python churn_pipeline.py
```

This prints dataset stats and model results to the terminal, and saves 8 PNG files to the working directory. Running it again overwrites the same 8 files rather than creating duplicates.

---

## Pipeline Walkthrough

### Part 1 — Load, Clean, EDA
- Loads `telco.csv`, fixes the `TotalCharges` column (was stored as text with blanks), drops the customer ID column (not a real feature)
- **Plot 1:** overall churn distribution
- **Plot 2:** churn rate broken down by contract type — the clearest business insight in the dataset (month-to-month customers churn far more than customers on long contracts)
- **Plot 3:** distribution of tenure, monthly charges, and total charges, split by churn
- **Plot 4:** correlation heatmap across numeric features

### Part 2 — Prepare Features + Train Models
- Converts categorical columns (e.g. contract type) into numeric 0/1 columns
- Scales all features so no single column dominates due to its numeric range
- **Plot 5:** PCA projection — compresses all features down to 2 dimensions so class separation can be seen visually, before any model is trained
- Splits data 80/20 into train/test, then trains 5 classifiers: Logistic Regression, KNN, Decision Tree, Random Forest, SVM
- Each model's Accuracy, Precision, Recall, F1, and ROC-AUC are computed on the held-out test set

### Part 3 — Visualize Model Evaluation
- **Plot 6:** grouped bar chart comparing all 5 models across all 4 metrics
- **Plot 7:** confusion matrix grid, one per model — shows exactly which customers each model got right/wrong
- **Plot 8:** ROC curves for all 5 models overlaid on one plot, with AUC in the legend
- Best model (by F1 score) is printed at the end

---

## Results Summary

| Model               | Accuracy | Precision | Recall | F1    | ROC-AUC |
|---------------------|----------|-----------|--------|-------|---------|
| Logistic Regression | 0.804    | 0.648     | 0.575  | 0.609 | 0.836   |
| Random Forest        | 0.790    | 0.626     | 0.519  | 0.567 | 0.816   |
| SVM                  | 0.787    | 0.626     | 0.492  | 0.551 | 0.791   |
| KNN                  | 0.756    | 0.540     | 0.540  | 0.540 | 0.768   |
| Decision Tree         | 0.719    | 0.472     | 0.468  | 0.470 | 0.639   |

**Best model: Logistic Regression** (highest F1 and ROC-AUC)

Scores are modest compared to a typical toy dataset — this reflects that churn is a genuinely harder, noisier real-world prediction problem, not a weakness in the pipeline.

---
