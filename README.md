<h1 align="center">Customer Churn Analysis</h1>

<p align="center">
  <b>Why do telecom customers leave? Eight graphs that answer the question, and five models that try to predict it.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python 3">
  <img src="https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Matplotlib_%2B_seaborn-graphs-11557C" alt="Matplotlib and seaborn">
  <img src="https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
</p>

<p align="center">
  <a href="#key-findings">Findings</a> ·
  <a href="#understanding-the-data">Data graphs</a> ·
  <a href="#comparing-the-models">Model graphs</a> ·
  <a href="#how-to-run">How to run</a> ·
  <a href="#limitations">Limitations</a>
</p>

<p align="center">
  <img src="plots/c2_churn_by_contract.png" alt="Churn rate by contract type: month-to-month 43%, one year 11%, two year 3%" width="600">
</p>

**This was my coursework project for Graph Visualization (DSE3151) at Manipal University Jaipur.** The aim was to understand a real dataset through graphs: first to explore the customers, then to compare how well different models predict who will leave. The models are standard ones, because the focus is on what the graphs show.

## Key findings

| | Finding | Graph |
|---|---|---|
| 📄 | **Contract type shows a huge gap.** 43% of month-to-month customers left, against 11% on one-year and 3% on two-year contracts. | [Plot 2](#2-contract-type) |
| ⏱️ | **New customers leave most.** Half of those who left had been customers for 10 months or less. For those who stayed, the midpoint is 38 months. | [Plot 3](#3-tenure-and-charges) |
| 💳 | **Leavers pay more per month:** a median of $79.65, against $64.45 for those who stayed. | [Plot 3](#3-tenure-and-charges) |
| 🎯 | **The simplest model did best.** Logistic Regression has the highest F1 (0.609) and ROC-AUC (0.836) of the five. | [Plots 6–8](#comparing-the-models) |
| ⚠️ | **Accuracy is misleading here.** Always answering "won't leave" already scores 73.4%, and the Decision Tree does worse than that. | [Plot 1](#1-how-many-customers-leave) |

## Dataset

[IBM Telco Customer Churn](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv): 7,043 customers and 21 columns covering their services, contract, billing and whether they left (`Churn`). It is included here as `telco.csv`.

**Cleaning:** `TotalCharges` was stored as text and is blank for 11 new customers. Those rows are dropped, leaving **7,032**. The customer ID is removed because it says nothing about behaviour.

## Understanding the data

### 1. How many customers leave?

<img src="plots/c1_churn_distribution.png" alt="Bar chart: 5,163 customers stayed, 1,869 left" width="420">

1,869 of 7,032 customers left, or **26.6%**. The classes are unbalanced, so accuracy alone can't be trusted later on.

### 2. Contract type

The graph at the top of this page. Month-to-month customers leave about **15 times** as often as those on two-year contracts. This doesn't prove that a longer contract *makes* people stay: loyal customers may simply choose longer contracts.

### 3. Tenure and charges

![Histograms of tenure, monthly charges and total charges, split by churn](plots/c3_feature_distributions.png)

- **Tenure:** those who left are concentrated in the first few months.
- **Monthly charges:** the cheapest plans (around $20) lose few customers. Most losses are between $70 and $110.
- **Total charges:** leavers have paid less in total, mainly because they left early.

### 4. Which numbers move together?

<img src="plots/c4_correlation_heatmap.png" alt="Correlation heatmap of four numeric features" width="440">

`TotalCharges` follows `tenure` closely (0.83) and `MonthlyCharges` (0.65), as expected, since it is roughly one multiplied by the other. It adds little new information.

### 5. All features in one picture

<img src="plots/c5_pca_projection.png" alt="PCA scatter plot with two separate groups of customers" width="560">

PCA squeezes all 30 feature columns into two dimensions, which keep 45% of the variation.

- **The two groups aren't "left" and "stayed".** The small group on the right is exactly the 1,520 customers **without internet service**. Only 7% of them left, against 32% in the large group.
- **Inside the large group the colours overlap.** No clean line separates the customers who leave, which warns us that prediction will be hard.

## Comparing the models

The data is split 80/20, keeping the same share of churn in both parts. All scores are on the 1,407 test customers.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.804** | **0.648** | **0.575** | **0.609** | **0.836** |
| Random Forest | 0.790 | 0.626 | 0.519 | 0.567 | 0.816 |
| SVM | 0.787 | 0.626 | 0.492 | 0.551 | 0.791 |
| KNN | 0.756 | 0.540 | 0.540 | 0.540 | 0.768 |
| Decision Tree | 0.719 | 0.472 | 0.468 | 0.470 | 0.639 |
| *Always "won't leave"* | *0.734* | – | *0* | – | *0.500* |

**Precision:** of the customers flagged as leaving, how many really left. **Recall:** of those who really left, how many were flagged.

### 6. Scores side by side

![Grouped bar chart of accuracy, precision, recall and F1 for five models](plots/c6_metric_comparison.png)

Every model looks good on accuracy and much weaker on recall. The vertical axis starts at 0.4, so differences look larger than they are.

### 7. What kind of mistakes?

![Confusion matrices for the five models](plots/c7_confusion_matrices.png)

Logistic Regression finds 215 of the 374 customers who left and **misses 159**. For a company trying to keep its customers, those misses matter most.

### 8. Performance at every threshold

<img src="plots/c8_roc_curves.png" alt="ROC curves for the five models" width="560">

A curve closer to the top left is better. Logistic Regression is highest overall. The Decision Tree is close to a single corner because it answers almost only yes or no, with few probabilities in between.

## What a company could do with this

- **Focus on the first year:** 55% of those who left did so within 12 months.
- **Test an offer** that moves month-to-month customers to a longer contract, and measure whether they really stay longer.
- **Lower the model's threshold** to catch more leavers, if contacting a customer costs less than losing one.

## How to run

```bash
git clone https://github.com/Sheersh09/Customer-Churn-Analysis.git
cd Customer-Churn-Analysis
pip install -r requirements.txt
python project.py
```

The script prints the results and saves the eight graphs in the main folder. The copies shown on this page are in `plots/`.

```
├── project.py          cleaning, graphs and models
├── telco.csv           dataset
├── plots/              the eight graphs
└── requirements.txt    Python packages
```

## Limitations

- **One split, default settings.** The models weren't tuned or cross-validated, so small gaps between them may not be real.
- **Scaling was fitted before splitting the data.** It should be fitted on the training part only. The labels aren't involved, so the effect is probably small.
- **Class imbalance isn't handled**, which is one reason recall is low.
- **Patterns, not causes.** The graphs show what goes together with leaving, not why customers leave.

**Next steps:** cross-validation, class weights to raise recall, and an interactive dashboard of these graphs.
