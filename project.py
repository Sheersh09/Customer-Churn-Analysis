import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,confusion_matrix, roc_curve, roc_auc_score)

sns.set_style("whitegrid")
df = pd.read_csv("telco.csv")

# TotalCharges has 11 blank strings (new customers with 0 tenure) —
# convert to numeric, drop those rows.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])
df = df.drop(columns=["customerID"])

print("\nDATASET OVERVIEW\n")
print(f"Samples: {df.shape[0]}, Features: {df.shape[1] - 1}")
print(f"Class balance:{df['Churn'].value_counts()}")

# Plot 1: churn distribution 
plt.figure(figsize=(5, 4))
counts = df["Churn"].value_counts()
plt.bar(counts.index, counts.values, color=["seagreen", "indianred"]) # type: ignore
plt.ylabel("Number of customers")
plt.title("Churn Distribution")
plt.tight_layout()
plt.savefig("c1_churn_distribution.png", dpi=150)
plt.close()
print("\nSaved: c1_churn_distribution.png")

#  Plot 2: churn rate by contract type 
plt.figure(figsize=(6, 4))
contract_churn = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
contract_churn["Yes"].sort_values().plot(kind="barh", color="indianred")
plt.xlabel("Churn rate (%)")
plt.title("Churn Rate by Contract Type")
plt.tight_layout()
plt.savefig("c2_churn_by_contract.png", dpi=150)
plt.close()
print("Saved: c2_churn_by_contract.png")

# Plot 3: key numeric feature distributions by churn
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, feat in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.histplot(data=df, x=feat, hue="Churn", kde=True, ax=ax,
                 palette={"No": "seagreen", "Yes": "indianred"}, legend=(feat == "tenure"))
    ax.set_title(feat)
fig.suptitle("Key Feature Distributions by Churn")
plt.tight_layout()
plt.savefig("c3_feature_distributions.png", dpi=150)
plt.close()
print("Saved: c3_feature_distributions.png")

# Plot 4: correlation heatmap (numeric features only)
numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
plt.figure(figsize=(5, 4))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Among Numeric Features")
plt.tight_layout()
plt.savefig("c4_correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: c4_correlation_heatmap.png")


# PART 2 — PREP + TRAIN MODELS
y = (df["Churn"] == "Yes").astype(int)
X = pd.get_dummies(df.drop(columns=["Churn"]), drop_first=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Plot 5: PCA projection to 2D (many one-hot columns compressed)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(7, 6))
plt.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], c="seagreen", label="No churn", alpha=0.5, s=15)
plt.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], c="indianred", label="Churn", alpha=0.5, s=15)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.title("PCA Projection: All Features Compressed to 2D")
plt.legend()
plt.tight_layout()
plt.savefig("c5_pca_projection.png", dpi=150)
plt.close()
print("Saved: c5_pca_projection.png")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42),
}

results = {}
predictions = {}
probabilities = {}

print("\nMODEL RESULTS")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    predictions[name] = y_pred
    probabilities[name] = y_prob
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }
    print(f"\n{name}:")
    for metric, val in results[name].items():
        print(f"  {metric:10s}: {val:.4f}")

results_df = pd.DataFrame(results).T

# PART 3 — VISUALIZE MODEL EVALUATION
# Plot 6: metric comparison across models
results_df[["Accuracy", "Precision", "Recall", "F1"]].plot(
    kind="bar", figsize=(10, 6), colormap="viridis"
)
plt.title("Model Comparison Across Metrics")
plt.ylabel("Score")
plt.xticks(rotation=20)
plt.ylim(0.4, 0.9)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("c6_metric_comparison.png", dpi=150)
plt.close()
print("\nSaved: c6_metric_comparison.png")

# Plot 7: confusion matrices grid 
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, (name, y_pred) in zip(axes.flat, predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
axes.flat[-1].axis("off")
fig.suptitle("Confusion Matrices")
plt.tight_layout()
plt.savefig("c7_confusion_matrices.png", dpi=150)
plt.close()
print("Saved: c7_confusion_matrices.png")

# Plot 8: ROC curves, all models overlaid
plt.figure(figsize=(7, 6))
for name, y_prob in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]["ROC-AUC"]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — All Models")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig("c8_roc_curves.png", dpi=150)
plt.close()
print("Saved: c8_roc_curves.png")

best_model = results_df["F1"].idxmax()
print(f"\nBEST MODEL (by F1 score): {best_model}")
print(results_df.loc[best_model])