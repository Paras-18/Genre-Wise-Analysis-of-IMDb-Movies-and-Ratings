# =========================================================
# PREDICTIVE ANALYTICS PROJECT
# IMDb Movie Dataset
# =========================================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc


# =========================================================
# OBJECTIVE 1: Problem Definition
# =========================================================
print("\nOBJECTIVE 1: Problem Definition")

df = pd.read_csv(r"imdb_15k_movies.csv")


# =========================================================
# OBJECTIVE 2: Data Cleaning & Preparation
# =========================================================
print("\nOBJECTIVE 2: Data Cleaning & Preparation")

df = df.dropna(subset=[
    "averageRating", "runtimeMinutes", "startYear", "genre_count"
])

df["success"] = (df["averageRating"] >= 7).astype(int)


# =========================================================
# OBJECTIVE 3: Exploratory Data Analysis
# =========================================================
print("\nOBJECTIVE 3: Exploratory Data Analysis")

print(df[["averageRating", "runtimeMinutes", "startYear", "genre_count"]].describe())


# =========================================================
# OBJECTIVE 4: Rating Distribution (Histogram)
# =========================================================
print("\nOBJECTIVE 4: Rating Distribution")

plt.figure(figsize=(6,4))
plt.hist(df["averageRating"], bins=30, edgecolor="black")
plt.title("Rating Distribution")
plt.xlabel("Average Rating")
plt.ylabel("Frequency")
plt.grid(alpha=0.3)
plt.show()


# =========================================================
# OBJECTIVE 5: Hit vs Flop Distribution (Bar Chart)
# =========================================================
print("\nOBJECTIVE 5: Hit vs Flop Distribution")

plt.figure(figsize=(5,4))
df["success"].value_counts().plot(kind="bar", edgecolor="black")
plt.xticks([0,1], ["Flop", "Hit"], rotation=0)
plt.title("Hit vs Flop Distribution")
plt.ylabel("Count")
plt.grid(axis="y", alpha=0.3)
plt.show()


# =========================================================
# OBJECTIVE 6: Runtime vs Rating Relationship
# =========================================================
print("\nOBJECTIVE 6: Runtime vs Rating Relationship")

plt.figure(figsize=(6,4))
plt.scatter(df["runtimeMinutes"], df["averageRating"], alpha=0.5)
plt.xlabel("Runtime (Minutes)")
plt.ylabel("Average Rating")
plt.title("Runtime vs Rating")
plt.grid(alpha=0.3)
plt.show()


# =========================================================
# OBJECTIVE 7: Feature Selection & Data Split
# =========================================================
print("\nOBJECTIVE 7: Feature Selection & Data Split")

X = df[["runtimeMinutes", "startYear", "genre_count"]]
y = df["success"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)


# =========================================================
# OBJECTIVE 8: Model Training
# =========================================================
print("\nOBJECTIVE 8: Model Training")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():

    if name == "Logistic Regression":
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        y_prob = model.predict_proba(X_test_s)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "prob": y_prob
    }

    print(f"{name} Accuracy: {results[name]['accuracy']:.4f}")


# =========================================================
# OBJECTIVE 9: Model Accuracy Comparison
# =========================================================
print("\nOBJECTIVE 9: Model Accuracy Comparison")

plt.figure(figsize=(6,4))
plt.bar(results.keys(),
        [results[m]["accuracy"] for m in results],
        edgecolor="black")
plt.ylim(0,1)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.grid(axis="y", alpha=0.3)
plt.show()


# =========================================================
# OBJECTIVE 10: ROC Curve Analysis
# =========================================================
print("\nOBJECTIVE 10: ROC Curve Analysis")

auc_scores = {}

plt.figure(figsize=(6,5))
for name in ["Logistic Regression", "Random Forest"]:
    fpr, tpr, _ = roc_curve(y_test, results[name]["prob"])
    roc_auc = auc(fpr, tpr)
    auc_scores[name] = roc_auc
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

plt.plot([0,1], [0,1], "k--", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# =========================================================
# OBJECTIVE 11: Final Model Performance (Bar Chart)
# =========================================================

print("\nOBJECTIVE 11: FINAL MODEL COMPARISON\n")

model_names = []
accuracy_scores = []
auc_scores = []

for name in results:
    model_names.append(name)
    accuracy_scores.append(results[name]["accuracy"])

    # ROC–AUC calculation
    fpr, tpr, _ = roc_curve(y_test, results[name]["prob"])
    auc_scores.append(auc(fpr, tpr))

# Comparison table
compare_df = pd.DataFrame({
    "Model": model_names,
    "Accuracy": accuracy_scores,
    "AUC": auc_scores
})

print("MODEL COMPARISON TABLE")
print(compare_df)

# Best model selection
best_row = compare_df.sort_values(
    by=["Accuracy", "AUC"], ascending=False
).iloc[0]

print("\n==============================")
print("BEST MODEL RESULT")
print("==============================")
print("Best Model :", best_row["Model"])
print("Accuracy   :", round(best_row["Accuracy"], 3))
print("AUC        :", round(best_row["AUC"], 3))


# Bar chart for final comparison
compare_df.set_index("Model")[["Accuracy", "AUC"]].plot(
    kind="bar", figsize=(6,4), edgecolor="black"
)
plt.title("Final Model Comparison")
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)
plt.show()



