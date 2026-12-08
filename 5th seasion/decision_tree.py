import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn import tree
import matplotlib.pyplot as plt

np.random.seed(42)
N = 100

# --- Features ---
income = np.random.normal(loc=55, scale=20, size=N).clip(15, 120).round(0).astype(int)
age = np.random.randint(18, 75, size=N)
history = np.random.randint(0, 101, size=N)

score_numeric = 0.4 * income + 0.4 * history + np.random.normal(0, 10, size=N)
credit_score = np.where(score_numeric < 40, "C",
                np.where(score_numeric < 65, "B", "A"))

# --- Target ---
score = (
    (income > 45).astype(int) * 2
    + (history > 50).astype(int) * 2
    + (credit_score == "A").astype(int) * 2
    + (credit_score == "B").astype(int) * 1
    + (age >= 21).astype(int) * 1
)
approved = (score >= 5).astype(int)

# --- Dataset ---
df = pd.DataFrame({
    "income": income,
    "age": age,
    "credit score": credit_score,
    "history": history,
    "approved": approved,
})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# --- Encode ---
encoder = OrdinalEncoder(categories=[["C", "B", "A"]])
df["credit score"] = encoder.fit_transform(df[["credit score"]]).astype(int)

# --- Split ---
X = df.drop("approved", axis=1)
y = df["approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Train ---
clf = tree.DecisionTreeClassifier(max_depth=4, random_state=42)
clf.fit(X_train, y_train)

# --- Predict ---
y_train_pred = clf.predict(X_train)
y_test_pred  = clf.predict(X_test)

# --- Accuracy ---
train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)

print(f"Train accuracy: {train_acc:.4f}")
print(f"Test  accuracy: {test_acc:.4f}")

print("\nConfusion matrix (test):\n", confusion_matrix(y_test, y_test_pred))
print("\nClassification report (test):\n",
      classification_report(y_test, y_test_pred, target_names=["Rejected", "Approved"]))

# --- Plot confusion matrix ---
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)
disp.plot(cmap="Purples", values_format="d")
plt.title("Confusion Matrix — Decision Tree (Test Set)")
plt.show()

# --- Plot tree ---
plt.figure(figsize=(20, 10))
tree.plot_tree(
    clf,
    feature_names=X.columns,
    class_names=["Rejected", "Approved"],
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.show()