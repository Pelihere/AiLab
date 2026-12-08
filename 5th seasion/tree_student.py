import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import tree
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report

np.random.seed(42)
N = 100

# --- Features ---
study_hours    = np.random.randint(0, 20, size=N)
attendance     = np.random.randint(40, 101, size=N)
previous_score = np.random.randint(0, 101, size=N)

# --- Target ---
score = (
    (study_hours >= 8).astype(int) * 2
    + (attendance >= 70).astype(int) * 2
    + (previous_score >= 50).astype(int) * 2
)

passed = (score >= 4).astype(int)

# --- Build dataset ---
df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_score": previous_score,
    "passed": passed
})

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(df.head())

# --- Train/test split ---
X = df.drop("passed", axis=1)
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nFull dataset shape :", df.shape)
print("X_train shape      :", X_train.shape)
print("X_test shape       :", X_test.shape)
print("y_train shape      :", y_train.shape)
print("y_test shape       :", y_test.shape)

print("\nTrain class balance:\n", y_train.value_counts())
print("\nTest class balance:\n", y_test.value_counts())

# --- Train Decision Tree ---
clf = tree.DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

clf = clf.fit(X_train, y_train)

# --- Predictions ---
y_train_pred = clf.predict(X_train)
y_test_pred  = clf.predict(X_test)

# --- Accuracy ---
train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test, y_test_pred)

print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy    : {test_acc:.4f}")

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
print("\nConfusion Matrix:\n", cm)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_test_pred,
    display_labels=["Failed", "Passed"],
    cmap=plt.cm.Blues
)

plt.title("Student Performance - Confusion Matrix")
plt.show()

# --- Plot Decision Tree ---
plt.figure(figsize=(14, 8))

tree.plot_tree(
    clf,
    feature_names=X.columns,
    class_names=["Failed", "Passed"],
    filled=True,
    rounded=True,
    fontsize=10
)

plt.title("Student Pass/Fail Prediction")
plt.show()

# --- NEW: Classification report + feature importance ---
print("\n--- Classification Report ---")
print(classification_report(y_test, y_test_pred, target_names=["Failed", "Passed"]))

print("--- Feature Importance ---")
for name, imp in zip(X.columns, clf.feature_importances_):
    print(f"{name:15s}: {imp:.3f}")

# --- NEW: Predict a new student ---
new_student = pd.DataFrame({
    "study_hours": [12],
    "attendance": [85],
    "previous_score": [70]
})

pred = clf.predict(new_student)[0]
proba = clf.predict_proba(new_student)[0]

print("\n--- New Student Prediction ---")
print(f"study_hours=12, attendance=85, previous_score=70")
print(f"Prediction: {'Passed' if pred == 1 else 'Failed'}")
print(f"Probability (Failed, Passed): {proba.round(3)}") 