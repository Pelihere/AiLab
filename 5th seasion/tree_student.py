import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

np.random.seed(42)
N = 100

df = pd.DataFrame({
    "study_hours":    np.random.randint(0, 20, N),
    "attendance":     np.random.randint(40, 101, N),
    "previous_score": np.random.randint(0, 101, N),
})

df["passed"] = (
    (df.study_hours >= 8).astype(int) * 2
    + (df.attendance >= 70).astype(int) * 2
    + (df.previous_score >= 50).astype(int) * 2
    >= 4
).astype(int)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

X, y = df.drop("passed", axis=1), df["passed"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = tree.DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
pred_train, pred_test = clf.predict(X_train), clf.predict(X_test)

print(f"Train acc: {accuracy_score(y_train, pred_train):.4f} | Test acc: {accuracy_score(y_test, pred_test):.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred_test, labels=[0, 1]))
print("\n", classification_report(y_test, pred_test, target_names=["Failed", "Passed"]))
print("Feature Importance:", dict(zip(X.columns, clf.feature_importances_.round(3))))

ConfusionMatrixDisplay.from_predictions(y_test, pred_test, display_labels=["Failed", "Passed"], cmap=plt.cm.Blues)
plt.title("Confusion Matrix"); plt.show()

plt.figure(figsize=(14, 8))
tree.plot_tree(clf, feature_names=X.columns, class_names=["Failed", "Passed"], filled=True, rounded=True, fontsize=10)
plt.title("Student Pass/Fail Prediction"); plt.show()

new = pd.DataFrame({"study_hours": [12], "attendance": [85], "previous_score": [70]})
print(f"\nNew student → {'Passed' if clf.predict(new)[0] else 'Failed'} | P(Failed, Passed) = {clf.predict_proba(new)[0].round(3)}")