import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)
N = 50

# --- Generate data  ---
df = pd.DataFrame({
    "age":    np.random.randint(18, 70, N),
    "weight": np.random.randint(50, 110, N),
    "height": np.random.randint(150, 200, N),
})


df["calories"] = (
    10 * df.weight + 6.25 * df.height - 5 * df.age + 5
    + np.random.normal(0, 120, N)
).round().astype(int)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

X, y = df[["age", "weight", "height"]], df["calories"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)
pred_train, pred_test = model.predict(X_train), model.predict(X_test)

print("Coefficients:", model.coef_, "| Intercept:", round(model.intercept_, 2))
print(f"Train MSE: {mean_squared_error(y_train, pred_train):.2f} | Test MSE: {mean_squared_error(y_test, pred_test):.2f}")
print(f"Train R²: {r2_score(y_train, pred_train):.4f} | Test R²: {r2_score(y_test, pred_test):.4f}")
print("\nEquation: calories = " + " + ".join(f"{c:.2f}*{n}" for n, c in zip(X.columns, model.coef_)) + f" + {model.intercept_:.2f}")

# --- Plot: Actual vs Predicted ---
plt.figure(figsize=(8, 6))
plt.scatter(y_train, pred_train, color="purple", label="Train")
plt.scatter(y_test, pred_test, color="gold", label="Test")
lims = [y.min(), y.max()]
plt.plot(lims, lims, "r-", lw=2, label="Perfect")
plt.xlabel("Actual Calories"); plt.ylabel("Predicted Calories")
plt.title("Calorie Prediction"); plt.legend(); plt.grid(True); plt.tight_layout()
plt.show()