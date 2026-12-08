import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)

N = 50

# --- Generate data ---
age    = np.random.randint(18, 70, size=N)        # years
weight = np.random.randint(50, 110, size=N)       # kg
height = np.random.randint(150, 200, size=N)      # cm

# Calorie formula (approximate Mifflin-St Jeor style) + noise
calories = (
    10 * weight
    + 6.25 * height
    - 5 * age
    + 5
    + np.random.normal(0, 120, size=N)
)

calories = calories.round(0).astype(int)

# --- Build dataset ---
df = pd.DataFrame({
    "age": age,
    "weight": weight,
    "height": height,
    "calories": calories
})

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset:")
print(df.head(10))

# --- Features and target ---
X = df[["age", "weight", "height"]]
y = df["calories"]

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nFull dataset shape:", df.shape)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# --- Train Linear Regression ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Predictions ---
y_train_pred = model.predict(X_train)
y_test_pred  = model.predict(X_test)

# Example prediction: 30-year-old, 75 kg, 175 cm
sample = pd.DataFrame({"age": [30], "weight": [75], "height": [175]})
prediction = model.predict(sample)[0]

# --- Evaluation ---
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse  = mean_squared_error(y_test, y_test_pred)

train_r2 = r2_score(y_train, y_train_pred)
test_r2  = r2_score(y_test, y_test_pred)

print("\n--- Model Results ---")
print("Coefficients (age, weight, height):", model.coef_)
print("Intercept:", model.intercept_)

print(f"\nTraining MSE: {train_mse:.2f}")
print(f"Testing MSE : {test_mse:.2f}")

print(f"\nTraining R²: {train_r2:.4f}")
print(f"Testing R² : {test_r2:.4f}")

# --- Plots ---
# Plot 1: Actual vs Predicted
plt.figure(figsize=(10, 6))
plt.scatter(y_train, y_train_pred, color="blue", label="Training data")
plt.scatter(y_test,  y_test_pred,  color="green", label="Testing data")

lims = [min(y.min(), y_train_pred.min()), max(y.max(), y_test_pred.max())]
plt.plot(lims, lims, color="red", linewidth=2, label="Perfect prediction")

plt.xlabel("Actual Calories")
plt.ylabel("Predicted Calories")
plt.title("Daily Calorie Prediction - Multiple Linear Regression")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot 2: Calories vs Weight
plt.figure(figsize=(10, 6))
plt.scatter(df["weight"], df["calories"], color="purple", alpha=0.6, label="Data")

w_range = np.linspace(df["weight"].min(), df["weight"].max(), 100)
line_df = pd.DataFrame({
    "age": np.full_like(w_range, df["age"].mean()),
    "weight": w_range,
    "height": np.full_like(w_range, df["height"].mean())
})

# FIX: use np.asarray to avoid pandas index misalignment
plt.plot(w_range, model.predict(line_df), color="red", linewidth=2,
         label="Regression (age/height = mean)")

plt.xlabel("Weight (kg)")
plt.ylabel("Calories")
plt.title("Calories vs Weight")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nPredicted calories for a 30-year-old, 75 kg, 175 cm person:",
      f"{prediction:.0f} kcal/day")

# --- NEW: Show model equation + feature importance ---
print("\n--- Model Equation ---")
print(f"calories = {model.coef_[0]:.2f}*age + {model.coef_[1]:.2f}*weight "
      f"+ {model.coef_[2]:.2f}*height + {model.intercept_:.2f}")

print("\n--- Feature Importance (absolute coefficient) ---")
for name, coef in zip(X.columns, model.coef_):
    print(f"{name:8s}: {abs(coef):.3f}")