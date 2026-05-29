# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import mean_squared_error, r2_score


# ==============================
# 2. LOAD DATASET
# ==============================
data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="MedHouseValue")

print("Dataset Preview:")
print(X.head())


# ==============================
# 3. TRAIN-TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 4. FEATURE SCALING
# ==============================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==============================
# 5. MODEL TRAINING
# ==============================

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)

# Ridge Regression
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
ridge_pred = ridge.predict(X_test_scaled)

# Decision Tree (no scaling needed)
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)


# ==============================
# 6. EVALUATION FUNCTION
# ==============================
def evaluate_model(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print("\n==============================")
    print(name)
    print("==============================")
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    return rmse, r2


# ==============================
# 7. MODEL EVALUATION
# ==============================
results = {}

results["Linear Regression"] = evaluate_model("Linear Regression", y_test, lr_pred)
results["Ridge Regression"] = evaluate_model("Ridge Regression", y_test, ridge_pred)
results["Decision Tree"] = evaluate_model("Decision Tree", y_test, dt_pred)


# ==============================
# 8. ACTUAL VS PREDICTED PLOT
# ==============================
plt.figure(figsize=(6,6))
plt.scatter(y_test, lr_pred, alpha=0.5)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()


# ==============================
# 9. MODEL COMPARISON GRAPH
# ==============================
models = list(results.keys())
rmse_values = [results[m][0] for m in models]
r2_values = [results[m][1] for m in models]

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.bar(models, rmse_values)
plt.title("RMSE Comparison")
plt.xticks(rotation=45)

plt.subplot(1,2,2)
plt.bar(models, r2_values)
plt.title("R2 Score Comparison")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()