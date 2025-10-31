"""
Cash Flow Forecasting (Telecom AR/AP) using Machine Learning
------------------------------------------------------------
✓ Synthetic telecom dataset (AR, AP, subscribers, ARPU, churn, capex, marketing)
✓ Feature engineering with lags & rolling windows
✓ RandomForest model for next-month net cashflow forecast
✓ Prints performance + saves CSVs + shows plot
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import math

# -----------------------------
# 1) Generate Synthetic Telecom Data
# -----------------------------
np.random.seed(42)
n_months = 72
start = pd.Timestamp("2019-01-01")
dates = pd.date_range(start, periods=n_months, freq="MS")

data = pd.DataFrame({"date": dates})
data["month_idx"] = np.arange(len(data))

# Telecom-like KPIs
data["arpu"] = 25 + 2 * np.sin(2 * np.pi * data["month_idx"] / 12) + 0.05*data["month_idx"] + np.random.normal(0, 1, n_months)
data["subscribers"] = 1_000_000 + 5000*data["month_idx"] + np.random.normal(0, 20_000, n_months)
data["churn_rate"] = 0.015 + 0.005 * np.sin(2 * np.pi * data["month_idx"] / 24) + np.random.normal(0, 0.002, n_months)
data["churn_rate"] = data["churn_rate"].clip(0.005, 0.05)
data["cost_per_user"] = 8 + 0.4*np.cos(2*np.pi*data["month_idx"]/12) + np.random.normal(0, 0.5, n_months)
data["capex"] = 5_000_000 + 1_000_000*np.sin(2*np.pi*data["month_idx"]/36) + np.random.normal(0, 300_000, n_months)
data["marketing"] = 500_000 + 100_000*np.sin(2*np.pi*data["month_idx"]/12 + 1) + np.random.normal(0, 50_000, n_months)

# AR and AP calculation
collectability = 0.92 + 0.05 * np.sin(2 * np.pi * data["month_idx"] / 12)
data["AR"] = (data["subscribers"] * data["arpu"] * collectability).round(2)

vendor_base = data["subscribers"] * data["cost_per_user"]
capex_payment = 0.6 * data["capex"] * (np.random.rand(n_months) < 0.2)
data["AP"] = (vendor_base + capex_payment + data["marketing"]).round(2)

data["net_cashflow"] = (data["AR"] - data["AP"]).round(2)
df = data.copy()

# -----------------------------
# 2) Feature Engineering
# -----------------------------

def add_lag_features(df, col, lags):
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df

def add_rolling_features(df, col, windows):
    for w in windows:
        df[f"{col}_roll{w}"] = df[col].shift(1).rolling(window=w, min_periods=1).mean()
    return df

feature_df = df.copy()
for col in ["AR","AP","net_cashflow","subscribers","arpu","marketing"]:
    feature_df = add_lag_features(feature_df, col, [1,2,3])
    feature_df = add_rolling_features(feature_df, col, [3,6])

# seasonal features
feature_df["month"] = feature_df["date"].dt.month
feature_df["month_sin"] = np.sin(2*np.pi*feature_df["month"]/12)
feature_df["month_cos"] = np.cos(2*np.pi*feature_df["month"]/12)

# target = next month’s net cashflow
feature_df["target_next_net_cashflow"] = feature_df["net_cashflow"].shift(-1)

# clean up
feature_df = feature_df.dropna().reset_index(drop=True)

# -----------------------------
# 3) Train/Test Split (Time-Series)
# -----------------------------
feature_cols = [c for c in feature_df.columns if c not in ["date", "target_next_net_cashflow", "net_cashflow", "AR", "AP"]]

X = feature_df[feature_cols]
y = feature_df["target_next_net_cashflow"]

tscv = TimeSeriesSplit(n_splits=4)
train_idx, test_idx = list(tscv.split(X))[-1]

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# -----------------------------
# 4) Train Model
# -----------------------------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -----------------------------
# 5) Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = math.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")

# -----------------------------
# 6) Plot Forecast vs Actual
# -----------------------------
results = feature_df.iloc[test_idx][["date", "net_cashflow"]].reset_index(drop=True)
results["actual_next_net_cashflow"] = y_test.reset_index(drop=True)
results["predicted_next_net_cashflow"] = y_pred

plt.figure(figsize=(10,5))
plt.plot(results["date"], results["actual_next_net_cashflow"], label="Actual next-month net cashflow")
plt.plot(results["date"], results["predicted_next_net_cashflow"], "--", label="Predicted next-month net cashflow")
plt.title("Actual vs Predicted: Next-Month Net Cashflow (Telecom)")
plt.xlabel("Date")
plt.ylabel("Net Cashflow (USD)")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# 7) Feature Importance
# -----------------------------
fi = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nTop Feature Importances:")
print(fi.head(10))

# -----------------------------
# 8) Save CSVs
# -----------------------------
df.to_csv("synthetic_telecom_ar_ap.csv", index=False)
feature_df.to_csv("telecom_features_for_model.csv", index=False)
results.to_csv("telecom_cashflow_forecast_results.csv", index=False)

print("\n✅ CSVs saved:")
print("synthetic_telecom_ar_ap.csv")
print("telecom_features_for_model.csv")
print("telecom_cashflow_forecast_results.csv")
