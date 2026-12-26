import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "charts")
os.makedirs(OUT, exist_ok=True)
COLOR = "#1F4E79"
LIGHT = "#9DB7D5"

results = pd.read_csv(os.path.join(BASE, "data", "model_results.csv"))
bundle = joblib.load(os.path.join(BASE, "models", "best_model.pkl"))
model, features, name = bundle["model"], bundle["features"], bundle["name"]
test = pd.read_csv(os.path.join(BASE, "data", "test.csv"))
cleaned = pd.read_csv(os.path.join(BASE, "data", "cleaned_listings.csv"))

actual = test["price_pkr"].values
pred = np.expm1(model.predict(test[features]))


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200)
    plt.close(fig)


# 1. R2 comparison
r = results.sort_values("R2")
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(r["Model"], r["R2"],
               color=[COLOR if m == name else LIGHT for m in r["Model"]])
ax.bar_label(bars, fmt="%.3f", padding=3)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("R² score (higher is better)")
ax.set_title("R² of the six models on the test set")
save(fig, "1_r2_comparison.png")

# 2. MAE and RMSE comparison (in million PKR)
r = results.sort_values("RMSE")
x = np.arange(len(r))
w = 0.4
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w / 2, r["MAE"] / 1e6, w, label="MAE", color=COLOR)
ax.bar(x + w / 2, r["RMSE"] / 1e6, w, label="RMSE", color=LIGHT)
ax.set_xticks(x)
ax.set_xticklabels(r["Model"], rotation=20, ha="right")
ax.set_ylabel("Error (million PKR)")
ax.set_title("Average error (MAE) and large-error measure (RMSE)")
ax.legend()
save(fig, "2_error_comparison.png")

# 3. Actual vs predicted prices (log scale)
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(actual / 1e6, pred / 1e6, alpha=0.6, color=COLOR, edgecolor="white")
lo = min(actual.min(), pred.min()) / 1e6
hi = max(actual.max(), pred.max()) / 1e6
ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Actual price (million PKR, log scale)")
ax.set_ylabel("Predicted price (million PKR, log scale)")
ax.set_title(f"{name}: actual vs predicted prices")
ax.legend()
save(fig, "3_actual_vs_predicted.png")

# 4. Top 10 most important inputs
imp = pd.Series(model.feature_importances_, index=features).sort_values().tail(10)
labels = [s.replace("location_area_", "Location: ") for s in imp.index]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(labels, imp.values, color=COLOR)
ax.set_xlabel("Importance (%)")
ax.set_title(f"Top 10 inputs for {name}")
save(fig, "4_feature_importance.png")

# 5. Distribution of house prices
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(cleaned["price_pkr"] / 1e6, bins=40, color=COLOR)
ax.set_xlabel("Price (million PKR)")
ax.set_ylabel("Number of houses")
ax.set_title(f"Distribution of house prices ({len(cleaned)} listings)")
save(fig, "5_price_distribution.png")

print("Charts saved in:", OUT)