import os
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

TRAIN_FILE = "data/train.csv"
TEST_FILE = "data/test.csv"
RESULTS_FILE = "data/model_results.csv"
MODEL_FILE = "models/best_model.pkl"
TARGET = "price_pkr"


def load_data():
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    # Same inputs as the final app: area, bedrooms, bathrooms, and location
    feature_cols = (["area_sqft", "bedrooms", "bathrooms"]
                    + [c for c in train.columns if c.startswith("location_area_")])
    return (train[feature_cols], train[TARGET],
            test[feature_cols], test[TARGET], feature_cols)


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05,
                                max_depth=5, random_state=42),
        "CatBoost": CatBoostRegressor(iterations=500, learning_rate=0.05,
                                      depth=6, random_seed=42, verbose=0),
    }


def main():
    X_train, y_train, X_test, y_test, feature_cols = load_data()
    print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
    print(f"Features used: {feature_cols}\n")

    results = []
    fitted = {}

    for name, model in get_models().items():
        print(f"Training {name}...")
        # Train on log(price) to handle the skewed prices
        model.fit(X_train, np.log1p(y_train))
        # Convert predictions back to PKR for the metrics
        predictions = np.expm1(model.predict(X_test))

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        results.append({"Model": name, "MAE": round(mae), "MSE": round(mse),
                        "RMSE": round(rmse), "R2": round(r2, 4)})
        fitted[name] = model

    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    os.makedirs("data", exist_ok=True)
    results_df.to_csv(RESULTS_FILE, index=False)

    print("\nModel comparison (prices in PKR, test set):")
    print(results_df.to_string(index=False))

    # Save the best model (by R2) with what the app needs to use it
    best_name = results_df.iloc[0]["Model"]
    os.makedirs("models", exist_ok=True)
    joblib.dump({
        "name": best_name,
        "model": fitted[best_name],
        "features": feature_cols,
        "log_target": True,
    }, MODEL_FILE)

    print(f"\nBest model: {best_name}")
    print(f"Saved to {MODEL_FILE}")
    print(f"Results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()