import pandas as pd
import numpy as np
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import optuna
import matplotlib.pyplot as plt
import pickle
import os
import sklearn

# ============================================================
# 1. OPTUNA HYPERPARAMETER TUNING
# ============================================================

def tune_adaboost_hyperparameters(X, y, n_trials=30, random_state=42):
    """Tune AdaBoostRegressor hyperparameters with Optuna (sklearn ≥1.2 compatible)."""

    def objective(trial):
        base_estimator = DecisionTreeRegressor(
            max_depth=trial.suggest_int("max_depth", 2, 10),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            random_state=random_state
        )

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 1.0, log=True),
            "loss": trial.suggest_categorical("loss", ["linear", "square", "exponential"]),
            "random_state": random_state
        }

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )

        # ✅ Handle sklearn version differences
        if sklearn.__version__ >= "1.2":
            model = AdaBoostRegressor(estimator=base_estimator, **params)
        else:
            model = AdaBoostRegressor(base_estimator=base_estimator, **params)

        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        return rmse

    study = optuna.create_study(direction="minimize", study_name="adaboost_tuning")
    study.optimize(objective, n_trials=n_trials)

    print("\n🎯 Best AdaBoost parameters found:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print(f"Best RMSE: {study.best_value:.4f}")

    return study.best_params


# ============================================================
# 2. MODEL TRAINING
# ============================================================

def train_adaboost_model(
    features_path,
    target_path,
    model_save_path="ML/adaboost_model.pkl",
    n_trials=25,
    test_size=0.2,
    random_state=42
):
    """Train AdaBoostRegressor with Optuna hyperparameter tuning."""

    print("=== Loading Training Data ===")
    X = pd.read_csv(features_path)
    y = pd.read_csv(target_path).squeeze()
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # --- Clean & log-transform target ---
    print("\n🧹 Cleaning target values...")
    y = pd.to_numeric(y, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if y.isna().sum() > 0:
        print(f"⚠️ Found {y.isna().sum()} invalid targets — filling with median.")
        y.fillna(y.median(), inplace=True)

    y = np.clip(y, np.percentile(y, 1), np.percentile(y, 99))
    y_log = np.log1p(y)

    # --- Tune hyperparameters ---
    print("\n=== Tuning AdaBoost Hyperparameters with Optuna ===")
    best_params = tune_adaboost_hyperparameters(X, y_log, n_trials=n_trials, random_state=random_state)

    # --- Build final model ---
    base_estimator = DecisionTreeRegressor(
        max_depth=best_params.get("max_depth", 5),
        min_samples_split=best_params.get("min_samples_split", 2),
        min_samples_leaf=best_params.get("min_samples_leaf", 1),
        random_state=random_state
    )

    final_params = {
        "n_estimators": best_params.get("n_estimators", 300),
        "learning_rate": best_params.get("learning_rate", 0.1),
        "loss": best_params.get("loss", "square"),
        "random_state": random_state
    }

    print("\n=== Final Training ===")
    X_train, X_val, y_train, y_val = train_test_split(X, y_log, test_size=test_size, random_state=random_state)

    # ✅ Version check for estimator arg
    if sklearn.__version__ >= "1.2":
        model = AdaBoostRegressor(estimator=base_estimator, **final_params)
    else:
        model = AdaBoostRegressor(base_estimator=base_estimator, **final_params)

    model.fit(X_train, y_train)

    # --- Evaluate ---
    y_train_pred = np.expm1(model.predict(X_train))
    y_val_pred = np.expm1(model.predict(X_val))
    y_train_true = np.expm1(y_train)
    y_val_true = np.expm1(y_val)

    train_rmse = np.sqrt(mean_squared_error(y_train_true, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))
    train_r2 = r2_score(y_train_true, y_train_pred)
    val_r2 = r2_score(y_val_true, y_val_pred)

    print("\n=== Evaluation ===")
    print(f"Train RMSE: {train_rmse:.2f}")
    print(f"Val RMSE:   {val_rmse:.2f}")
    print(f"Train R²:   {train_r2:.4f}")
    print(f"Val R²:     {val_r2:.4f}")
    print(f"RMSE diff (train - val): {train_rmse - val_rmse:.2f}")

    if abs(train_rmse - val_rmse) < val_rmse * 0.1:
        print("✅ Model generalizes well.")
    else:
        print("⚠️ Some overfitting detected.")

    # --- Save model ---
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    with open(model_save_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n✅ AdaBoost model saved to: {model_save_path}")

    feature_importance = get_feature_importance(model, X.columns)
    plot_feature_importance(feature_importance, top_n=20)

    return model, X.columns.tolist()


# ============================================================
# 3. FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=feature_names)
    else:
        print("⚠️ Feature importance not available for this model.")
        return pd.Series(dtype=float)

def plot_feature_importance(feature_importance, top_n=20):
    top_features = feature_importance.sort_values(ascending=False).head(top_n)
    plt.figure(figsize=(10, 8))
    top_features[::-1].plot(kind="barh")
    plt.title(f"Top {top_n} Most Important Features (AdaBoost)")
    plt.xlabel("Feature Importance")
    plt.tight_layout()
    out_path = "ML/adaboost_feature_importance.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ AdaBoost feature importance plot saved: {out_path}")


# ============================================================
# 4. PREDICTION
# ============================================================

def predict_and_save_adaboost(model_path, test_features_path, test_ids_path, output_path="ML/adaboost_predictions.csv"):
    print("\n=== Making Predictions with AdaBoost ===")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    X_test = pd.read_csv(test_features_path)
    ids = pd.read_csv(test_ids_path).iloc[:, 0].values
    preds_log = model.predict(X_test)
    preds = np.expm1(preds_log)

    df_out = pd.DataFrame({"Hospital_Id": ids, "Transport_Cost": preds})
    df_out.to_csv(output_path, index=False)

    print(f"✅ Predictions saved: {output_path}")
    print(df_out.head(10))
    print("\nPrediction stats:")
    print(f"Mean: {preds.mean():.2f}, Std: {preds.std():.2f}, Min: {preds.min():.2f}, Max: {preds.max():.2f}")
    return df_out


# ============================================================
# 5. MAIN PIPELINE
# ============================================================

if __name__ == "__main__":
    model, features = train_adaboost_model(
        features_path=r"ML/preprocessed_train3.csv",
        target_path=r"ML/preprocessed_train3_target.csv",
        model_save_path=r"ML/adaboost_transport_model.pkl",
        n_trials=25,
        random_state=42
    )

    predict_and_save_adaboost(
        model_path=r"ML/adaboost_transport_model.pkl",
        test_features_path=r"ML/preprocessed_test3.csv",
        test_ids_path=r"ML/preprocessed_test1_ids.csv",
        output_path=r"ML/adaboost_predictions.csv"
    )

    print("\n=== AdaBoost Pipeline Complete ===")
