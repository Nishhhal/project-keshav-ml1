import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb
import matplotlib.pyplot as plt

# ===============================
# LOAD DATA
# ===============================
# Load processed data
X = pd.read_csv("ML/X_preprocessed_train.csv")
y = pd.read_csv("ML/y_train.csv").squeeze()

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Split into training and validation sets
train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

# ===============================
# MODEL PARAMETERS
# ===============================
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': 42
}

# ===============================
# TRAIN WITH EARLY STOPPING (CALLBACKS)
# ===============================
gbm = lgb.train(
    params,
    train_data,
    num_boost_round=1000,  # large number; early stopping will cut it off automatically
    valid_sets=[val_data],
    callbacks=[lgb.early_stopping(stopping_rounds=50), 
               lgb.log_evaluation(period=50)]  # print every 50 rounds
)

# ===============================
# EVALUATION
# ===============================
y_pred = gbm.predict(X_val, num_iteration=gbm.best_iteration)

rmse = mean_squared_error(y_val, y_pred, squared=False)
r2 = r2_score(y_val, y_pred)
print(f"\n✅ Validation RMSE: {rmse:.4f}")
print(f"✅ Validation R²: {r2:.4f}")
print(f"Best iteration (early stopped): {gbm.best_iteration}")

# ===============================
# CROSS-VALIDATION
# ===============================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_model = lgb.LGBMRegressor(
    learning_rate=0.05,
    num_leaves=31,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    n_estimators=int(gbm.best_iteration),
    random_state=42
)

cv_scores = cross_val_score(cv_model, X, y, cv=kf, scoring='r2', n_jobs=-1)
print(f"\n5-Fold CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ===============================
# FEATURE IMPORTANCES
# ===============================
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": gbm.feature_importance(importance_type='gain')
}).sort_values(by="importance", ascending=False)

print("\nTop 20 most important features:")
print(importance_df.head(20))

plt.figure(figsize=(10,6))
plt.barh(importance_df['feature'][:20][::-1], importance_df['importance'][:20][::-1])
plt.title("Top 20 Feature Importances (LightGBM)")
plt.tight_layout()
plt.show()
# Load preprocessed test set
test = pd.read_csv("ML/test_preprocessed.csv")

# Predict using best iteration
test_pred = gbm.predict(test, num_iteration=gbm.best_iteration)

# Create final submission file
submission = pd.DataFrame({
    "Hospital_Id": pd.read_csv("ML/test.csv")["Hospital_Id"],
    "Transport_Cost": test_pred
})
submission.to_csv("ML/predictions123.csv", index=False)
print("\n✅ Final predictions saved to ML/predictions123.csv")
print(submission.head(10))
