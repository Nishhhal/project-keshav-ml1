import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder

# Load original training data (to get encoders, medians, etc.)
train = pd.read_csv("ML/train.csv")
test = pd.read_csv("ML/test.csv")

# ---- Identify target and delivery columns ----
def find_column(df, candidates):
    cols = df.columns.tolist()
    norm = {c.lower().replace(" ", "").replace("_",""): c for c in cols}
    for cand in candidates:
        key = cand.lower().replace(" ", "").replace("_","")
        if key in norm:
            return norm[key]
    return None

target_col = find_column(train, ["Transport Cost", "Transport_Cost", "TransportCost"])
delivery_col = find_column(train, ["Delivery Days", "Delivery_Days", "Delivery", "Delivery_Date", "DeliveryDays"])

# ---- Copy for consistent structure ----
df_test = test.copy()

# ---- Handle negative delivery days ----
if delivery_col:
    df_test[delivery_col] = pd.to_numeric(df_test[delivery_col], errors='coerce')
    neg_mask = df_test[delivery_col] < 0
    if neg_mask.any():
        median_delivery = train.loc[train[delivery_col] >= 0, delivery_col].median()
        if np.isnan(median_delivery):
            median_delivery = train[delivery_col].abs().median()
        df_test.loc[neg_mask, delivery_col] = median_delivery

# ---- Numeric imputation using training means ----
numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
if target_col in numeric_cols:
    numeric_cols.remove(target_col)

means = train[numeric_cols].mean()
df_test[numeric_cols] = df_test[numeric_cols].fillna(means)

# ---- Categorical encoding using OrdinalEncoder fitted on train ----
cat_cols = train.select_dtypes(include=['object', 'category']).columns.tolist()
id_like = [c for c in cat_cols if c.lower() in ("id","index","order_id","shipment_id","ticket_id")]
cat_cols = [c for c in cat_cols if c not in id_like]

train_cats = train[cat_cols].fillna("missing")
test_cats = df_test[cat_cols].fillna("missing")

ord_enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
ord_enc.fit(train_cats)

df_test[cat_cols] = ord_enc.transform(test_cats)

# ---- Drop low-variance columns if any were removed in training ----
if f"{target_col}_was_zero" in df_test.columns:
    df_test.drop(columns=[f"{target_col}_was_zero"], inplace=True)

# ---- Final structure must match training X ----
train_X = pd.read_csv("ML/X_preprocessed_train.csv")
df_test = df_test[train_X.columns.intersection(df_test.columns)]  # keep only training features
df_test = df_test.reindex(columns=train_X.columns, fill_value=0)  # ensure column order matches

# ---- Save preprocessed test ----
df_test.to_csv("ML/test_preprocessed.csv", index=False)
print("✅ Test data preprocessed and saved as ML/test_preprocessed.csv")
print(df_test.shape)
