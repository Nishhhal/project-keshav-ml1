# Equipment Transport Cost Prediction

This project focuses on predicting the `Transport_Cost` for equipment shipping using machine learning. It includes robust data preprocessing, feature engineering, and two separate modeling pipelines: one using **LightGBM** and another using **AdaBoost** with Optuna for hyperparameter tuning.

## Project Overview

The main goal is to build a regression model that accurately estimates transport costs based on features related to the equipment, supplier, and shipping logistics.

  * **`PRE.py`**: A utility script for data preprocessing and feature engineering.
  * **`xgnew.py`**: A complete pipeline for training and evaluating a LightGBM (LGBM) regressor.
  * **`ada.py`**: A complete pipeline for tuning, training, and evaluating an AdaBoost regressor.

-----

## File Descriptions

### 1\. `PRE.py` (Data Preprocessing & Feature Engineering)

This script contains the `preprocess_for_xgb` function, which cleans raw CSV data and prepares it for modeling.

**Key Steps:**

  * **Cleaning**: Drops fully empty rows/columns.
  * **Numeric Conversion**: Converts columns like `Supplier_Reliability`, `Equipment_Value`, and `Base_Transport_Fee` to numeric, filling missing values with the median.
  * **Outlier Clipping**: Uses the 1.5 \* IQR (Interquartile Range) method to clip outliers in numeric columns.
  * **Feature Engineering**: Creates new features to improve model performance:
      * `Equipment_Volume`: `Equipment_Height` \* `Equipment_Width` \* `Equipment_Weight`
      * `Value_per_Weight`: `Equipment_Value` / `Equipment_Weight`
      * `Num_Extra_Services`: Counts the number of 'Yes' values from boolean service columns (e.g., `Urgent_Shipping`, `Installation_Service`).
      * **Date Features**: Extracts `Delivery_Days` (from `Delivery_Date` - `Order_Placed_Date`), `Order_Year`, and `Order_Month`.
  * **Categorical Handling**: Fills missing categorical values with the string `'Missing'` and sets the `dtype` to `category` for efficient handling by models like LightGBM.

### 2\. `xgnew.py` (LightGBM Model Pipeline)

This script trains, evaluates, and generates predictions using a **LightGBM (LGBM) regressor**.

**Pipeline:**

1.  **Load Data**: Loads preprocessed training features (`ML/X_preprocessed_train.csv`) and the target (`ML/y_train.csv`).
2.  **Train-Validation Split**: Splits the data into 80% training and 20% validation sets.
3.  **Model Training**: Trains the LGBM model using a large number of rounds (`num_boost_round=1000`) with **early stopping** (`stopping_rounds=50`) based on the validation set's RMSE.
4.  **Evaluation**: Calculates and prints the final RMSE and R² score on the validation set.
5.  **Cross-Validation**: Performs a 5-fold cross-validation on the entire dataset to get a more robust R² score.
6.  **Feature Importance**: Calculates and plots the top 20 most important features based on 'gain'.
7.  **Prediction**: Loads the preprocessed test set (`ML/test_preprocessed.csv`), generates final predictions for `Transport_Cost`, and saves them to `ML/predictions123.csv`.

### 3\. `ada.py` (AdaBoost Model with Optuna)

This script provides an end-to-end pipeline for an **AdaBoost Regressor** (using `DecisionTreeRegressor` as the base), including automated hyperparameter tuning with **Optuna**.

**Pipeline:**

1.  **Target Transformation**: Cleans the target variable and applies a **log-transform** (`np.log1p`) to handle skewness, which often improves regression performance.
2.  **Hyperparameter Tuning**: Uses **Optuna** (`tune_adaboost_hyperparameters`) to automatically find the best hyperparameters for the AdaBoost model (e.g., `n_estimators`, `learning_rate`, `loss`) and its base decision tree (e.g., `max_depth`).
3.  **Model Training**: Trains the final AdaBoost model on the full training set using the best parameters found by Optuna.
4.  **Evaluation**: Evaluates the model on the train and validation sets, applying the inverse transform (`np.expm1`) to the predictions to calculate RMSE and R² in the original scale.
5.  **Model Saving**: Saves the trained model as a `.pkl` file (`ML/adaboost_transport_model.pkl`) using `pickle`.
6.  **Feature Importance**: Generates and saves a bar chart of the top 20 feature importances.
7.  **Prediction**: Loads the saved model, predicts on the test set (applying `np.expm1`), and saves the final predictions to `ML/adaboost_predictions.csv`.

-----

## Dependencies

To run these scripts, you will need the following Python libraries:

  * `pandas`
  * `numpy`
  * `scikit-learn`
  * `lightgbm`
  * `optuna`
  * `matplotlib`

You can install them using pip:

```bash
pip install pandas numpy scikit-learn lightgbm optuna matplotlib
```

-----

## How to Run

Both `xgnew.py` and `ada.py` are standalone scripts that can be run directly, but they **expect preprocessed data files** to exist in specific, hardcoded paths (e.g., inside an `ML/` directory).

### Example: Running the AdaBoost Pipeline

The `ada.py` script is the most self-contained, as it includes a `if __name__ == "__main__":` block that runs the full tuning, training, and prediction pipeline.

1.  **Prepare your data** according to the paths hardcoded in the script:

      * Training Features: `ML/preprocessed_train3.csv`
      * Training Target: `ML/preprocessed_train3_target.csv`
      * Test Features: `ML/preprocessed_test3.csv`
      * Test IDs: `ML/preprocessed_test1_ids.csv`

2.  **Run the script** from your terminal:

    ```bash
    python ada.py
    ```

3.  **Outputs**:

      * A tuned model will be saved to `ML/adaboost_transport_model.pkl`.
      * A feature importance plot will be saved to `ML/adaboost_feature_importance.png`.
      * Final predictions will be saved to `ML/adaboost_predictions.csv`.

You can follow a similar process for `xgnew.py`, ensuring the file paths at the top of the script match your preprocessed data files.
