import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr
import lightgbm as lgb

print("Loading engineered data...")
# Loading v6 to include the new Psychological Persona flags!
df = pd.read_csv('engineered_train_data_v6.csv')

y_spend = df['revenue_2018_2019']
y_class = (y_spend > 0).astype(int)
X = df.drop(columns=['cust_id', 'revenue_2018_2019'])

print("Splitting data into Train and Validation sets...")
X_train, X_val, y_spend_train, y_spend_val, y_class_train, y_class_val = train_test_split(
    X, y_spend, y_class, test_size=0.2, random_state=42
)

print("\n--- STAGE 1: Training the Classifier (LightGBM) ---")
classifier = lgb.LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=5, 
    subsample=0.8, colsample_bytree=0.8, 
    random_state=42, verbose=-1
)
classifier.fit(X_train, y_class_train)
prob_return_val = classifier.predict_proba(X_val)[:, 1]

print("\n--- STAGE 2: Training the Regressor (LightGBM) ---")
X_train_spenders = X_train[y_spend_train > 0]
y_train_spenders = y_spend_train[y_spend_train > 0]

# --- Defensive Target Capping ---
cap_value = y_train_spenders.quantile(0.99)
print(f"Defensive Cap applied at: €{cap_value:.2f}")
y_train_spenders_capped = y_train_spenders.clip(upper=cap_value)
y_train_spenders_log = np.log1p(y_train_spenders_capped)

regressor = lgb.LGBMRegressor(
    n_estimators=200, learning_rate=0.05, max_depth=3, 
    subsample=0.7, colsample_bytree=1.0,
    random_state=42, objective='mae', verbose=-1
)
regressor.fit(X_train_spenders, y_train_spenders_log)
pred_lgb_log = regressor.predict(X_val)
pred_lgb = np.expm1(pred_lgb_log)


print("\n--- OPTIMIZING THE THRESHOLD ---")
base_predictions = prob_return_val * pred_lgb
best_mae = float('inf')
best_threshold = 0.0

# Test thresholds from 1% to 50%
for threshold in np.arange(0.01, 0.51, 0.01):
    thresh_preds = base_predictions.copy()
    thresh_preds[prob_return_val < threshold] = 0
    current_mae = mean_absolute_error(y_spend_val, thresh_preds)
    
    # If we find a better MAE, save the winning combo!
    if current_mae < best_mae:
        best_mae = current_mae
        best_threshold = threshold

# Calculate the final Spearman score for the winning threshold
final_preds = base_predictions.copy()
final_preds[prob_return_val < best_threshold] = 0
final_spearman, _ = spearmanr(y_spend_val, final_preds)

print("-" * 40)
print(f"WINNING THRESHOLD: Cut off below {best_threshold*100:.0f}%")
print(f"FINAL OPTIMIZED MAE:  €{best_mae:.2f}")
print(f"FINAL Spearman Correl: {final_spearman:.4f}")
print("-" * 40)